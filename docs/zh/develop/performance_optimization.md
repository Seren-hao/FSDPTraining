# FSDPTraining 性能优化指南

在昇腾 NPU 上跑 FSDPTraining，性能调优基本围绕四件事：指标观测、单步耗时、Profiling 采集和瓶颈排查，这篇文档按这个顺序展开。

## 性能指标与判定参考

### 核心指标

FSDPTraining 训练优先观察以下指标：

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| 稳态单 step 耗时 | 完成一个 optimizer step 的时间，包含梯度累积对应的所有 micro batch | 判断端到端性能；文本日志字段为 `elapsed time per iteration (ms)`，TensorBoard 为 `train/elapsed_time_ms` |
| 有效 token 吞吐 | 参与训练的有效 token 数除以 step 耗时 | 判断单位算力的实际产出；需同时开启 `tools.tensorboard.enable` 和 `tools.metrics.token_stats`，用 `tokens/valid_tokens` 换算 |
| 样本吞吐 | `global_batch_size` 除以单步耗时（秒） | 与有效 token 吞吐一起看；变长序列下只比样本吞吐会忽略 padding 的影响 |
| MFU | 模型实测 FLOPS 与硬件理论峰值之比 | 判断计算资源利用率；只在 FLOPS 估算口径相同的模型之间比较 |
| 峰值显存 | `max_memory_allocated` 与 `max_memory_reserved`，由 `tools.memory_profile.mem_info` 每步打印 | 区分真实张量占用和 allocator 预留、碎片 |
| 训练质量 | loss、梯度范数及模型任务指标 | 判断优化是否改变了训练效果；提速必须通过精度验证 |

本仓的常规文本训练日志会输出耗时、学习率、全局 batch、loss 和梯度范数，但不会自动输出 `tokens/s` 或 MFU。MFU 需要结合模型的实际计算量和硬件峰值单独估算，不同仓库的 FLOPs 口径往往不一样，不建议直接套用别人的公式或日志开关。

### 性能指标观测

下面的配置适用于线上或长时间训练过程中的轻量观测：单 step 耗时从训练日志看，吞吐和 token 统计从 TensorBoard 看，峰值显存由 `tools.memory_profile.mem_info` 打开后的每步打印给出。整个过程不生成全量 trace，因此不能用来拆解算子、通信和 Device Free 的时间。把这些字段合并到已有训练 YAML 的对应章节即可，不要整个替换模型和数据配置。

```yaml
training:
  log_interval: 1
tools:
  tensorboard:
    enable: true
    dir: ./tensorboard/performance
  metrics:
    token_stats: true
  memory_profile:
    mem_info: true
```

| 参数 | 配置 | 作用 |
| --- | --- | --- |
| `training.log_interval` | `1` | 建议每个 optimizer step 打印一次训练日志，内容包含 `elapsed time per iteration (ms)`、loss 和 grad norm |
| `tools.metrics.token_stats` | `true` | 开启 token 统计，在 TensorBoard 的 `tokens/` 下增加有效 token 指标，用于换算有效 token 吞吐；必须同时开启 `tools.tensorboard.enable`，否则只统计不输出 |
| `tools.tensorboard.enable` | `true` | 打开 TensorBoard 输出，配合 `tools.tensorboard.dir` 指定日志目录 |
| `tools.tensorboard.interval` | 保留字段 | 当前版本不生效，写入频率由 `training.log_interval` 控制 |
| `tools.memory_profile.mem_info` | `true` | 每步打印 `max_memory_allocated` 和 `max_memory_reserved` 后重置峰值，得到的是单步峰值，与 `tools.memory_profile.enable` 的显存快照功能相互独立 |

启用之前需要先安装 `tensorboard`，然后在 Linux 服务器上另开一个终端启动查看服务：

```bash
python -m pip install tensorboard
tensorboard --logdir ./tensorboard/performance --host 127.0.0.1 --port 6006
```

`tools.tensorboard.enable` 和 `tools.metrics.token_stats` 默认都是 `false`，需要显式打开。token 统计本身会带来额外的统计与通信开销，所以基线和优化实验应该使用同一套观测配置，否则两次数据没法直接比较。

## 单步迭代时间计算

### 耗时构成

更准确的说法是把一次 step 的耗时拆成三块：

```text
step_time = computation_time
          + unhidden_communication_time
          + device_free_time
```

优化器、梯度处理和后处理中的算子计入计算时间，其中的集合通信计入通信时间。不要直接把时间线上所有计算事件与所有通信事件相加：FSDP 参数 all-gather、梯度 reduce-scatter、EP/CP 通信以及异步 D2H/H2D 拷贝都可能和计算重叠，各分类事件相加的总和可能超过整体 step 的耗时。

### 日志计时边界

本仓日志里的 `elapsed time per iteration (ms)` 是按下述范围统计的，计时逻辑见 [训练循环](../../../fsdp_training/train/train_engine.py) 和 [时间同步函数](../../../fsdp_training/utils/utils.py)：每一步开始和结束时都先做 barrier 和设备同步，再读取 Host 时间，因此测到的是一个已经同步过的区间。

```text
开始 barrier + 设备同步，记录起点
  → 可选参数 pregather
  → 梯度累积涉及的各个 micro batch：取数/搬运、前向、loss、反向
  → loss 等训练统计归约与取值
  → 梯度范数计算及可选裁剪
  → optimizer.step、学习率更新、清梯度
  → step 结束回调、更新训练步数
  → 结束 barrier + 设备同步，记录终点
```

日志里的耗时就是终点减起点，其中包含末尾那段同步等待，但不包含起点之前的同步等待。如果数据预加载做得好，取数和搬运可以和其他阶段重叠，这部分等待是否体现在结果里，取决于实际流水。

还有一点容易忽略：日志和 TensorBoard 写入、Profiling 的 `step()`、显存报告、检查点保存、验证以及手动 GC 都发生在计时区间之外，所以这个字段不等于整个训练作业的实际总耗时（从进程启动到退出的真实时长）。反过来，日志、存盘和采集也可能间接拖慢下一步。如果关心真实训练效率，建议另外记录作业总用时，以及保存和验证的频率。

### batch 与梯度累积

```text
global_batch_size = micro_batch_size × data_parallel_size × gradient_accumulation_steps
```

这三个量共同决定一次优化器更新所处理的样本量。`global_batch_size` 由训练配置计算得到，不是 YAML 里单独填写的字段。开启 CP 时要注意，不能用总卡数直接代替 `data_parallel_size`，因为 CP 组是共同处理同一批样本的。

如果增大 micro batch 又要保持全局 batch 不变，就需要相应调小梯度累积步数，并且满足整除约束。另外，全局 batch、序列长度或有效 token 数一旦发生变化，比较时就应该同时看吞吐和训练质量，只比较 step 时间意义不大。

### 耗时分析关注项

未掩盖通信时间是在耗时分析阶段观察的指标，指通信没有与计算重叠的那部分时长。某次通信事件持续时间很长，但已经完全被计算覆盖，就不计入未掩盖通信时间。

| 关键路径项目 | 参考范围 | 需要关注 | 常见原因 |
| --- | --- | --- | --- |
| 未掩盖通信 | `<= 10%` | `> 20%` | FSDP all-gather/reduce-scatter、EP all-to-all、CP send/recv 没能被计算掩盖 |
| Free 时间 | `< 3%` | `>= 3%` | Host 下发慢、CPU 争用、小算子过多、同步调用或线程配置不当 |
| 计算 | 通常占主要部分 | 利用率低且空隙多 | 没有使用融合算子、shape 不友好、单卡负载过小、专家负载不均衡 |

`Free` 指 Device 既没有执行计算、也没有执行通信的时间段，占比偏高通常说明 NPU 在等待 Host 下发任务。这时可以顺着 HostToDevice 连线、Runtime API 以及 CPU/PyTorch 轨迹确认是不是 Host Bound，不要只盯着 Kernel 利用率。

### Profiling 中的阶段和事件

不同 CANN、TorchNPU 和 MindStudio Insight 版本里的事件名称可能略有差异。定位时建议同时看 CPU/PyTorch 轨、NPU Kernel 轨和 HCCL 轨，只盯着一条容易误判。

| 阶段 | 起止边界 | Profiling 中常见字段或事件 | 说明 |
| --- | --- | --- | --- |
| 前向 | 第一个模型算子发起，到 loss 计算结束 | `Module`/`PyTorch Op`、`aten::*`，以及 Attention、MatMul、RMSNorm、RoPE、CrossEntropy 对应的 NPU Kernel | FSDP 的 forward all-gather 往往出现在每层计算之前 |
| 反向 | `loss.backward()` 发起，到最后一个梯度算完 | `autograd::engine::evaluate_function`、`AccumulateGrad`、反向 NPU Kernel | FSDP reduce-scatter 通常与反向逐层重叠 |
| FSDP 通信 | 参数预取到可计算，或梯度归约开始到依赖解除 | `HcclAllGather`、`HcclReduceScatter` 及对应的 HCCL task | 只有没被计算覆盖的尾部或等待才计入未掩盖通信 |
| EP 通信 | token dispatch 开始到本地专家可计算，combine 开始到 token 恢复 | `HcclAllToAll`/`HcclAllToAllV`、GroupedMatMul、permute/unpermute | 对比不同 rank 的 token 数与结束时间，识别专家负载不均衡 |
| CP 通信 | 序列/Head 重排或 Ring 交换开始，到下一个依赖算子可执行 | `HcclAllToAll`、`HcclSend`、`HcclRecv`、Attention Kernel | Ulysses 常见 all-to-all，Ring 常见 send/recv 与 Attention 流水 |
| 优化器 | 梯度裁剪开始，到参数更新和清梯度完成 | `Optimizer.step`、`AdamW.step`、`aten::_foreach_*`、grad norm all-reduce | 使用 swap 优化器时还会出现 H2D/D2H 拷贝和等待事件 |
| 后处理与同步 | 参数更新后，到下一次 step 可以安全开始 | loss 与 grad norm 的 `all_reduce`、`barrier`、日志、保存、清理缓存 | 存检查点的那一步不应计入常规性能统计 |
| Host 下发与 Device Free | CPU 发起框架调用到 Runtime 下发 NPU task；Device 侧没有计算和通信任务 | `aclrtLaunchKernel`、Runtime API、Task Queue、HostToDevice 连线、`Free` | `Free` 占比明显偏高时基本可以认为存在 Host Bound，再往下查 CPU 争用、小算子和同步调用 |

## 性能数据采集

### 最小采集配置

在已经能正常训练的 YAML 基础上合并下面这段配置，先只采集 rank 0 的一个短窗口：

```yaml
tools:
  profile:
    enable: true
    profile_type: static
    ranks: [0]
    static_param:
      level: level1
      with_cpu: true
      with_stack: false
      with_memory: false
      record_shapes: false
      start_step: 10
      end_step: 11
      save_path: ./profiling/baseline
      data_simplification: false
      aic_metrics_type: PipeUtilization
      analyse_flag: true
```

训练步数需要覆盖整个采集窗口。实现里把 `start_step` 传给 Profiler 的 `skip_first`，把 `end_step - start_step` 作为采集长度，所以上面这段配置的含义是先跳过 10 次迭代，再采集 1 次迭代，不要理解成采集第 10 到第 11 步。

### 参数说明

| 参数 | 参数类默认值 | 作用与约束 |
| --- | --- | --- |
| `tools.profile.enable` | `false` | 是否启用性能采集 |
| `tools.profile.profile_type` | `static` | 当前封装只支持静态采集，不要使用其他仓库的动态采集开关 |
| `tools.profile.ranks` | `[0]` | 采集的全局 rank 列表；`[-1]` 表示全部 rank，大规模任务谨慎使用 |
| `tools.profile.static_param.level` | `level1` | 支持 `level0`、`level1`、`level2`，按分析需求选择 |
| `tools.profile.static_param.with_cpu` | `false` | 是否采集 CPU 活动；分析 Host 下发时打开，Toy YAML 已设为 `true` |
| `tools.profile.static_param.with_stack` | `false` | 采集调用栈，需要定位到具体代码时再开 |
| `tools.profile.static_param.with_memory` | `false` | 采集算子内存信息，有额外开销 |
| `tools.profile.static_param.record_shapes` | `false` | 记录输入 shape 和类型，排查算子问题时使用 |
| `tools.profile.static_param.start_step` | `10` | 跳过的迭代数，`0` 表示从开始处采集 |
| `tools.profile.static_param.end_step` | `11` | 决定采集长度，必须大于 `start_step` |
| `tools.profile.static_param.save_path` | `./profiling` | 输出目录，基线与优化实验使用不同目录 |
| `tools.profile.static_param.data_simplification` | `false` | 交给工具控制数据精简 |
| `tools.profile.static_param.aic_metrics_type` | `PipeUtilization` | 支持 `PipeUtilization`、`ArithmeticUtilization` |
| `tools.profile.static_param.analyse_flag` | `true` | 采集后是否在线解析 |

列表类的参数建议直接写在 YAML 里，命令行传入 `[0,1]` 这样的字符串容易被当成普通字符串处理。排查时先从 rank 0 看起；如果怀疑存在慢 rank、EP 负载不均或者跨节点通信问题，再把有代表性的其他 rank 加进列表。

### 查看与解析产物

在 `save_path` 下可以找到 Profiler 生成的采集目录和解析产物，用 [MindStudio Insight](https://gitcode.com/Ascend/msinsight/blob/master/docs/zh/user_guide/overview.md) 查看时间线、算子和通信情况。具体的目录层级以及 JSON/CSV/DB 文件，由 TorchNPU、CANN、采集等级和解析配置共同决定，不同版本之间可能有差异。

如果关闭了在线解析，可以使用仓库提供的离线入口，把路径参数换成实际的采集目录：

```bash
python -m fsdp_training.tools.profiler \
  --profiler-path /path/to/collected_profile \
  --export-type text --export-type db
```

采集结果主要用于定位问题。正式测量性能时，应该关闭性能采集和内存采集，并保持其他观测开关与基线一致。

## 标准化瓶颈排查流程

每次只处理一个主瓶颈，处理完用相同口径重新测量，避免同时改动多个变量导致无法归因。

### 通信瓶颈

1. 先在 Timeline 的 Communication 泳道里看 FSDP all-gather/reduce-scatter、EP all-to-all、CP all-to-all 以及 send/recv 的耗时和实际带宽，重点关注耗时异常，或者实际带宽明显低于理论带宽的通信操作。
2. 再到 Timeline 里看通信与计算的重叠关系，确认这段通信是不是落在关键路径上，未掩盖通信时间还有没有优化空间。
3. 按现象对号入座：
   - FSDP 未掩盖通信时间过长：优先调前向/反向预取（`parallel.fsdp_plan.num_to_forward_prefetch`、`num_to_backward_prefetch`），再检查 FSDP 的模块粒度（`parallel.fsdp_plan.apply_modules`）。
   - MoE 未掩盖通信时间过长：评估 EP 规模（`parallel.expert_parallel_size`）和 dispatcher 选择（`parallel.ep_plan.dispatcher`，可选 `all2all`、`allgather`、`mc2`、`domino`、`chunkmoe`）。
   - 长序列 Attention 的计算量或激活显存过高：评估上下文并行（`parallel.ulysses_parallel_size`、`parallel.ring_attention_size`）。

### 算子计算瓶颈

1. 定位热点算子：在 [MindStudio Insight](https://gitcode.com/Ascend/msinsight/blob/master/docs/zh/user_guide/overview.md) 的 Operator 页签里按总耗时排序，结合调用次数、单次平均耗时、shape 和 dtype，找出总耗时较高或调用过于频繁的算子。
2. 评估融合机会：对已经完成模型适配的热点算子，优先看 Attention 的实现选择（`model.attn_implementation`）、模型专用的融合算子，以及 FSDPTurbo 提供的融合实现。启用之后要对比端到端 step 耗时、Kernel 数量、峰值显存和精度结果，确认确实有收益。

常见计算优化案例：

| 问题类型 | 典型现象 | 优化建议 |
| --- | --- | --- |
| 格式转换 | TransData 算子耗时占比高 | 尝试禁用自动格式转换。本仓初始化时已关闭 `torch_npu.npu.config.allow_internal_format`，一般不需要再动 |
| 代码不亲和 | 非连续张量在后续每次调用都触发 transpose | 转换之后主动做连续化：`x1 = F.relu(x).transpose(1, 2).contiguous()` |
| 冗余代码 | 定义了不使用的变量，带来额外的内存操作 | 删掉未使用的中间变量 |
| 小批量搬运 | 构造 batch 时逐个 `.to(device)`，产生大量 memory 算子 | 先在 CPU 上拼好，再统一搬到 NPU |

### Host 下发瓶颈

`Free` 时间占比达到或超过 3% 时，检查 HostToDevice 连线、CPU 绑核与争用、Python 小算子、同步调用、日志、GC、频繁 `empty_cache`，以及软件栈的配套关系。

**Host Bound 简介**：在 TorchNPU 训练中，Host 侧的算子调度、内存分配和任务下发与 Device 侧的执行是异步进行的。Host 下发速度跟不上 Device 执行速度时，Device 就会空等任务，形成 Host Bound。

**典型表现**：

- HostToDevice 连线密集，而且接近垂直，说明 NPU 在等 CPU 下发任务。
- `Free` 占比偏高，明显超出正常范围。
- CPU/PyTorch 轨或 Runtime 轨上存在较长间隙、同步调用，或者大量小算子下发。

常见优化方向：

| 优化方向 | 处理方法 |
| --- | --- |
| 减少算子下发次数 | 优先做逻辑优化、等价计算替换和算子融合，减少频繁的小算子调用 |
| 提升任务下发速度 | 启用任务队列、合理绑定 CPU 核心；必要时评估编译优化 |
| 减少 CPU 计算 | 减少 AI CPU 算子，优先选择 NPU 亲和的算子 |
| 提升 CPU/NPU 并行度 | 减少 `item()`、`cpu()`、`npu()` 等同步操作，合并能够批量执行的调用 |
| 排查下发异常 | 检查 CPU 资源抢占、NUMA 跨节点访问、操作系统调度和后台任务干扰 |

**任务队列**：Host Bound 明显时，可以启用任务队列：

```bash
export TASK_QUEUE_ENABLE=2
```

- 开启 `ASCEND_LAUNCH_BLOCKING=1` 会强制关闭任务队列，此时 `TASK_QUEUE_ENABLE` 配置失效。
- `TASK_QUEUE_ENABLE=2` 会提高内存访问并发度，可能抬高运行期间的 NPU 峰值显存。

**CPU 绑核**：任务调度能力不足、跨 NUMA 访问或快慢卡问题突出时，可以配置 CPU 亲和性：

```bash
export CPU_AFFINITY_CONF=<mode>,npu<value1>:<value2>-<value3>
```

- `mode=0` 或未配置：禁用绑核。
- `mode=1`：粗粒度绑核，把单张 NPU 卡关联的所有线程绑定到指定 CPU 核心区间。
- `mode=2`：细粒度绑核，把单张 NPU 卡关联的主要线程分别绑定到独立的 CPU 核心。
- `npu<value1>:<value2>-<value3>`：为指定 NPU 卡设置核心区间，只在 `mode` 不为 `0` 时生效。

常用写法：粗粒度 `export CPU_AFFINITY_CONF=1`；细粒度 `export CPU_AFFINITY_CONF=2`；自定义绑核（NPU 0 绑 CPU 0-1、NPU 1 绑 CPU 2-5、NPU 3 绑 CPU 6）`export CPU_AFFINITY_CONF=1,npu0:0-1,npu1:2-5,npu3:6-6`。绑核要结合服务器的实际 CPU 拓扑，绑错反而会变慢。

### 显存瓶颈

1. 显存分析：显存不足时，先采集显存快照或者带深度信息的 trace，区分 OOM 是参数/梯度/优化器状态、激活还是 logits 引起的，再选择对应的显存优化特性。
2. 优化顺序：按“ChunkLoss、融合算子 → CP/EP/FSDP 切分 → 重计算 → 异步激活卸载 → optimizer swap”的顺序评估，优先使用对性能影响较小的方案。

## 优化特性选型

### 按瓶颈选择优化方向

| 瓶颈类型 | 典型现象 | 推荐尝试顺序 | 不建议先做 |
| --- | --- | --- | --- |
| 计算瓶颈 | Attention、Norm、RoPE 或专家 GEMM 等算子耗时高 | 模型专用融合 → Flash Attention → 融合 RMSNorm/RoPE → EP 侧 GroupedMatMul | 还没确认热点算子就增加切分或卸载 |
| 显存瓶颈 | logits、激活、专家参数或优化器状态占用过高 | ChunkLoss → CP/EP/EP 内 FSDP → 激活重计算 → 异步激活卸载 → Swap Optimizer | 没分清显存来源就启用 offload 或 swap |
| 通信瓶颈 | FSDP、EP 通信的未掩盖时间过长 | FSDP 前向/反向预取 → dispatcher 选择 → EP MC2 → 检查并行组与拓扑 | 只调并行度，不检查专家负载和通信重叠 |
| Host 下发瓶颈 | Device Free 时间偏高，HostToDevice 连线密集且接近垂直 | 任务队列 → CPU 绑核 → 减少同步与小算子 | 用 offload 换来更多 Host/Device 拷贝和调度 |

### 特性、适用场景与约束

下面按主要解决的瓶颈分四类列出特性，与上一节的选择方向对应。同一特性可能同时改善多类指标，比如 Flash Attention 既降低计算耗时也减少中间显存，这里按主要目标归类。

除任务队列和 CPU 绑核外，其余特性都需要先完成模型侧适配；表中的“本仓配置入口”只负责打开已经适配好的实现，不能代替模型代码适配。

**计算瓶颈优化特性**

| 特性 | 适用场景 | 主要收益 | 本仓配置入口 | 约束与风险 |
| --- | --- | --- | --- | --- |
| Flash Attention | 标准或模型专用的 Attention 是计算、显存热点 | 融合 QK、Softmax、AV，降低中间激活 | `model.attn_implementation: flash_attention_2` 或 `flash_attention_3` | mask、变长、head dim、稀疏结构需要实现支持；上下文并行通常依赖融合 Attention |
| 模型专用与常规融合 | 稀疏 Attention、Indexer、GDN、MHC 等模型专有结构，以及 RMSNorm、RoPE 这类常规热点算子 | 把热点子图整体融合，减少 Kernel 数和中间读写 | 由模型适配和 FSDPTurbo 提供，没有统一开关 | 仅对应模型或已适配的实现可用，部分依赖特定 CANN 或算子包；启用后要做 loss/梯度一致性检查 |
| EP 融合算子 | MoE 专家 GEMM 碎片化、小算子偏多 | 合并或并发专家 GEMM，提高利用率 | `parallel.ep_plan.use_fused_ops`、`use_npu_fused_ops` | 只适用于已适配的 MoE；token 很少或极不均衡时收益有限 |
| 融合 AdamW | 优化器 step 耗时占比高 | 融合 AdamW 的参数更新 | `training.adam_fused` | 需要后端支持；先用时间线确认优化器确实是瓶颈 |

**显存瓶颈优化特性**

| 特性 | 适用场景 | 主要收益 | 本仓配置入口 | 约束与风险 |
| --- | --- | --- | --- | --- |
| ChunkLoss | 大词表或长序列，`[batch, seq, vocab]` 的 logits 造成显存尖刺 | 分块计算 LM Head 与 loss，压低 logits 峰值 | `features.enable_chunk_loss`，配合 `features.chunkloss_plan.chunk_size`、`impl_type`、`apply_module` | 模型 forward/LM Head 需要支持 `loss_ctx`；只对配置的模块生效 |
| 上下文并行（Ulysses） | 长序列、head 数能被 CP 整除，Attention 的激活或计算量过大 | 切分序列，用 all-to-all 重排 Head | `parallel.ulysses_parallel_size` | `num_attention_heads` 要能被 CP 整除；短序列可能通信大于收益 |
| 上下文并行（Ring） | 超长序列，希望 Attention 计算能覆盖点对点通信 | 序列切分并流水交换 KV | `parallel.ring_attention_size` | 与 kvallgather 互斥；定长切分通常要求序列能被 `2 * N` 整除 |
| 专家并行（EP/EFSDP） | 专家参数或专家计算过大，EP 之后单卡仍装不下 | 按专家维切分参数、梯度和优化器状态 | `parallel.expert_parallel_size`、`parallel.expert_fully_shard_parallel_size` | 专家总数要能被 EP 整除；会引入 dispatch/combine 通信 |
| 激活重计算 | 激活显存占比高，能接受反向多算一遍 | 用算力换显存 | `features.recompute`，配合 `features.recompute_plan.apply_modules` | 会增加计算量；建议按层或按模块逐步扩大范围 |
| 异步激活卸载 | 激活显存主导，Host 内存和 H2D/D2H 带宽充足 | 激活先 D2H，反向前 H2D 预取 | `features.enable_activation_offload`，配合 `activation_offload_plan.impl`（`legacy`/`stash`） | 拷贝掩盖不住时会变慢；`stash` 依赖 `features.swap_plan` 的容量配置 |
| 微批次切分 | 单层的激活或临时 workspace 峰值高 | 沿 batch 维切开单模块前向，降低瞬时峰值 | `features.enable_chunk_mbs`，配合 `features.chunkmbs_plan.chunk_mbs` | 与上下文并行不兼容；切分参数要覆盖所有带 batch 维的输入 |

**通信瓶颈优化特性**

| 特性 | 适用场景 | 主要收益 | 本仓配置入口 | 约束与风险 |
| --- | --- | --- | --- | --- |
| FSDP 前向预取 | 每层参数 all-gather 的未掩盖通信偏长，显存还有余量 | 提前拉取后续模块参数，用计算盖住通信 | `parallel.fsdp_plan.num_to_forward_prefetch` | 从 `1` 开始往上加；过大增加瞬时参数、通信 buffer 和链路拥塞 |
| FSDP 反向预取 | reduce-scatter 或下一层参数准备存在未掩盖通信 | 提高反向的通算重叠 | `parallel.fsdp_plan.num_to_backward_prefetch` | 同前向预取，需要同时观察峰值显存和链路拥塞 |
| FSDP 分片粒度 | 分片过细导致小通信多，或者分片过粗导致峰值高 | 调整参与切分的模块范围 | `parallel.fsdp_plan.apply_modules` | 改粒度会同时影响显存和通信，需要两组数据一起看 |
| EP dispatcher | MoE 的 token dispatch/combine 由大量分散操作组成 | 换用合适的调度方式，降低 EP 通信开销 | `parallel.ep_plan.dispatcher`（`all2all`、`allgather`、`mc2`、`domino`、`chunkmoe`） | `mc2` 依赖匹配的算子包与软硬件；chunk 类需要额外设置 `moe_chunk_size` 或 `moe_num_chunks` |
| EP 负载均衡 | 各 rank 的专家 token 数差异较大 | 用冗余专家等方式平衡负载 | `parallel.ep_plan.enable_ep_balance`、`max_dup_experts_num` | 只支持 `all2all` 和 `allgather` 两种 dispatcher |

**Host 下发瓶颈优化特性**

| 特性 | 适用场景 | 主要收益 | 本仓配置入口 | 约束与风险 |
| --- | --- | --- | --- | --- |
| 任务队列 | Host 下发速度不足，Device Free 偏高 | 把任务异步下发到 Device，提升 Host/Device 并行度 | `export TASK_QUEUE_ENABLE=2` | `ASCEND_LAUNCH_BLOCKING=1` 会使配置失效；可能抬高 NPU 峰值显存 |
| CPU 绑核 | CPU 资源争抢、跨 NUMA 访问或快慢卡明显 | 减少线程迁移和跨 NUMA 访问，提高下发稳定性 | `export CPU_AFFINITY_CONF=<mode>` | 要结合服务器 CPU 拓扑；绑错可能更慢 |

## Agent 辅助性能优化

除了手工翻时间线、逐个试参数，也可以把这一段交给智能体来做。昇腾的 [MindStudio-Agent](https://gitcode.com/Ascend/msagent)（简称 msAgent）是面向 Ascend NPU 调试调优的 Agent 工作台，其中 Profiler Agent 专门做 Profiling 分析，覆盖单卡、多卡和集群场景，能处理快慢卡、慢节点、MFU、通信瓶颈、算子热点、下发调度这类问题，并给出优化建议。

用法上并没有绕开前面的流程：仍然建议先准备一个可重复的基线，再让 Agent 基于采集结果给结论；它的建议是否有效，最后还是用同一口径的前后对比来验证。安装方式、可接入的模型 Provider 以及各个 Agent 的具体能力，见仓库说明。
