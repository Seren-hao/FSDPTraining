# Act Stash（激活暂存）

## 背景与挑战

长序列和大模型训练中，激活显存是主要瓶颈之一。即使开启激活重计算，checkpoint 边界输入等由 autograd 保存的张量仍会驻留设备显存直到反向；随着层数和序列长度增加，这部分占用会削弱重计算的显存收益。

传统逐层卸载实现通常自行管理流、host 缓冲和预取逻辑，不同显存特性之间无法共享容量预算，也难以统一处理 host 锁页内存、驱逐和生命周期。Act Stash 将“选择哪些激活换出”与“如何换入换出”分离，在统一 SwapCache 上完成激活暂存。

## 解决方案

Act Stash 是激活卸载的 `saved_tensors_hooks` 实现，对应 `activation_offload_plan.impl: stash`：

- **前向暂存**：autograd 保存激活时触发 pack hook，将合格张量通过 `SwapCache.put` 注册并按配置异步换出到 host DDR。
- **反向取回**：autograd 使用激活时触发 unpack hook，通过 `SwapCache.pop` 取回张量；已在设备上的张量可直接命中，否则从 DDR 回读。
- **统一资源管理**：SwapCache 统一持有 swap 流、host arena、设备容量预算、驱逐及预取策略，Act Stash 专注于激活的打包与取回。
- **自动生命周期**：训练主循环自动在每个 step 结束时清理本步缓存并推进预取图学习。
- **异常显式暴露**：取回时 handle 缺失会直接报错，便于及时发现缓存生命周期异常。

Act Stash 与 [Async Activation Offload](async_activation_offload.md) 的 legacy 路径二选一。Act Stash 可与 [Op Replay](op_replay.md) 同时使用，Act Stash 与 Op Replay 共享同一份 `swap_plan` 预算。

## 核心工作机制

### 覆盖范围

- **与 non-reentrant checkpoint 同开**：Act Stash 包装位于 checkpoint 外层，覆盖 checkpoint 边界输入以及外层 autograd 保存的张量。checkpoint 内部保存张量由 checkpoint frame 管理，Op Replay 负责其中的白名单算子输出，两者形成互补。
- **未开启重计算**：覆盖包装模块内 autograd 保存的全部合格张量。此时换出流量和 host 锁页内存需求通常更大，需要重新规划 `capacity_mb` 与 DDR 空间。
- **kwargs 盲区**：默认情况下，non-reentrant checkpoint 仅让顶层位置参数经过 `save_for_backward`；具名 kwargs 和容器中的张量可能由 checkpoint frame 直接持有。设置 `recompute_plan.flatten_inputs: true` 可将完整 `(args, kwargs)` 输入树摊平、去重后作为位置参数传入 checkpoint，使 keyword-only 参数、`**kwargs` 及 list/dict 等容器内的张量也纳入 Act Stash 覆盖，同时在 checkpoint 内恢复原调用结构。

### 资格过滤与取回顺序

仅 NPU/CUDA 设备上、非 `Parameter` 及其视图、采用 strided 布局且 storage 非空的张量会进入 SwapCache。CPU 张量、模型参数、稀疏等非 strided 布局张量和空 storage 张量原样透传。

反向取回顺序通常接近前向暂存顺序的逆序，与默认 FIFO 驱逐和链式预取策略匹配，可直接使用默认驱逐算法。

## 使用方法

开启条件为：`enable_activation_offload: true`、显式配置 `activation_offload_plan.apply_modules`，并设置 `impl: stash`。`swap_plan` 可省略，省略时使用默认值。

最小配置如下：

```yaml
features:
  enable_activation_offload: true
  activation_offload_plan:
    impl: stash
    apply_modules:
      - model.language_model.layers.{*}
  swap_plan:
    capacity_mb: 1024
```

Act Stash 依赖 FSDPTurbo。模块 pattern 未匹配到任何模块时会直接报错，因此应使用模型包装前向前的实际模块名，例如 `model.language_model.layers.{*}`。

### 特性参数详解

| 配置项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `enable_activation_offload` | bool | `false` | 激活卸载总开关。 |
| `activation_offload_plan.impl` | str | `"legacy"` | 设为 `stash` 使用 Act Stash；`legacy` 为逐层 `hidden_states` 卸载。 |
| `activation_offload_plan.apply_modules` | List[str] / null | `null` | 应用 Act Stash 的模块 pattern 列表，必须显式配置，且至少匹配一个模块。 |
| `recompute` | bool | `false` | 是否开启激活重计算。与重计算组合时，Act Stash 主要覆盖 checkpoint 边界输入。 |
| `recompute_plan.flatten_inputs` | bool | `false` | 是否摊平 checkpoint 的完整 `(args, kwargs)` 输入树，使 kwargs 和容器内张量纳入保存钩子覆盖。仅 non-reentrant checkpoint 生效。 |
| `recompute_plan.use_reentrant` | bool | `false` | 当前仅支持 `false`，即 non-reentrant checkpoint。 |

### 共享资源配置

Act Stash 的容量、swap 流、host arena、驱逐和预取均由 Swap Core 统一管理。完整的 `swap_plan` 参数、默认值及通用调优说明见 [Swap Core 参数详解](swap_core.md#参数详解)。

### `capacity_mb` 调优

开启重计算时，可将一层 checkpoint 边界输入近似视为一个换出 chunk：

```text
chunk ≈ micro_batch_size × sequence_length × hidden_size × dtype_bytes
换出总量 ≈ chunk × 覆盖层数
显存收益 ≈ 换出总量 − capacity_mb
```

- **低于一个 chunk**：拷贝难以与计算重叠，可能每一步都暴露传输延迟。
- **刚好掩盖传输**：经验上可从 `capacity_mb ≥ chunk × ceil(单块拷贝耗时 / 单层前向耗时)` 起调，并在目标机器实测。容量按 chunk 粒度生效，向上取整。
- **达到换出总量**：内容可以全部驻留设备，基本没有换出带来的显存收益。
- **多租户叠加**：与 Op Replay 同开时，两者按总换出量和性能目标共享同一份预算。

## 使用案例及效果

Qwen3.5 可对语言层开启 Act Stash，并与重计算组合：

```yaml
model:
  skip_gdn_recompute: false
  skip_flash_attn_recompute: false

features:
  recompute: true
  recompute_plan:
    apply_modules:
      - model.language_model.layers.{*}
    flatten_inputs: true
  enable_activation_offload: true
  activation_offload_plan:
    impl: stash
    apply_modules:
      - model.language_model.layers.{*}
  swap_plan:
    capacity_mb: 160
    keep_rate: 0.0
    enable_prefetch: true
```

以 hidden size 为 2560、BF16、序列长度 16K、micro-batch size 为 1 的 32 层模型为例，单个 checkpoint 边界输入约为 80 MiB，32 层合计约 2.5 GiB。若实测单块拷贝能被一层前向计算掩盖，将容量设为约 160 MiB，理论上可减少约 2.3 GiB 的这部分激活驻留。

该示例用于说明容量估算方法；端到端峰值显存与性能需结合其他激活、参数、梯度和运行时工作区实测评估。

## 注意事项

- **skip 重计算路径**：Qwen3.5 的 `skip_flash_attn_recompute`、`skip_gdn_recompute` 由 legacy `OffloadManager` 管理。Act Stash 配置中应将二者设为 `false`；相应算子的重算消除可通过 Op Replay 实现。
- **容量范围**：`capacity_mb` 仅约束 SwapCache 管理的载荷，模型参数、梯度及其他激活需单独评估；硬预算由 `capacity_mb` 决定。
- **禁止原地改写**：张量进入缓存后、反向取回前不得原地改写，否则可能静默产生错误梯度。确需改写时请先 `clone()`。
- **host 内存规划**：DDR 占用需单独评估。锁页内存不足时可调整 arena 池策略或使用 `pin_memory: false`，此时拷贝采用同步执行。
- **结构可变负载**：不同 step 的取回顺序不稳定时，预取图可能失效，建议使用 `enable_prefetch: false` 和 `eviction_policy: fifo`。
- **精度验证**：新配置上线前，建议固定种子、关闭数据 shuffle 并设置 `training.use_deter_comp: true`，对比开关特性前后的逐 step loss 和 grad norm。先确认基线自身可复现，再判断差异是否由特性引入。
