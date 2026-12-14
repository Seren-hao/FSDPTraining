# DeepSeek-V4.1 减参模型用例使用指南

> **适用范围：本目录当前的启动脚本及对应配置均为减参模型用例，非原始完整规模（全参规模）的DeepSeek-V4.1模型训练用例。** 模型通过减少层数、路由专家数等结构参数缩小规模，Engram表项数也缩小了8倍，即为原始规模的1/8；这里的“减参”描述模型规模，与是否更新全部可训练参数是不同概念。

| 启动脚本 | 训练配置 | 模型架构配置 | 减参模型规模 |
| --- | --- | --- | --- |
| [run.sh](./run.sh) | [config_4k_16p_A5_fp8.yaml](./config_4k_16p_A5_fp8.yaml)（默认MXFP8） | [config_40L_48E.json](./model_config/config_40L_48E.json) | 40层，每个MoE层48个路由专家，16卡Ascend 950PR&950DT系列产品 |
| [run.sh](./run.sh) | [config_4k_16p_A5_bf16.yaml](./config_4k_16p_A5_bf16.yaml)（BF16） | [config_40L_48E.json](./model_config/config_40L_48E.json) | 40层，每个MoE层48个路由专家，16卡Ascend 950PR&950DT系列产品 |

当前配置未设置 `training.load`，默认按对应减参结构初始化训练。其运行结果不能直接代表原始完整规模模型的显存占用、训练性能或收敛表现。

默认配置使用MXFP8路由专家、MBS1/GA4、AdamW、38层attention激活卸载、FFN第0–35层重计算、size_order缓存策略，以及shared expert重叠、融合partial RoPE、两个chunk的权重准备复用和BF16输出合并。训练执行2000步，并仅采集rank0的profiling及显存快照。

BF16配置关闭量化，使用相同的模型架构、MBS1/GA4和2000步训练设置。该配置的`analyse_flag: true`会在线解析profiling；默认MXFP8配置关闭在线解析。

原生专家布局对照将专家参数存为`[E,K,N]`，减少BF16权重和梯度的布局转换，FP8反向连续化仍保留。旧版原生训练checkpoint需要配套转换；本组使用新初始化训练。DeepGEMM注意力输出投影通过`model.ops_einsum: deepgemm`使能，替代旧版`use_deepgemm_wo_a`字段。

SparseFlashMla与Compressor通过`model.ops_sparse_flash_mla: ascendc`和`model.ops_compressor: ascendc`选择融合后端。

Clipped SwiGLU同样通过`model.ops_clipped_swiglu: ascendc`选择融合后端，设为`eager`使用算子内的PyTorch参考实现。

## 目录

- [环境安装](#环境安装)
  - [安装 CANN](#1-安装-cann)
  - [搭建 Python 环境](#2-搭建-python-环境)
  - [安装 Triton-Ascend](#3-安装-triton-ascend)
  - [安装 FSDPTurbo](#4-安装-fsdpturbo)
- [减参模型训练](#减参模型训练)
  - [准备工作](#1-准备工作)
  - [配置参数](#2-配置参数)
  - [启动训练](#3-启动训练)

## 环境安装

### 1. 安装 CANN

安装与 NPU 型号匹配的驱动、固件和 CANN（Toolkit、ops、NNAL），具体参见 [CANN 软件安装](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/softwareinst/instg/instg_0000.html)。

CANN软件提供进程级环境变量设置脚本，训练或推理场景下使用NPU执行业务代码前需要调用该脚本，否则业务代码将无法执行。

```shell
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

以上命令以root用户安装后的默认路径为例，请用户根据set_env.sh的实际路径进行替换。

### 2. 搭建 Python 环境

克隆 FSDPTraining 仓库，创建 Python 3.12 环境并安装本仓依赖：

```shell
git clone --branch main https://gitcode.com/Ascend/FSDPTraining.git
cd FSDPTraining
conda create -n fsdptrain python=3.12
conda activate fsdptrain
python -m pip install -e .
python -m pip install --upgrade --no-deps torch-npu==2.10.0.post7 torchvision==0.25.0
python -m pip install ninja
```

### 3. 安装 Triton-Ascend

Triton-Ascend 以预编译 wheel 形式发布，直接从社区 wheel 源安装即可，不需要源码编译。这里不指定版本，由 pip 解析到该 wheel 源的最新版本：

```shell
# 若 pip 解析到 3.2.0 及以下版本，需要先卸载社区 Triton，再安装 Triton-Ascend。
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

pip 选中的版本仍需要与 PyTorch、TorchNPU 配套，配套关系以《Triton-Ascend》[安装指南](https://triton-ascend.readthedocs.io/zh-cn/latest/installation_guide.html) 的“快速安装”章节为准；装完可以执行下面的命令确认实际安装的版本：

```shell
python -c "from importlib.metadata import version; print('Triton-Ascend:', version('triton-ascend'))"
```

### 4. 安装 FSDPTurbo

DeepSeek-V4.1的模型实现来自FSDPTurbo，减参模型架构JSON由本仓库的 `tests/poc/deepseek_v41/model_config/` 提供。以下从FSDPTraining仓库根目录安装FSDPTurbo，将两个仓库放在同一级目录：

```shell
git clone --branch main https://gitcode.com/Ascend/FSDPTurbo.git ../FSDPTurbo
python -m pip install -e ../FSDPTurbo
```

如果已有本地FSDPTurbo工作区，跳过克隆步骤并将安装路径替换为实际路径。本配置配套使用FSDPTurbo主仓的[`main`](https://gitcode.com/Ascend/FSDPTurbo/tree/main)分支，包含融合算子、同步Engram梯度卸载及按输入管理容量等改动。

当前配置开启MXFP8量化、融合算子和PyPTO Engram。配套环境使用torch-npu 2.10.0.post7、cannbot-dsl 0.8.4，以及torchao和torchao-ascend 0.18.0（Python包名`torchao_npu`）。MHC通过`model.ops_mhc_pre_sinkhorn_premix`和`model.ops_mhc_post`选择`ascendc`后端，使用`cann_ops_transformer`的V2绑定，需安装包含这些算子的配套版本。部署时需确认Python绑定与算子二进制匹配，并在启动前加载配套环境。

---

## 减参模型训练

### 1. 准备工作

启动前准备好以下内容：

- 可访问的 DeepSeek-V4.1 模型目录，包含 tokenizer 文件。
- DeepSeek 架构参数 JSON。当前示例通过 `model.config_path` 指向本仓库的 `tests/poc/deepseek_v41/model_config/config_40L_48E.json`（40 层、每个MoE层48 个路由专家）；当前 Turbo 参数构造器要求与其 `ModelArgs` 匹配的字段格式，不能直接把 HF 原始 `config.json` 当作该 JSON 使用。
- 符合当前多模态数据格式的 JSON/JSONL 数据集，字段需与配置中的 `messages`、`images` 对应。
- 如需从已有训练检查点继续训练，在配置中设置 `training.load`；新初始化训练时不设置该字段。

### 2. 配置参数

编辑 `tests/poc/deepseek_v41/config_4k_16p_A5_fp8.yaml`或`tests/poc/deepseek_v41/config_4k_16p_A5_bf16.yaml`：

- `parallel`：设置 FSDP、EP 等并行规模。
- `data.dataset_param.basic_parameters.dataset`：训练数据文件路径；同时检查 `cutoff_len` 等数据参数。
- `data.dataset_param.dataset_type: deepseek_v41` 选择已注册的数据集工厂，`training.plugin` 需包含 `fsdp_training/data/datasets/deepseek_v41`。DeepSeek 数据适配位于 `datasets/deepseek_v41`，Dataset 使用 Hugging Face 读取和规范化消息，`collator_id: deepseek_v41` 调用 Turbo 渲染消息、分词及处理图像，再由通用 `Trainer.get_dataloader()` 构建 `StatefulDataLoader` 和 sampler。
- 验证集通过通用的 `data.val_dataset_param` 配置，同样使用 `dataset_type: deepseek_v41`。沿用通用限制：当前两种随机 batch sampler 不支持验证所需的 `drop_last: false`；使用这些 sampler 时不要开启验证。
- 图像输入由 Turbo processor 组织为嵌套的 `ImageInput` 列表；本仓 `move_to_device` 原样保留该列表，由 Turbo 模型搬运内部 Tensor，无需模型声明图像透传字段。
- `model.model_name_or_path`：模型/tokenizer 目录。
- `model.config_path`：显式指定 Turbo 架构参数 JSON。
- 算子后端通过`model.ops_<算子名>`配置，例如`model.ops_compressor: eager`，其中`eager`表示PyTorch实现。modeling扫描`model`下所有以`ops_`开头的字段，去掉前缀后传给Turbo；未知算子在初始化时被`OpsConfig`拒绝，非法或不可用的显式后端在算子调用时报错，默认不回退。Training不维护固定算子名单，配置是否影响当前模型取决于模型是否调用对应算子。
- 可通过命令行`model.ops_sparse_flash_mla=eager model.ops_compressor=eager`覆盖YAML；需要覆盖的字段应先在YAML的`model`中配置，值可以为`null`。未配置的字段不传入，`null`原样传递，由Turbo决定默认后端。DeepSeek-V4.1的`ops_partial_rope`默认使用`eager`以保留FP32旋转系数，其他算子按注册表优先级选择。
- POC配置的稀疏注意力、compressor、mHC、视觉注意力和`ops_partial_rope`使用`ascendc`，`ops_inplace_rope`使用`triton`；CI小模型的这些算子均使用`eager`。POC和CI配置的`ops_hf32_linear`和`ops_rope`均使用`ascendc`，`ops_einsum`在POC中使用`deepgemm`、CI中使用`eager`。Indexer改为成对配置：POC使用`ops_quant_lightning_indexer_v2: ascendc`和`ops_quant_sparse_lightning_indexer: ascendc`，CI使用`ops_lightning_indexer_v2: eager`和`ops_sparse_lightning_indexer: eager`。
- `features.enable_chunk_loss`、`features.chunkloss_plan`：DeepSeek底层调用Turbo的分块输出头，保持`features.loss_cfg.loss_type: raw`。`apply_module: model.head`、`chunk_size: 1024`、`impl_type: legacy`；暂不支持CCE。
- 图文1M为**减参减层验证用例，仅使用双机16卡A5**，配置为`config_1m_16p_A5_bf16.yaml`，同时开启数据与模型的`neat_packing`，启动方式及图文打包流程见[TND说明](./TND.md)。
- `features.recompute`：40层配置对 `model.layers.{0-35}.ffn` 和 `model.vision.blocks.{*}.mlp` 开启重计算。TND 1M配置对全部4层完整Block开启重计算，并设置 `flatten_inputs: true`。完整Block重计算会增加计算和通信量，不要同时将同一层的 `.ffn` 配为单独重计算目标。
- `model.enable_shared_expert_overlap: true`显式开启ChunkMoE共享专家首尾通信重叠，要求已安装ChunkMoE入口、`chunk_moe_recompute: false`，且无共享专家分块或独立包装冲突。调用方负责满足这些配置约定，不满足时应关闭开关。设为`false`或省略则关闭共享专家重叠。该开关配置在训练YAML中，无需修改模型JSON。`model.ops_partial_rope: ascendc`开启融合RoPE。Host Engram梯度卸载默认启用，无需配置开关；每个microbatch反向结束后同步搬到CPU并按原顺序合并，释放暂存的设备梯度。
- `features.activation_offload_plan`：使用stash卸载第0、2–13、15–39层attention，共38层；当前不卸载MHC激活。
- `features.swap_plan`：使用`eviction_policy: size_order`、`capacity_mb: 4096`、`keep_rate: 0.125`和预取，保留软阈值为512MiB。
- 优化器和学习率调度统一使用 `training.optimizer`、`lr`、`lr_decay_style`、`lr_warmup_ratio`、`lr_min` 等通用配置。没有 Host Engram 表时保持原有优化器流程；存在时，通用构建器排除 Host 表后构建 dense 优化器（保留参数分组、EP 和学习率缩放），由本仓 `MultiOptimizer` 组合 dense 优化器与 Turbo `ActiveRowAdam`，传入 Host 表缓存的稀疏梯度并管理梯度清理。Training 的 `ModelState` 保存模型权重、Host 表及元数据，`OptimizerState` 保存普通和稀疏优化器状态。scheduler 走通用 `MultiLRScheduler` 分支，按相同的 warmup/decay 规则调度各子优化器，以 `dense`、`engram_sparse` 为键保存状态；不再读取旧的 `model_optimizer` checkpoint、scheduler 列表格式或数字键格式。
- 分块 loss 和上述完整 Block 重计算可用于 DeepSeek 原生 KV-AllGather CP。分块 loss 不能与覆盖 `model.head`、`model` 或根模块的激活卸载配置同时使用。有标签时分块模式只返回 loss，`logits` 为 `None`。
- `training`：默认`micro_batch_size: 1`、`gradient_accumulation_steps: 4`、`optimizer: adamw`和`train_iters: 2000`；学习率及batch参数按训练计划调整。
- 模型不再提供`max_batch_size`。普通缓存按实际输入batch初始化；Host Engram按实际查询量管理容量，无需从训练框架传入microbatch。ElasticBuffer在查询时统一EP长度并复用对应容量的实例，前后向绑定同一实例；纯PyTorch后端按实际接收行数扩容并复用pinned暂存区；冻结的Host表不建立反向上下文。调整训练或验证batch无需同步修改模型JSON。ElasticBuffer每次查询新增一次EP长度同步，其性能开销需上机验证。
- `tools`：profiling仅采rank0，窗口为[9,10)，warmup=1。默认MXFP8配置使用`analyse_flag: false`，训练期间只采集、结束后手动解析；BF16配置使用`analyse_flag: true`在线解析。显存快照采第12–13步、rank0。`run.sh`直接使用YAML中的采集配置。

`run.sh`只接收一个参数：用空格分隔并整体加引号的IP列表。第一个IP为主节点，列表顺序决定从0开始的`NODE_RANK`；脚本将列表与本机IPv4地址精确匹配，并将对应网卡用于HCCL和Gloo通信。每台机器使用8卡，主节点端口为6300，机器数由IP列表长度决定；本16卡配置需提供两台机器的IP。

### 3. 启动训练

启动前在两台机器激活已安装FSDPTraining和FSDPTurbo的Python环境，并加载配套CANN及自定义算子环境，确认`ifconfig`和`torchrun`可用。使用Training的FSDP补丁路径时设置`MM_FSDP_BACKEND=training`。

脚本设置显式CPU绑定、`TASK_QUEUE_ENABLE=2`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`，以及HCCL设备侧和主机侧端口范围为`auto`。更换机器时需按实际CPU拓扑调整`CPU_AFFINITY_CONF`。

在两台机器的FSDPTraining仓库根目录执行相同命令，启动**40L48E减参模型的16卡Ascend 950PR&950DT系列产品**用例。将示例IP替换为两台机器实际用于通信的IPv4地址，并保持列表顺序一致：

```shell
bash tests/poc/deepseek_v41/run.sh "192.168.0.1 192.168.0.2"
```

脚本默认读取`tests/poc/deepseek_v41/config_4k_16p_A5_fp8.yaml`。使用BF16配置时，在两台机器上分别执行：

```shell
CONFIG_FILE=tests/poc/deepseek_v41/config_4k_16p_A5_bf16.yaml \
bash tests/poc/deepseek_v41/run.sh "192.168.0.1 192.168.0.2"
```

可通过环境变量`CONFIG_FILE`指定其他配置。打屏日志保存到各机器仓库根目录的`dsv41_8p_0.log`或`dsv41_8p_1.log`；profiling和显存快照按YAML分别输出到`profiles/dsv41_profile/`和`snapshot/dsv41_snapshot/`。数据集缓存默认位于`cache_dir/`。

训练结束后，可在相同环境中手动解析profiling：

```shell
python -m fsdp_training.tools.profiler \
    --profiler-path profiles/dsv41_profile \
    --max-process-number 1 --export-type text --export-type db
```

当前默认仅rank0采集，在主节点解析一次即可。
