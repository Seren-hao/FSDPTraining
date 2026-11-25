# DeepSeek-V4.1 减参模型用例使用指南

> **适用范围：本目录当前的启动脚本及对应配置均为减参模型用例，非原始完整规模（全参规模）的DeepSeek-V4.1模型训练用例。** 模型通过减少层数、路由专家数等结构参数缩小规模，Engram表项数也缩小了8倍，即为原始规模的1/8；这里的“减参”描述模型规模，与是否更新全部可训练参数是不同概念。

| 启动脚本 | 训练配置 | 模型架构配置 | 减参模型规模 |
| --- | --- | --- | --- |
| [run.sh](./run.sh) | [config_16p_A5.yaml](./config_16p_A5.yaml) | [config_40L_48E.json](./model_config/config_40L_48E.json) | 40层，每个MoE层48个路由专家，16卡A5 |

当前配置未设置 `training.load`，默认按对应减参结构初始化训练。其运行结果不能直接代表原始完整规模模型的显存占用、训练性能或收敛表现。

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
git clone https://gitcode.com/Ascend/FSDPTraining.git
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
git clone https://gitcode.com/Ascend/FSDPTurbo.git ../FSDPTurbo
python -m pip install -e ../FSDPTurbo
```

如果已有本地 FSDPTurbo 工作区，跳过克隆步骤并将安装路径替换为实际路径。当前配置关闭MXFP8量化，但启用了融合算子及PyPTO Engram；请按FSDPTurbo对应算子的要求安装配套依赖。

---

## 减参模型训练

### 1. 准备工作

启动前准备好以下内容：

- 可访问的 DeepSeek-V4.1 模型目录，包含 tokenizer 文件。
- DeepSeek 架构参数 JSON。当前示例通过 `model.config_path` 指向本仓库的 `tests/poc/deepseek_v41/model_config/config_40L_48E.json`（40 层、每个MoE层48 个路由专家）；当前 Turbo 参数构造器要求与其 `ModelArgs` 匹配的字段格式，不能直接把 HF 原始 `config.json` 当作该 JSON 使用。
- 符合当前多模态数据格式的 JSON/JSONL 数据集，字段需与配置中的 `messages`、`images` 对应。
- 如需从已有训练检查点继续训练，在配置中设置 `training.load`；新初始化训练时不设置该字段。

### 2. 配置参数

编辑 `tests/poc/deepseek_v41/config_16p_A5.yaml`：

- `parallel`：设置 FSDP、EP 等并行规模。
- `data.dataset_param.basic_parameters.dataset`：训练数据文件路径；同时检查 `cutoff_len` 等数据参数。
- `data.dataset_param.dataset_type: deepseek_v41` 选择已注册的数据集工厂，`training.plugin` 需包含 `fsdp_training/data/datasets/deepseek_v41`。DeepSeek 数据适配位于 `datasets/deepseek_v41`，Dataset 使用 Hugging Face 读取和规范化消息，`collator_id: deepseek_v41` 调用 Turbo 渲染消息、分词及处理图像，再由通用 `Trainer.get_dataloader()` 构建 `StatefulDataLoader` 和 sampler。
- 验证集通过通用的 `data.val_dataset_param` 配置，同样使用 `dataset_type: deepseek_v41`。沿用通用限制：当前两种随机 batch sampler 不支持验证所需的 `drop_last: false`；使用这些 sampler 时不要开启验证。
- 图像输入由 Turbo processor 组织为嵌套的 `ImageInput` 列表；本仓 `move_to_device` 原样保留该列表，由 Turbo 模型搬运内部 Tensor，无需模型声明图像透传字段。
- `model.model_name_or_path`：模型/tokenizer 目录。
- `model.config_path`：显式指定 Turbo 架构参数 JSON。
- 算子后端通过`model.ops_<算子名>`配置，例如`model.ops_compressor: eager`，其中`eager`表示PyTorch实现。modeling扫描`model`下所有以`ops_`开头的字段，去掉前缀后传给Turbo；算子名和后端值由Turbo校验，未知算子或非法后端会报错。Training不维护固定算子名单，配置是否影响当前模型取决于模型是否调用对应算子。
- 可通过命令行`model.ops_sparse_flash_mla=eager model.ops_compressor=eager`覆盖YAML；需要覆盖的字段应先在YAML的`model`中配置，值可以为`null`。未配置的字段不传入，`null`原样传递，由Turbo决定默认后端。DeepSeek-V4.1的`ops_partial_rope`默认使用`eager`以保留FP32旋转系数，其他算子按注册表优先级选择。
- POC配置的稀疏注意力、compressor、mHC和视觉注意力使用`ascendc`，`ops_inplace_rope`和`ops_partial_rope`使用`triton`；CI小模型的这些算子均使用`eager`。两份配置的`ops_hf32_linear`和`ops_rope`均使用`ascendc`，`ops_einsum`均使用`eager`。
- `features.enable_chunk_loss`、`features.chunkloss_plan`：DeepSeek 底层调用 Turbo 的分块输出头，保持 `features.loss_cfg.loss_type: raw`。`chunkloss_plan.apply_module` 设置为 `model.head`，`chunk_size` 为正整数（示例为 512），表示每个 chunk 中的 token 数量上限；`impl_type` 仅支持 `legacy`，暂不支持 CCE。旧的 `model.chunk_loss`、`model.chunk_loss_size` 配置应删除。
- `features.recompute`：当前对 `model.layers.{*}.ffn` 和 `model.vision.blocks.{*}.mlp` 开启重计算，未包含MHCPre；不要将配置扩大到整个解码层或注意力模块。
- 优化器和学习率调度统一使用 `training.optimizer`、`lr`、`lr_decay_style`、`lr_warmup_ratio`、`lr_min` 等通用配置。没有 Host Engram 表时保持原有优化器流程；存在时，通用构建器排除 Host 表后构建 dense 优化器（保留参数分组、EP 和学习率缩放），由本仓 `MultiOptimizer` 组合 dense 优化器与 Turbo `ActiveRowAdam`，传入 Host 表缓存的稀疏梯度并管理梯度清理。Training 的 `ModelState` 保存模型权重、Host 表及元数据，`OptimizerState` 保存普通和稀疏优化器状态。scheduler 走通用 `MultiLRScheduler` 分支，按相同的 warmup/decay 规则调度各子优化器，以 `dense`、`engram_sparse` 为键保存状态；不再读取旧的 `model_optimizer` checkpoint、scheduler 列表格式或数字键格式。
- 分块 loss 和 FFN 重计算当前要求关闭 CP。分块 loss 不能与覆盖 `model.head`、`model` 或根模块的激活卸载配置同时使用。有标签时分块模式只返回 loss，`logits` 为 `None`。
- `training.train_iters`：学习率和 batch 参数：按数据量及训练计划调整。

`run.sh` 默认使用两台机器、每台8卡，共16个进程。可通过环境变量设置 `NPUS_PER_NODE`、`NNODES` 和 `MASTER_PORT`，其中 `NPUS_PER_NODE * NNODES` 必须为16。每台机器需设置相同的 `MASTER_ADDR`，并分别设置 `NODE_RANK`。

### 3. 启动训练

在两台机器的FSDPTraining仓库根目录分别运行以下命令，启动 **40L48E减参模型的16卡A5** 用例。将 `<主节点IP>` 替换为两台机器都能访问的主节点地址：

```shell
# 主节点
MASTER_ADDR="<主节点IP>" NODE_RANK=0 bash tests/poc/deepseek_v41/run.sh

# 第二台机器
MASTER_ADDR="<主节点IP>" NODE_RANK=1 bash tests/poc/deepseek_v41/run.sh
```

训练日志写入 `logs/` 目录。
