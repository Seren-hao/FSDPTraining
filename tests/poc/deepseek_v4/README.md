# DeepSeek-V4 减参模型用例使用指南

> **适用范围：本目录提供 DeepSeek-V4 Flash 的减参训练用例。** 模型保留 43 层主干，每个 MoE 层设有 32 个路由专家和 1 个共享专家，关闭 MTP。这里的“减参”描述模型规模，与是否更新全部可训练参数是不同概念。

| 启动脚本 | 训练配置 | 模型架构配置 | 减参模型规模 |
| --- | --- | --- | --- |
| [finetune_deepseekv4_32E.sh](./finetune_deepseekv4_32E.sh) | [deepseekv4_32E_4k_bf16_config.yaml](./deepseekv4_32E_4k_bf16_config.yaml) | [config_43L_32E.json](./model_config/config_43L_32E.json) | 43 层，每个 MoE 层 32 个路由专家，单机 8 卡 A5 |

当前配置未设置 `training.load`，默认按减参结构随机初始化。其运行结果不能直接代表原始完整规模模型的显存占用、训练性能或收敛表现。

## 目录

- [环境安装](#环境安装)
  - [安装 CANN](#1-安装-cann)
  - [搭建 Python 环境](#2-搭建-python-环境)
  - [安装 Triton-Ascend（按需）](#3-安装-triton-ascend按需)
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

### 3. 安装 Triton-Ascend（按需）

本用例在 YAML 中显式指定的算子后端为 `ascendc`。若所用环境或额外启用的算子需要 Triton-Ascend，可按下文安装。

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

DeepSeek-V4的模型实现来自FSDPTurbo，减参模型架构JSON由本仓库的 `tests/poc/deepseek_v4/model_config/` 提供。以下从FSDPTraining仓库根目录安装FSDPTurbo，将两个仓库放在同一级目录：

```shell
git clone https://gitcode.com/Ascend/FSDPTurbo.git ../FSDPTurbo
python -m pip install -e ../FSDPTurbo
```

如果已有本地 FSDPTurbo 工作区，跳过克隆步骤并将安装路径替换为实际路径。请按 FSDPTurbo 中 AscendC 算子的要求准备配套依赖。

---

## 减参模型训练

### 1. 准备工作

启动前准备好以下内容：

- 包含 tokenizer 文件的 DeepSeek-V4 目录。随机初始化用例只需 tokenizer，模型架构来自本目录的 [config_43L_32E.json](./model_config/config_43L_32E.json)。
- 目前支持纯文本 JSONL 训练数据。每行准备一条包含 `text` 字段的记录，例如 `{"text": "训练样本内容"}`。

### 2. 配置参数

编辑 `tests/poc/deepseek_v4/deepseekv4_32E_4k_bf16_config.yaml`：

- 在 `data.dataset_param.preprocess_parameters.model_name_or_path` 中填写 tokenizer 路径，并保留 `&TOKENIZER_PATH`。模型配置中的 `model.model_name_or_path` 引用同一路径。
- 在 `data.dataset_param.basic_parameters.dataset` 中填写训练数据路径。默认使用 `lf` 数据集和 `llm_pretrain` collator，开启 packing，序列长度为 4096。
- `model.config_path` 指向本目录的 DeepSeek-V4 Hugging Face 格式架构 JSON。
- 并行配置为 FSDP=8、EP=8、CP=1，专家分发使用 MC2，启用固定路由。
- `model.ops_rms_norm`、`model.ops_clipped_swiglu`、`model.ops_mhc_pre_sinkhorn`、`model.ops_mhc_post` 和 `model.ops_rope` 均设为 `ascendc`。稀疏注意力和融合 Lightning Indexer 分别由 `model.use_sparse_flash_attn` 和 `model.use_fused_lightning_indexer` 启用。
- 默认对所有解码层开启激活重计算，采用模型返回的 loss，关闭分块 loss。
- 默认运行 55 步，微批次大小为 2，梯度累积步数为 1，优化器使用 AdamW。
- `tools.profile` 默认关闭静态性能采集，配置采集第 9 至 10 步，预热 1 步。当前输出目录为 `./profiles/dsv4_profile`，可通过 `tools.profile.static_param.save_path` 修改。

### 3. 启动训练

在单机 8 卡 环境中，从 FSDPTraining 仓库根目录执行：

```shell
bash tests/poc/deepseek_v4/finetune_deepseekv4_32E.sh
```

脚本默认启动 8 个进程并读取 `deepseekv4_32E_4k_bf16_config.yaml`。可通过 `MASTER_PORT` 修改主进程端口，默认值为 6000。训练日志写入 `logs/` 目录。
