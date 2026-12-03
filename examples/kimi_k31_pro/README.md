# Kimi K3.1 Pro 使用指南

## 目录

- [环境安装](#环境安装)
  - [安装CANN](#1-安装cann)
  - [环境搭建](#2-环境搭建)
  - [安装FSDPTurbo](#3-安装fsdpturbo)
  - [安装AscendC依赖](#4-安装ascendc依赖)
- [权重下载及转换](#权重下载及转换)
- [数据集准备及处理](#数据集准备及处理)
- [微调](#微调)
  - [准备工作](#1-准备工作)
  - [配置参数](#2-配置参数)
  - [启动微调](#3-启动微调)

## 环境安装

### 1. 安装CANN

安装配套版本的NPU驱动固件、CANN软件（Toolkit、ops和NNAL）并配置CANN环境变量，具体请参考《[CANN 软件安装](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/softwareinst/instg/instg_0000.html)》。

CANN软件提供进程级环境变量设置脚本，训练前需要调用该脚本，否则业务代码将无法执行。

```shell
source /usr/local/Ascend/cann/set_env.sh
```

以上命令以root用户安装后的默认路径为例，请用户根据set_env.sh的实际路径进行替换。

### 2. 环境搭建

拉取FSDPTraining代码仓：

```bash
git clone https://gitcode.com/Ascend/FSDPTraining.git
cd FSDPTraining
# 安装并激活conda环境
conda create -n kimi_k31_pro python=3.12
conda activate kimi_k31_pro
pip install -e .
```

训练依赖在本仓 `pyproject.toml` 中声明，`pip install -e .` 一并安装。PyTorch、TorchNPU、torchvision 的版本配套关系见 [源码安装指南](../../docs/zh/getting_started/install_guide.md) 的软件版本章节。

### 3. 安装FSDPTurbo

Kimi K3.1 Pro 的模型结构、KDA/DSA 算子和专家并行由 FSDPTurbo 的 `fsdp_turbo.models.kimi.kimi_k31_pro` 提供，`fsdp_training/models/kimi_k31_pro` 只负责把该模型注册为 Training 的 `kimi_k31_pro`。FSDPTurbo 必须和 FSDPTraining 装在同一个 Python 环境，并且包含 K3.1 Pro 适配：

```shell
cd ..
git clone https://gitcode.com/Ascend/FSDPTurbo.git
pip install -e ./FSDPTurbo
cd FSDPTraining
```

### 4. 安装AscendC依赖

Kimi 在 Ascend 950PR&950DT系列产品上使用 AscendC 算子实现 KDA、attn_res 和注意力计算。KDA 依赖 `fla-npu`，attn_res 依赖 [ops-transformer](https://gitcode.com/cann/ops-transformer)，部分融合算子还需要 [MindSpeed-Ops](https://gitcode.com/Ascend/MindSpeed-Ops)。缺少对应依赖时算子会回退到 Triton 或 eager，功能和精度不变，但性能会下降。DSA 的稀疏注意力还需要配套版本的 TorchNPU 和 CANN 算子包。

`fla-npu` 按训练设备选择包名，并从昇腾 wheel 源安装：

```shell
# Ascend 950PR&950DT系列产品；Atlas A3/A2训练系列产品换成 flash-linear-attention-npu-a3/a2
pip install flash-linear-attention-npu-a5==26.10.0 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi/
```

fla-npu 的 wheel 必须与当前 PyTorch、TorchNPU 和 CANN 配套；没有匹配的预编译 wheel 时，按 [fla-npu 仓](https://github.com/flashserve/flash-linear-attention-npu) 的说明从源码构建。

Kimi K3.1 Pro 在 Ascend 950PR&950DT系列产品上还需要安装 MindSpeed-Ops：

```shell
git clone https://gitcode.com/Ascend/MindSpeed-Ops.git
cd MindSpeed-Ops
pip install -e . --no-build-isolation --no-deps
cd ..
```

attn_res 的 AscendC 实现需要安装 ops-transformer。Atlas A2训练系列产品使用 `ascend910b`，Atlas A3训练系列产品使用 `ascend910_93`，Ascend 950PR&950DT系列产品使用 `Ascend950`：

```shell
git clone https://gitcode.com/cann/ops-transformer.git
cd ops-transformer
git checkout a041b05638
source /usr/local/Ascend/cann/set_env.sh
soc_series=ascend910_93
bash build.sh --pkg --soc=${soc_series} --ops=block_attention_residuals,block_attention_residuals_grad -j16
bash build/cann-ops-transformer-custom_linux-aarch64.run
bash build.sh --torch_extension
pip install torch_extension/dist/*.whl --force-reinstall --no-deps
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
cd ..
```

安装后可以用 `python -c "from cann_ops_transformer import block_attention_residuals"` 验证前向接口可以导入。训练启动前，每个终端都要加载 CANN 环境并设置上面的 `LD_LIBRARY_PATH`。

DSA 的 AscendC 实现使用 TorchNPU 的 `npu_sparse_flash_attention` 和 `npu_sparse_flash_attention_grad`，需要 TorchNPU 和 CANN 提供对应接口；缺少接口时 DSA 无法使用 AscendC 实现。Indexer KL 只在 Ascend 950PR&950DT系列产品且开启梯度时计算。

## 权重下载及转换

从模型发布方获取 Kimi-K3.1-Pro 权重，放到 `./resources/Kimi-K3.1-Pro`。当前入口使用 BF16 HF 权重；如果拿到的是 MXFP4 等量化权重，需要先按发布方提供的工具转换为 BF16，本示例不包含反量化步骤。目录至少包含 `config.json`、tokenizer、processor 和 safetensors 权重。

示例默认不设置 `training.load`，使用随机初始化拉起训练流程，只需要 config、tokenizer 和 processor。正式微调前把 BF16 HF 权重转换为 DCP：

```shell
python -m fsdp_training.checkpoint.offline_converter hf_to_dcp \
  --model_id kimi_k31_pro \
  --hf_dir ./resources/Kimi-K3.1-Pro \
  --dcp_dir ./ckpt/kimi_k31_pro-dcp
```

转换时路由专家按层合并：`experts.{e}.w1.weight` 和 `experts.{e}.w3.weight` 拼成 `experts.gate_up_proj`，`experts.{e}.w2.weight` 堆叠为 `experts.down_proj`；其余权重按原名透传。转换完成后在配置中设置 `training.load: ./ckpt/kimi_k31_pro-dcp`，`load_format` 保持默认的 `dcp`。

训练结束导出 HF 权重：

```shell
python -m fsdp_training.checkpoint.offline_converter dcp_to_hf \
  --model_id kimi_k31_pro \
  --dcp_dir ./outputs/kimi_k31_pro \
  --hf_dir ./outputs/kimi_k31_pro_hf \
  --origin_hf_dir ./resources/Kimi-K3.1-Pro
```

通用参数和内存说明见 [权重转换指南](../../docs/zh/tools/checkpoint_converter.md)。

## 数据集准备及处理

本示例使用 `dataset_type: lf` 的图文 JSON 数据，默认放在 `./data/kimi_k31_pro.jsonl`：

```json
[
  {
    "messages": [
      {"role": "user", "content": "<image>What is in the picture?"},
      {"role": "assistant", "content": "A red circle on a light background."}
    ],
    "images": ["img_000.jpg"]
  }
]
```

图片占位符固定为 `<image>`，图片路径相对 `dataset_dir`，对话模板使用仓内已有的 `kimi_k3`。按实际路径修改配置中的 `dataset_dir`、`dataset` 和 `cache_dir`。

示例默认关闭 packing。需要开启时设置 `data.dataset_param.basic_parameters.packing: true`，并保持 micro batch size 为 1、CP/TP 为 1。

## 微调

### 1. 准备工作

配置脚本前需要完成前置准备工作，包括：**环境安装**、**权重下载及转换**、**数据集准备及处理**。

### 2. 配置参数

【数据目录配置】

根据实际情况修改 [kimi_k31_pro_config.yaml](kimi_k31_pro_config.yaml) 中的数据集路径，包括 `dataset_dir`、`dataset`、`cache_dir` 等字段。

【权重路径配置】

`model.model_name_or_path` 和 `data.dataset_param.preprocess_parameters.model_name_or_path` 指向 BF16 HF 目录，用于加载 config、tokenizer 和 processor；`training.load` 指向 DCP 权重目录。使用随机初始化时可以只保留 HF 目录的 config 和 tokenizer 资源。

【并行配置】

示例：使用单机 8 张昇腾 NPU 时，可以配置：`fully_shard_parallel_size: 8`、`expert_parallel_size: 8`、`expert_fully_shard_parallel_size: 1`，`ep_plan.dispatcher` 为 `custom_ep_forward_fused`。改变 NPU 数量时同步调整这些并行度，并保证与专家数满足整除关系。

【保存配置】

`training.save` 为 `./outputs/kimi_k31_pro`，`save_format: dcp`，每 100 步保存一次。

### 3. 启动微调

启动脚本如下：

```shell
bash examples/kimi_k31_pro/finetune_kimi_k31_pro.sh
```

脚本会加载 CANN 环境、按单机 8 张昇腾 NPU 启动训练，并把日志写入 `logs/train_kimi_k31_pro_<时间>.log`。可以用 `NPUS_PER_NODE`、`NNODES`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT` 调整分布式参数，用 `CONFIG_PATH` 指定配置文件，其余参数原样传给 `fsdp_training/train/trainer.py`：

```shell
CONFIG_PATH=examples/kimi_k31_pro/kimi_k31_pro_config.yaml \
bash examples/kimi_k31_pro/finetune_kimi_k31_pro.sh \
  model.model_name_or_path=/path/to/Kimi-K3.1-Pro
```

若 NPU 资源有限，可以使用减参配置：把模型 `config.json` 中 `text_config.num_hidden_layers` 设为 8、`num_experts` 设为 24，其余结构参数保持不变；同时把 `parallel.expert_parallel_size` 设为 4。
