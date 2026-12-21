# Qwen4-35B-A3B 使用指南

## 目录

- [环境安装](#环境安装)
  - [安装CANN](#1-安装cann)
  - [环境搭建](#2-环境搭建)
  - [安装FSDPTurbo](#3-安装fsdpturbo)
- [微调](#微调)
  - [准备工作](#1-准备工作)
  - [配置参数](#2-配置参数)
  - [启动微调](#3-启动微调)
  - [LoRA 微调](#4-lora-微调)

## 环境安装

### 1. 安装CANN

按 [FSDPTraining 源码安装指南](../../docs/zh/getting_started/install_guide.md) 安装与设备配套的驱动和 CANN，然后加载环境变量。

```shell
source /usr/local/Ascend/cann/set_env.sh
```

如果 CANN 安装在其他目录，同步修改启动脚本 [finetune_qwen4_35B.sh](./finetune_qwen4_35B.sh) 中的 `set_env.sh` 路径。

### 2. 环境搭建

在同一父目录下克隆 FSDPTraining 和 FSDPTurbo，然后进入 FSDPTraining 仓库根目录。

```bash
git clone https://gitcode.com/Ascend/FSDPTraining.git
git clone https://gitcode.com/Ascend/FSDPTurbo.git
cd FSDPTraining
```

创建 Qwen4 专用环境，并按上述安装指南准备 PyTorch 2.10.0 和配套的 torch_npu。

```bash
conda create -n qwen4_moe python=3.12
conda activate qwen4_moe
pip install -e .
```

### 3. 安装FSDPTurbo

在 FSDPTraining 仓库根目录安装包含 Qwen4 模型实现的 FSDPTurbo，然后将专用环境中的 Transformers 切换到 5.26.0 并检查导入。

```bash
pip install -e ../FSDPTurbo
python -m pip install "transformers==5.26.0"
python -c "from transformers import Qwen4MoeForConditionalGeneration"
python -c "from fsdp_turbo.models.qwen.qwen4_moe import Qwen4MoeForConditionalGeneration"
```

---

## 微调

### 1. 准备工作

本示例使用单机 8 张昇腾 NPU 对 Qwen4-35B-A3B 进行全参数图文指令微调。以下命令均在 FSDPTraining 仓库根目录执行。

**权重下载与加载**

下载官方 HF 权重，保留配置、tokenizer、processor、权重分片和索引：

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir ./ckpt/Qwen4-35B-A3B
```

默认使用 `training.load_format: hf`，直接从官方 HF 目录读取权重。普通示例使用 `./ckpt/Qwen4-35B-A3B`。

使用已转换的 DCP 时，将 `training.load_format` 改为 `dcp`，将 `training.load` 指向转换后的 checkpoint 根目录（包含 `release/` 的上一级）。模型配置和 tokenizer/processor 的 `model_name_or_path` 仍指向官方 HF 目录。

**数据集准备及处理**

示例使用 `lf` 数据集、`qwen4_vl_nothink` 对话模板和 `qwen3vl` collator。默认标注文件为 `./data/qwen4_sft_4k/train.json`。每条样本包含 `messages` 和 `images`，图片路径可相对于 `dataset_dir`，按对话中 `<image>` 出现的顺序排列。以下为一条样本的格式：

```json
[
  {
    "messages": [
      {"role": "user", "content": "<image>图中有几个杯子？"},
      {"role": "assistant", "content": "两个。"}
    ],
    "images": ["images/cups.jpg"]
  }
]
```

需要训练带推理过程的数据时，将模板切换为 `qwen4_vl_think`。assistant 内容应包含完整的 `<think>推理内容</think>` 和最终回答；

**真实数据。** 使用 COCO train2017 和 LLaVA-Instruct 标注时，先将对话整理为上述格式，再把 `data.dataset_param.basic_parameters` 中的 `dataset_dir` 指向图片根目录，`dataset` 指向标注文件，`cache_dir` 指向可写的缓存目录。

### 2. 配置参数

编辑 [qwen4_35B_config.yaml](./qwen4_35B_config.yaml) 配置数据、模型和训练参数。

【GDN与QSA】

示例使用`model.gdn_implementation: ascendc`和`model.gdn_qk_l2norm_mode: external`。请安装支持分组头的FLA和提供`mindspeed_ops.api.triton.l2norm`的MindSpeed Ops。非重入重计算时，`features.recompute_plan.op_replay_scopes`中的`gdn_core_raw`缓存`fsdp_turbo.chunk_gdn_core_fwd.default`的结果。切回`fused`或使用`eager`时，删除`gdn_core_raw`这一项，并移除`gdn_qk_l2norm_mode`（默认`fused`）。

`model.qsa_implementation`选择注意力实现。示例显式固定`lightning_indexer_v2_implementation: ascendc`和`qsa_id2mask_implementation: triton`，避免后端自动派发到较慢实现。需要安装与当前CANN和torch_npu匹配的Lightning Indexer V2 Ascend算子及Triton环境。

QHC默认使用`qhc_implementation: ascendc`，并对attention和MLP残差都启用融合注入。该后端需要安装匹配环境的`cann_ops_transformer_custom` Python wheel和对应的QHC `.run`算子包；缺少时请按算子发布说明安装，或将QHC切换为`triton`。

【数据目录配置】

在 `data.dataset_param.basic_parameters` 中设置 `dataset_dir`、`dataset` 和 `cache_dir`。示例的序列长度上限为 `cutoff_len: 4096`，`train_on_prompt: false` 表示仅使用助手回复计算 loss，collator 会忽略 padding。

【权重加载与保存配置】

| 配置字段 | 目录及用途 |
| --- | --- |
| `model.model_name_or_path`、`data.dataset_param.preprocess_parameters.model_name_or_path` | 原始 HF 目录，分别读取模型配置和图文预处理资源 |
| `training.load` | 官方 HF 模型目录，或与 `load_format: dcp` 配套的 checkpoint 根目录。 |

从预训练权重开始新一轮 SFT 时，保留 `training.load`、`load_format: hf`、`load_strict: true`、`no_load_optim: true` 和 `no_load_rng: true`。这条路径只加载模型参数，可直接使用官方 HF safetensors，无需离线生成 DCP。

默认 `training.save: ''`、`save_interval: 0`，仅记录训练日志。需要保留训练状态时，在 `training` 中设置保存目录和正数间隔，例如 `save: ./ckpt/qwen4_sft`、`save_interval: 10`，并保留 `save_format: dcp`、`no_save_optim: false`、`no_save_rng: false`。

【单机运行配置】

[finetune_qwen4_35B.sh](./finetune_qwen4_35B.sh) 默认使用以下单机参数。

```shell
NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
```

### 3. 启动微调

启动脚本: 

```shell
bash examples/qwen4_moe/finetune_qwen4_35B.sh
```

日志保存在仓库根目录的 `logs/train_日期_时间.log`。可按步查看 `loss`、`grad norm` 和 `elapsed time per iteration`。

### 4. LoRA 微调

在 [qwen4_35B_config.yaml](./qwen4_35B_config.yaml) 的 `training` 下添加 `lora` 配置，将 `training.lora.enable` 设为 `true`，然后使用第 3 节的脚本启动微调。

目标模块选择、适配器权重的保存与加载，以及合并到 HF 权重的方法，见 [LoRA 微调文档](../../docs/zh/tasks/lora_finetune.md)。

### Host VP

`qwen4_35B_config.yaml`默认启用Host VP，将PLE词表分片和SparseAdam状态放在CPU内存中，以降低8卡训练的NPU显存压力；请预留足够的主机内存。若主机内存不足，可将`parallel.vp_plan.host_by_cpu`设为`false`，并同时将`parallel.vp_plan.prefetch`设为`false`，让PLE状态保留在设备侧；Host VP关闭时不能启用VP prefetch。
