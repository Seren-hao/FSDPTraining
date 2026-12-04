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

**权重下载及转换**

将 [Qwen4-35B-A3B 官方模型](https://huggingface.co/Qwen/Qwen4-35B-A3B) 下载至 `./ckpt/Qwen4-35B-A3B`，保留配置、tokenizer、processor、权重分片及索引。首次训练前运行一次 [prepare_weights.py](./prepare_weights.py)。

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir ./ckpt/Qwen4-35B-A3B
python examples/qwen4_moe/prepare_weights.py \
    ./ckpt/Qwen4-35B-A3B \
    ./ckpt/Qwen4-35B-A3B-training
```

官方权重以 128 个参数保存 PLE 的 n-gram embedding。脚本在 CPU 上加载模型，检查缺失、多余和形状不匹配的参数，将 PLE 表整理成训练模型的单个 embedding 参数，再写出 HF safetensors。请预留整模加载所需的主机内存和一份输出权重的磁盘空间，输出目录须尚未创建。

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

**真实数据。** 使用 COCO train2017 和 LLaVA-Instruct 标注时，先将对话整理为上述格式，再把 `data.dataset_param.basic_parameters` 中的 `dataset_dir` 指向图片根目录，`dataset` 指向标注文件，`cache_dir` 指向可写的缓存目录。

### 2. 配置参数

编辑 [qwen4_35B_config.yaml](./qwen4_35B_config.yaml) 配置数据、模型和训练参数。

【数据目录配置】

在 `data.dataset_param.basic_parameters` 中设置 `dataset_dir`、`dataset` 和 `cache_dir`。示例的序列长度上限为 `cutoff_len: 4096`，`train_on_prompt: false` 表示仅使用助手回复计算 loss，collator 会忽略 padding。

【权重加载与保存配置】

| 配置字段 | 目录及用途 |
| --- | --- |
| `model.model_name_or_path`、`data.dataset_param.preprocess_parameters.model_name_or_path` | 原始 HF 目录，分别读取模型配置和图文预处理资源 |
| `training.load` | 转换后的 HF 目录，训练器根据 VP/FSDP 分片布局把权重加载到各 rank |

从预训练权重开始新一轮 SFT 时，保留 `training.load`、`load_format: hf`、`load_strict: true`、`no_load_optim: true` 和 `no_load_rng: true`。这条路径只加载模型参数，可直接使用准备好的 safetensors，无需离线生成 DCP。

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
