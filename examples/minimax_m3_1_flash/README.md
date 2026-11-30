# MiniMax-M3.1-Flash 使用指南

## 目录

- [环境安装](#环境安装)
  - [安装CANN](#1-安装cann)
  - [环境搭建](#2-环境搭建)
  - [安装FSDPTurbo](#3-安装fsdpturbo)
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
conda create -n minimax_m3_1_flash python=3.12
conda activate minimax_m3_1_flash
pip install -e .
```

训练依赖在本仓 `pyproject.toml` 中声明，`pip install -e .` 一并安装。PyTorch、TorchNPU、torchvision 的版本配套关系见 [源码安装指南](../../docs/zh/getting_started/install_guide.md) 的软件版本章节，本示例不额外引入依赖。

MiniMax-M3.1-Flash 不使用 Triton-Ascend、fla-npu 和 MindSpeed-Ops，这三项不需要安装。

### 3. 安装FSDPTurbo

模型结构和前反向计算由 FSDPTurbo 的 `fsdp_turbo.models.minimax.minimax_m3_1_flash` 提供，`fsdp_training/models/minimax_m3_1_flash` 只把该模型注册为 Training 的 `minimax_m3_1_flash`，避免在两个仓库重复维护 modeling。FSDPTurbo 必须和 FSDPTraining 装在同一个 Python 环境：

```shell
cd ..
git clone https://gitcode.com/Ascend/FSDPTurbo.git
pip install -e ./FSDPTurbo
cd FSDPTraining
```

## 权重下载及转换

从模型发布方获取 MiniMax-M3.1-Flash 原始HF权重，放到 `./ckpt/hf_path/MiniMax-M3.1-Flash`。发布的HF权重是量化格式：路由专家为NVFP4，其余线性层为MXFP8。量化和反量化都是离线步骤，与HF/DCP转换分开执行。完整流程如下：

```text
量化HF ──dequantize──► BF16 HF ──hf_to_dcp──► DCP ──训练──► DCP ──dcp_to_hf──► BF16 HF ──quantize──► 量化HF
```

在FSDPTraining根目录执行：

1. 反量化为BF16的HF权重：

   ```shell
   python -m fsdp_training.checkpoint.offline_converter dequantize \
     --model_id minimax_m3_1_flash \
     --hf_dir ./ckpt/hf_path/MiniMax-M3.1-Flash \
     --save_dir ./ckpt/hf_path/MiniMax-M3.1-Flash-bf16
   ```

   - NVFP4专家权重：`weight_packed`（每字节2个E2M1，低4位在前）乘 `weight_scale`（FP8，每16个元素一个），再除以 `weight_global_scale`；
   - MXFP8权重：`weight`（FP8 E4M3）乘 `2^(weight_scale_inv - 127)`（E8M0，每32个元素一个）；
   - 丢弃只用于推理的 `input_global_scale`；
   - 除主权重外，其余文件（tokenizer、processor、`dspark/` 等）原样复制，只删除 `config.json` 中的 `quantization_config`。

2. 转换为DCP权重：

   ```shell
   python -m fsdp_training.checkpoint.offline_converter hf_to_dcp \
     --model_id minimax_m3_1_flash \
     --hf_dir ./ckpt/hf_path/MiniMax-M3.1-Flash-bf16 \
     --dcp_dir ./ckpt/dcp_path/MiniMax-M3.1-Flash-dcp
   ```

   - 路由专家按层堆叠：`experts.{e}.w1/w3.weight` 拼接为 `experts.gate_up_proj [E, 2I, H]`，`experts.{e}.w2.weight` 堆叠为 `experts.down_proj [E, H, I]`；
   - 稠密层和 `shared_experts` 的 `gate_proj`、`up_proj` 拼接为 `gate_up_proj.weight`。

   `hf_to_dcp` 只接受BF16权重，输入量化权重时直接报错并提示先执行 `dequantize`。BF16格式的MiniMax-M3权重可以跳过第1步。

3. 训练后导出为HF权重（可选）。`dcp_to_hf` 导出BF16权重，`--origin_hf_dir` 指向第1步的BF16目录；需要量化格式时再执行 `quantize`，`--origin_hf_dir` 指向原始量化权重，用于确定每个权重的量化格式，并复制原始的 `input_global_scale`、`quantization_config` 和其他资产：

   ```shell
   python -m fsdp_training.checkpoint.offline_converter dcp_to_hf \
     --model_id minimax_m3_1_flash \
     --dcp_dir ./outputs/minimax_m3_1_flash/checkpoints \
     --hf_dir ./outputs/minimax_m3_1_flash/hf_bf16 \
     --origin_hf_dir ./ckpt/hf_path/MiniMax-M3.1-Flash-bf16
   python -m fsdp_training.checkpoint.offline_converter quantize \
     --model_id minimax_m3_1_flash \
     --hf_dir ./outputs/minimax_m3_1_flash/hf_bf16 \
     --save_dir ./outputs/minimax_m3_1_flash/hf_quantized \
     --origin_hf_dir ./ckpt/hf_path/MiniMax-M3.1-Flash
   ```

   与原始权重一致，同一路由专家的 `w1` 和 `w3` 共用一个 `weight_global_scale`（按两者的最大绝对值计算），推理时可以合并为一个gate_up矩阵；`w2` 单独计算。

通用参数和内存说明见 [权重转换指南](../../docs/zh/tools/checkpoint_converter.md)。

训练配置中，`model_name_or_path` 指向第1步的BF16 HF目录（提供config、tokenizer和processor），`training.load` 指向第2步的DCP目录。

> **说明：** 反量化后的BF16权重明显大于原始量化权重，转换前需预留磁盘空间。重新量化会按当前权重重新计算scale，结果与原始量化权重在量化误差范围内一致，不保证逐位相同。

## 数据集准备及处理

本示例使用 `mllm_format` 的图文JSON数据（`dataset_type: lf`），默认放在 `./data/COCO2017/`：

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

图片占位符固定为 `<image>`，对话模板使用仓内已有的 `minimax_m3_vl`。

## 微调

### 1. 准备工作

配置脚本前需要完成前置准备工作，包括：**环境安装**、**权重下载及转换**、**数据集准备及处理**。

### 2. 配置参数

【数据目录配置】

根据实际情况修改 [minimax_m3_1_flash_config.yaml](minimax_m3_1_flash_config.yaml) 中的数据集路径，包括 `dataset_dir`、`dataset`、`cache_dir` 等字段。

示例：如果数据及其对应的json都在 `/home/user/data/` 目录下，其中json路径为 `/home/user/data/mllm_format_llava_instruct_data.json`，此时配置如下：`dataset_dir` 配置为 `/home/user/data/`、`dataset` 配置为 `/home/user/data/mllm_format_llava_instruct_data.json`。

【权重路径配置】

`model.model_name_or_path`、`data.dataset_param.preprocess_parameters.model_name_or_path` 和 `training.load` 都必须指向上一步转换出的DCP目录，不能指向原始HF目录：原始目录的 `config.json` 带 `quantization_config`，权重也没有重排成训练需要的BF16融合布局。

【并行配置】

模型共128个路由专家，`parallel.expert_parallel_size` 必须能整除128。`ep_plan.dispatcher` 可选 `all2all`、`allgather`、`mc2`、`domino`、`chunkmoe`；`ep_plan.enable_ep_balance` 把热点专家复制到空闲EP rank，只支持 `all2all` 和 `allgather`，每个rank最多复制 `max_dup_experts_num` 个专家。

视觉塔默认冻结，`parallel.fsdp_plan.apply_modules` 中只加 `model.vision_tower` 整体、不逐层切分，逐层切分只会增加小通信。开启prefetch时不要随意修改 `apply_modules` 的顺序。

【模型专属配置】

注意力实现分两项配置，与通用的 `attn_implementation` 互不影响：

- `model.attn_implementation`：稠密文本层和视觉塔，示例使用 `flash_attention_2`。
- `model.msa_implementation`：稀疏文本层（带Indexer的层），可选 `eager`、`sdpa`、`flash_attention_2`、`ascendc`；不设置时沿用 `attn_implementation`。该项由FSDPTurbo的MiniMax模型解析和校验，不是Training的通用模型参数。

要启用 MiniMax MSA 算子，设置 `msa_implementation: ascendc`，并使用无 padding 的批次和 `parallel.ulysses_parallel_size: 1`：

```yaml
model:
  attn_implementation: flash_attention_2
  msa_implementation: ascendc
```

稀疏注意力和Lightning Indexer的调优项由FSDPTurbo的 `model.minimax_plan` 承载，不占用Training的通用模型参数。该项可以不写，默认 `index_chunk_size: 2048`，即Indexer每次计算2048个query token，避免在长序列上构造完整的分数矩阵；显存紧张时可以调小：

```yaml
model:
  minimax_plan:
    index_chunk_size: 2048
```

【单机运行配置】

配置 [finetune_minimax_m3_1_flash.sh](finetune_minimax_m3_1_flash.sh) 参数如下：

```shell
# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/cann/set_env.sh
NPUS_PER_NODE=8 # Atlas A3训练系列产品设置为16，Ascend 950PR&950DT系列产品设置为8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
```

多机训练时各节点使用相同的配置文件，分别设置 `NNODES`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。

### 3. 启动微调

启动脚本如下：

```shell
bash examples/minimax_m3_1_flash/finetune_minimax_m3_1_flash.sh
```

训练日志写入 `logs/train_<YYYYMMDD>_<HHMMSS>.log`。
