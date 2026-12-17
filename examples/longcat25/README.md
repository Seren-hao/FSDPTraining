# LongCat-2.5 使用指南

## 目录

- [版本说明](#版本说明)
  - [参考实现](#参考实现)
  - [变更记录](#变更记录)
- [环境安装](#环境安装)
  - [1. 环境准备](#1-环境准备)
  - [2. 环境搭建](#2-环境搭建)
  - [3. 安装配套版本的Triton-Ascend](#3-安装配套版本的triton-ascend)
  - [4. 安装FSDPTurbo](#4-安装fsdpturbo)
- [权重下载及转换](#权重下载及转换)
  - [1. 权重下载](#1-权重下载)
  - [2. 转换为 DCP 格式](#2-转换为-dcp-格式)
- [数据集准备及处理](#数据集准备及处理)
- [训练](#训练)
  - [1. 准备工作](#1-准备工作)
  - [2. 配置参数](#2-配置参数)
  - [3. 受限场景支持](#3-受限场景支持)
  - [4. 启动训练](#4-启动训练)
- [环境变量声明](#环境变量声明)
- [注意事项](#注意事项)

## 版本说明

> 当前版本支持基于 FSDPTraining 与 FSDPTurbo 的 LongCat-2.5 训练流程，使用前请先阅读[受限场景支持](#3-受限场景支持)章节。

LongCat-2.5 的模型插件位于 `fsdp_training/models/longcat25`，注册名为 `longcat25`；模型结构、稀疏注意力、专家并行及融合算子由 FSDPTurbo 的 `fsdp_turbo.models.longcat.longcat25` 提供。

### 参考实现

```shell
url=https://huggingface.co/meituan-longcat/LongCat-2.5
```

### 变更记录

2026.12: 支持LongCat-2.5模型训练

---

## 环境安装

### 1. 环境准备

请参考[源码安装指南](../../docs/zh/getting_started/install_guide.md)，安装配套版本的 NPU 驱动固件与 CANN 软件（Toolkit、ops 等），并在当前终端加载环境变量：

```bash
npu-smi info
source /usr/local/Ascend/cann/set_env.sh
```

以上命令以 root 用户默认安装路径为例。如果 CANN 安装在其他目录，请同步修改 [finetune_longcat25_a5.sh](./finetune_longcat25_a5.sh) 或 [finetune_longcat25_a3.sh](./finetune_longcat25_a3.sh) 中的 `set_env.sh` 路径。

### 2. 环境搭建

在同一父目录下克隆 FSDPTraining 和 FSDPTurbo，进入 FSDPTraining 根目录创建并激活 Python 环境，安装训练依赖：

```bash
git clone -b main https://gitcode.com/Ascend/FSDPTraining.git
git clone -b main https://gitcode.com/Ascend/FSDPTurbo.git
cd FSDPTraining
conda create -n longcat25 python=3.12 -y
conda activate longcat25
python -m pip install -e . torch-npu==2.10.0.post7 torchvision==0.25.0
```

后续命令均在 FSDPTraining 仓库根目录执行。Python、PyTorch、TorchNPU、torchvision 与 CANN 的配套关系参见[源码安装指南](../../docs/zh/getting_started/install_guide.md)。

### 3. 安装配套版本的Triton-Ascend

Triton-Ascend 以预编译 wheel 形式发布，直接从昇腾 PyPI 源安装经验证的配套版本，无需源码编译；版本需与当前 PyTorch 和 TorchNPU 配套（参见[源码安装指南](../../docs/zh/getting_started/install_guide.md)）：

```bash
python -m pip install triton==3.6.0 triton-ascend==3.6.0.post3 \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/
python -c "from importlib.metadata import version; print('Triton-Ascend:', version('triton-ascend'))"
```

### 4. 安装FSDPTurbo

FSDPTurbo 必须与 FSDPTraining 安装在同一 Python 环境中。安装后检查稀疏注意力与 MC2 专家通信的前反向接口是否可正常导入：

```bash
python -m pip install -e ../FSDPTurbo
python - <<'PY'
import torch_npu
from fsdp_turbo.models.longcat.longcat25 import LongCatForCausalLM

for name in (
    "npu_sparse_flash_attention",
    "npu_sparse_flash_attention_grad",
    "npu_alltoallv_gmm",
    "npu_gmm_alltoallv",
):
    assert hasattr(torch_npu, name), f"缺少 torch_npu.{name}，请检查 TorchNPU 与 CANN 版本"
print("LongCat-2.5 导入和算子接口检查通过")
PY
```

---

## 权重下载及转换

### 1. 权重下载

从 Hugging Face 下载 LongCat-2.5 模型权重至 `./LongCat-2.5`，保留 `config.json`、分词器、聊天模板及 safetensors 权重分片和索引：

```bash
hf download meituan-longcat/LongCat-2.5 --local-dir ./LongCat-2.5
```

> [!NOTE]
>
> 如无法顺利访问 Hugging Face 下载资源，可改用其他受信任镜像或内网权重仓，并核对配置文件、分词器及权重文件的完整性。

支持直接在线加载 HF 权重：在配置中将 `model_name_or_path` 与 `training.load` 指向 `./LongCat-2.5`，设置 `load_format: hf`（或 `auto`）、`no_load_optim: true`、`no_load_rng: true`，框架在加载时自动完成参数映射与分组。

### 2. 转换为 DCP 格式

需要提前将 HF 权重转换为适配 FSDP2 分布式训练的 DCP（Distributed Checkpoint）格式以加速加载，或训练结束后导出 HF 权重时，可使用仓内离线转换工具（通用参数与内存估算见[权重转换指南](../../docs/zh/tools/checkpoint_converter.md)）：

```bash
# HF 转 DCP
python -m fsdp_training.checkpoint.offline_converter hf_to_dcp \
  --model_id longcat25 \
  --hf_dir ./LongCat-2.5 \
  --dcp_dir ./ckpt/longcat25-dcp

# 训练后 DCP 转 HF（可选）
python -m fsdp_training.checkpoint.offline_converter dcp_to_hf \
  --model_id longcat25 \
  --dcp_dir ./outputs/longcat25 \
  --hf_dir ./outputs/longcat25_hf \
  --origin_hf_dir ./LongCat-2.5 \
  --to_bf16
```

转换完成后，在训练配置中将 `training.load` 指向 `./ckpt/longcat25-dcp`，并将 `training.load_format` 设为 `dcp`（或保持 `auto`）。

---

## 数据集准备及处理

本示例使用 `dataset_type: lf`、`template: longcat25` 和 `collator_id: longcat25`，默认标注格式为 ShareGPT JSON 数组：

```json
[
  {
    "images": ["red.png"],
    "conversations": [
      {"from": "human", "value": "<image>图片是什么颜色？"},
      {"from": "gpt", "value": "红色。"}
    ]
  }
]
```

- `images` 中的相对路径以配置中的 `dataset_dir` 为基准，图片数量和顺序须与对话中的 `<image>` 一一对应。
- 训练预处理时自动展开图片占位符，无需预先生成视觉 token。纯文本样本填写 `"images": []` 并去掉 `<image>`。
- 若使用 `messages` / `role` / `content` 或单数 `image` 字段（如 LLaVA-Instruct 标注），按实际字段名修改 `data.dataset_param.attr` 映射即可；通用图文数据构建方式可参考[数据构造指南](../../docs/zh/tools/data_construction.md)。

---

## 训练

### 1. 准备工作

配置脚本前请先完成前置准备工作：**环境安装**、**权重下载及转换**、**数据集准备及处理**。

如需多机训练，在启动前于各节点分别设置一致的 `MASTER_ADDR`、`MASTER_PORT`、`NNODES`，以及从 `0` 起依次递增的 `NODE_RANK`：

```shell
MASTER_ADDR=<主节点IP地址>
MASTER_PORT=6000
NNODES=<总节点数量>
NODE_RANK=<当前节点序号>
```

### 2. 配置参数

以下配置项分别位于 [longcat25_config_a5.yaml](./longcat25_config_a5.yaml)（Ascend 950PR&950DT系列产品，单机 8 卡）与 [longcat25_config_a3.yaml](./longcat25_config_a3.yaml)（Atlas A3训练系列产品，单机 16 卡）中：

| 配置项 | 配置路径 | 参数说明 | 调整说明 |
|---|---|---|---|
| `model_id` | `model` | 模型注册名 | 固定为 `longcat25` |
| `model_name_or_path` | `model` / `data->dataset_param->preprocess_parameters` | 模型配置、分词器和聊天模板目录 | 通过 YAML 锚点 `&HF_MODEL_LOAD_PATH` 共享 |
| `fully_shard_parallel_size` | `parallel` | FSDP2 分片并行度 | `auto`（Ascend 950PR&950DT系列产品默认）或 `16`（Atlas A3训练系列产品） |
| `ulysses_parallel_size` | `parallel` | Ulysses 上下文并行度 | 当前保持为 `1` |
| `expert_parallel_size` | `parallel` | EP 专家并行度 | 须整除路由专家数；Ascend 950PR&950DT系列产品默认 `4`，Atlas A3训练系列产品默认 `8` |
| `vocab_parallel_size` | `parallel` | Over-Embedding n-gram 词表并行度（VP） | 须整除总卡数；Ascend 950PR&950DT系列产品默认 `8`，Atlas A3训练系列产品默认 `16` |
| `ep_plan.dispatcher` | `parallel->ep_plan` | EP 调度策略 | Ascend 950PR&950DT系列产品默认 `all2all`（可选 `mc2`），Atlas A3训练系列产品默认 `chunkmoe` |
| `ep_plan.use_fused_ops` | `parallel->ep_plan` | EP 融合算子开关 | Ascend 950PR&950DT系列产品默认 `true`，Atlas A3训练系列产品默认 `false` |
| `ep_plan.moe_num_chunks` | `parallel->ep_plan` | ChunkMoE 固定分块数 | `dispatcher: chunkmoe` 时生效，Atlas A3训练系列产品默认 `4` |
| `num_to_forward_prefetch` / `num_to_backward_prefetch` | `parallel->fsdp_plan` | 前反向参数预取层数 | 默认均为 `1`，减少通信等待 |
| `cutoff_len` / `packing` / `preprocess_on_fly` | `data->dataset_param->basic_parameters` | 序列上限、打包与在线预处理开关 | 默认 `8192`、`packing: true`、`preprocess_on_fly: false` |
| `recompute` | `features` | 激活重计算开关 | 默认 `true`，按 `recompute_plan.apply_modules` 对骨干层重计算 |
| `training.load` / `load_format` | `training` | 初始权重路径与格式 | 未设置时为随机初始化；支持 `hf`、`dcp` 或 `auto` |

【数据目录配置】

根据实际情况修改配置文件中的 `dataset_dir` 与 `dataset` 字段。

示例：若 COCO 2017 图片位于 `./data/coco/train2017/`，LLaVA-Instruct 标注文件位于 `./data/coco/llava_instruct_150k.json`，且标注中 `image` 字段为单文件名（如 `000000033471.jpg`），则：

- `dataset_dir` 配置为 `./data/coco/train2017`；
- `dataset` 配置为 `./data/coco/llava_instruct_150k.json`（同时按标注字段调整 `attr.images: image`）。

> **注意**：`dataset` 从 FSDPTraining 根目录解析，不会自动拼接 `dataset_dir`；`dataset_dir` 仅与标注中的相对图片路径拼接。

【模型保存加载配置】

- `model_name_or_path` 仅用于加载配置、分词器和聊天模板；实际权重通过 `training.load` 指定（支持 `hf` 和 `dcp`，`load_format: auto` 时自动识别）。加载 HF 权重开启新一轮微调时，保留 `no_load_optim: true` 和 `no_load_rng: true`。
- 训练保存路径与间隔通过 `training.save`、`save_format`（默认 `dcp`）和 `save_interval` 配置；默认注释 `training.save` 时不写出检查点。

【EP并行配置】

按实际 NPU 总卡数调整 `expert_parallel_size` 与 `expert_fully_shard_parallel_size`，保持 `expert_parallel_size` 整除模型路由专家数、`EP × EFSDP` 整除总卡数。`dispatcher` 及 `moe_num_chunks` 等参数说明见[专家并行](../../docs/zh/features/distributed/expert_parallel.md)与[ChunkMoE](../../docs/zh/features/distributed/chunk_moe.md)。

【单机运行配置】

- **Ascend 950PR&950DT系列产品**：使用 [longcat25_config_a5.yaml](./longcat25_config_a5.yaml) 和 [finetune_longcat25_a5.sh](./finetune_longcat25_a5.sh)，默认参数如下：

```shell
# 根据实际情况修改 set_env.sh 路径
source /usr/local/Ascend/cann/set_env.sh
NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
```

- **Atlas A3训练系列产品**：单机为 16 卡（`NPUS_PER_NODE=16`），对应配置文件 [longcat25_config_a3.yaml](./longcat25_config_a3.yaml) 与启动脚本 [finetune_longcat25_a3.sh](./finetune_longcat25_a3.sh)。

【多机运行配置】

多机训练时，各节点使用相同的模型、数据和 YAML 配置，按总卡数调整并行度并保持整除约束；各节点设置相同的 `NNODES`、`MASTER_ADDR`、`MASTER_PORT` 及递增的 `NODE_RANK` 后分别执行对应启动脚本。

### 3. 受限场景支持

- **MTP 层关闭**：当前训练入口会自动将模型配置中的 `mtp_num_layers` 从 `3` 调整为 `0`（不启用 MTP）。
- **冻结模块**：模型默认冻结 ViT、视觉量化器和 Indexer，仍对原图执行视觉前向，无需额外配置冻结开关。
- **上下文并行**：当前保持 `ulysses_parallel_size: 1`。
- **单机资源受限**：完整模型微调需要多机资源；在单机受限场景下可仅下载 `config.json` 与分词器，保持 `training.load` 注释并适当调小 `num_layers` / `n_routed_experts` / `oe_vocab_size_ratio` 后验证训练链路。

### 4. 启动训练

(1) 修改对应 YAML 配置（[longcat25_config_a5.yaml](./longcat25_config_a5.yaml) 或 [longcat25_config_a3.yaml](./longcat25_config_a3.yaml)）中的 `model_name_or_path`、`dataset_dir`、`dataset`（以及正式训练时的 `training.load`）路径；

(2) 在 FSDPTraining 根目录按硬件环境执行对应脚本：

```bash
# Ascend 950PR&950DT系列产品（单机 8 卡）
bash examples/longcat25/finetune_longcat25_a5.sh

# Atlas A3训练系列产品（单机 16 卡）
bash examples/longcat25/finetune_longcat25_a3.sh
```

训练日志写入 `logs/train_<YYYYMMDD>_<HHMMSS>_node<NODE_RANK>.log`，确认日志中连续输出有限的 `loss` 值且进程正常退出。

---

## 环境变量声明

| 环境变量 | 描述 | 取值说明 |
|---|---|---|
| `MULTI_STREAM_MEMORY_REUSE` | 配置多流内存复用 | 启动脚本默认设为 `2` |
| `TASK_QUEUE_ENABLE` | 控制 task_queue 算子下发队列优化等级 | `0`：关闭；`1`：Level 1；`2`：Level 2（默认） |
| `ASCEND_LAUNCH_BLOCKING` | 控制算子同步/异步下发 | `0`：异步下发（默认）；`1`：同步调试 |
| `ACLNN_CACHE_LIMIT` | 控制 ACLNN 算子缓存上限 | 启动脚本默认设为 `100000` |
| `CPU_AFFINITY_CONF` | 控制 CPU 端任务绑核策略 | `0`：不绑核；`1`：粗粒度绑核（默认）；`2`：细粒度绑核 |
| `PYTORCH_NPU_ALLOC_CONF` | 控制 NPU 缓存分配器行为 | 默认 `expandable_segments:True` |
| `MM_FSDP_BACKEND` | 指定 FSDP 后端实现 | 默认 `pytorch` |
| `NPUS_PER_NODE` | 单节点启动的 NPU 进程数 | Ascend 950PR&950DT系列产品为 `8`；Atlas A3训练系列产品为 `16` |
| `NNODES` / `NODE_RANK` / `MASTER_ADDR` / `MASTER_PORT` | 分布式节点数量、当前节点序号及主节点通信地址/端口 | 单机默认 `1` / `0` / `localhost` / `6000` |

---

## 注意事项

- 启动脚本默认加载 `/usr/local/Ascend/cann/set_env.sh`，如本机 CANN 安装路径不同需同步修改对应 `.sh` 脚本。
- `dataset` 不会自动拼接 `dataset_dir`，需从 FSDPTraining 根目录填写完整的相对路径或绝对路径。
- SFT 开启 `packing: true` 时，`preprocess_on_fly` 需保持 `false`；预处理会自动按 `cutoff_len - 1` 拼接样本并在整理器中补齐至 `cutoff_len`，配置文件中直接填写目标长度（如 `8192`）即可。
- 若训练过程中遇到模型或数据加载异常，请核对 `training.plugin`（默认包含 `fsdp_training/models/longcat25` 与 `fsdp_training/data/datasets/lf`）及 YAML 中的 `attr` 字段映射。
