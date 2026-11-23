# FLUX.3 Image Klein 使用指南（FSDPTraining）

## 目录

- [版本说明](#版本说明)
  - [参考实现](#参考实现)
  - [支持范围](#支持范围)
- [环境安装](#环境安装)
- [权重下载](#权重下载)
- [数据集准备及处理](#数据集准备及处理)
  - [数据格式](#数据格式)
  - [生成预计算缓存](#生成预计算缓存)
- [微调](#微调)
  - [配置文件](#配置文件)
  - [启动训练](#启动训练)
  - [正式训练配置](#正式训练配置)
- [环境变量声明](#环境变量声明)
- [注意事项](#注意事项)

## 版本说明

### 参考实现

FLUX.3 Image Klein 的 DiT 结构、权重命名和 Flow Matching 训练语义参考
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)，模型权重布局
沿用 diffusers 的 `transformer` 目录格式。

模型权重来自 [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs)。

### 支持范围

本示例在 FSDPTraining 中提供预计算缓存数据集、训练配置、分布式启动和 checkpoint
管理；FLUX.3 Image Klein 的模型结构与 Flow Matching 计算由 FSDPTurbo 提供。因此，
FSDPTraining 和 FSDPTurbo 需要安装在同一个 Python 环境中。

当前仅验证文本到图像（T2I）的 DiT 全参数微调。text encoder 和 VAE 不参与在线训练，
仅在执行 `precompute_cache.py` 时用于生成文本 embedding 和图像 latent。

| 任务 | 条件输入 | 配置文件 | 启动脚本 |
| --- | --- | --- | --- |
| T2I | prompt | `flux3_image_klein_config.yaml` | `finetune_flux3_image_klein.sh` |

## 环境安装

先安装匹配版本的 Ascend Driver、CANN、PyTorch 和 torch-npu。
本仓要求 Python 3.12 和 PyTorch 2.10.0；FSDPTraining 和 FSDPTurbo 需安装在
同一个 Python 环境。已有环境时直接激活，不必重复创建。

```bash
git clone https://gitcode.com/Ascend/FSDPTraining.git
git clone https://gitcode.com/Ascend/FSDPTurbo.git
conda create -n flux3_image_klein python=3.12 -y
conda activate flux3_image_klein
python -m pip install -e ./FSDPTurbo -e ./FSDPTraining \
  torch-npu==2.10.0.post7 torchvision==0.25.0 \
  --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
cd FSDPTraining
```

## 权重下载

从模型发布方授权的模型仓库获取权重，并在 FSDPTraining 根目录按示例 YAML 默认路径
整理为以下结构：

```text
../model/
├── transformer/          # DiT，训练阶段读取
├── text_encoder/         # Qwen3-VL，仅离线预计算使用
└── vae/                  # 仅离线预计算使用
```

其中，`transformer/` 至少需要包含 `config.json` 和对应的 safetensors 权重。
FSDPTraining 训练阶段只读取 `transformer/` 和预计算后的 `.pt` 缓存；
`text_encoder/` 与 `vae/` 只在数据预处理阶段加载。已有权重时可建立目录软链接，
或修改 YAML 中对应路径。

## 数据集准备及处理

训练过程分为离线预计算和在线 DiT 训练两个阶段：

```text
训练图片 + 同名文本描述
          │
          ▼
precompute_cache.py
  ├─ Qwen3-VL → prompt_embeds、txt_ids
  └─ VAE      → latents、img_ids
          │
          ▼
每个样本一个 .pt 缓存
          │
          ▼
FSDPTraining + FSDPTurbo → 仅更新 DiT 参数
```

### 数据格式

把训练图片放到一个目录，每张图片可放一个同名 `.txt` 描述文件：

```text
../data/flux3_klein/images/
├── 000.jpg
├── 000.txt
├── 001.jpg
└── 001.txt
```

缺少 `.txt` 时按文件名自动生成占位描述（`A high quality image of <文件名>.`），
正式训练建议提供真实描述。修改分辨率后必须重新生成缓存。

### 生成预计算缓存

```bash
python examples/flux3_image_klein/precompute_cache.py \
  --model-root ../model \
  --image-dir ../data/flux3_klein/images \
  --output-dir ../data/flux3_klein/cache \
  --resolution 256 \
  --device npu:0
```

默认生成的缓存包含：

- `latents`、`img_ids`：目标图像的 latent token 及位置编码；
- `prompt_embeds`、`txt_ids`：文本条件及位置编码。

当前示例仅支持 T2I。`precompute_cache.py` 中的 `--with-image-cond` 是开发验证
选项，它使用目标图自身生成 `image_cond_latents` 和 `image_cond_ids`，仅用于检查参考图
分支的张量链路，不等同于基于独立 `edit_image` 的参考图编辑训练。

原始图片目录不能直接作为训练 YAML 的 `dataset_dir`；该字段必须指向
`precompute_cache.py` 输出的缓存目录。已有缓存可直接指定其目录，或将
`../data/flux3_klein/cache` 链接到缓存位置。

## 微调

### 配置文件

运行前至少修改YAML中的以下配置：

| 配置项 | 说明 |
| --- | --- |
| `data.dataset_param.basic_parameters.dataset_dir` | `precompute_cache.py` 生成的缓存目录 |
| `model.model_name_or_path` | 包含 `config.json` 的 transformer 目录 |
| `training.load` | 初始 HF transformer 权重目录，应与 `model_name_or_path` 一致 |

示例配置用于单机 8 卡、300 个 optimizer step 的功能验证，使用 BF16 前向、
FP32 梯度归约和 AdamW。

| 配置项 | 默认值 | 说明 |
| --- | ---: | --- |
| `micro_batch_size` | 1 | 当前数据集实现要求为 1 |
| `gradient_accumulation_steps` | 1 | 可通过增大该值扩大有效 global batch |
| `train_iters` | 300 | 仅用于功能验证 |
| `ulysses_parallel_size` | 1 | 当前示例未验证 CP |
| `features.recompute` | false | 256×256 验证默认关闭 |
|  8 卡 global batch | 8 | 假设 8 个数据并行 rank，按照上述配置计算 |

有效 global batch 的计算方式为：

```text
micro_batch_size × data_parallel_size × gradient_accumulation_steps
```

例如 8 个数据并行 rank、`micro_batch_size=1`、梯度累积 4 次时，global batch 为 32。

当前示例要求 `micro_batch_size=1`。不同 prompt 生成的 text token 长度可能不同，而
当前 `collate_fn` 尚未实现按长度分桶或 padding/mask 拼批，因此每个数据并行 rank
每次只读取一个样本。这是当前数据加载实现的限制，不是 FLUX.3 模型结构的限制。

256×256 用于功能验证；1024×1024 需要更多显存和训练时间，此时建议开启
`features.recompute`。

`model` 段的以下开关由 FSDPTurbo 的 `Flux3ForTraining` 读取，用于控制 Flow Matching
训练目标：

| 配置项 | 默认值 | 说明 |
| --- | ---: | --- |
| `num_sigma_steps` | 16 | sigma 离散点数，需与权重蒸馏步数一致 |
| `enable_bsmntw_weight` | false | 按参考配方的 BSMNTW 权重缩放 loss |
| `enable_deterministic_timestep` | false | 由 loss replay 计数推导 sigma step，不随机采样；**必须同时设置 `loss_replay_seed`** |
| `enable_loss_replay_debug` | false | 各 rank 打印 replay 的 sigma、noise 与 loss，用于对账 |
| `loss_replay_seed` | 空 | 回放噪声的基准种子；与 `enable_deterministic_timestep` 成对使用 |

只开 `enable_deterministic_timestep` 而不设 `loss_replay_seed` 时，FSDPTurbo 的
`Flux3ForTraining` 会在构造期抛 `ValueError`，避免整轮训练静默固定在 σ=1.0。

### 启动训练

```bash
cd /path/to/FSDPTraining
export NPUS_PER_NODE=8
bash examples/flux3_image_klein/finetune_flux3_image_klein.sh
```

训练日志默认写入 `logs/train_flux3_image_klein_*.log`。首次功能验证应确认各 rank
正常完成模型加载、optimizer step 持续递增，并且 loss 为有限值，不出现 `NaN` 或
`Inf`。短程 smoke 训练的 loss 可能波动，不要求逐 step 单调下降。

多机训练可设置 `NNODES`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。并行配置
变化后，需要重新计算 data parallel size 和梯度累积步数，以保持预期 global batch。

启动脚本会自动把同级 `FSDPTurbo` 仓库加入 `PYTHONPATH`；如果 Turbo 仓库不在同级
目录，先设置 `FSDP_TURBO_ROOT` 或安装 `fsdp_turbo`。

训练时从离散 sigma 时间表中随机选择一个噪声位置，并构造带噪 latent：

```text
x_sigma = (1 - sigma) * x_0 + sigma * noise
```

模型接收带噪 latent、文本条件、当前 sigma 和下一个目标 sigma，预测 Flow Matching
速度；监督目标为 `noise - x_0`，损失为预测速度与目标速度之间的均方误差。

### 正式训练配置

示例 YAML 面向快速验证，不建议直接作为正式长程训练配置。正式训练时复制本示例
YAML，并按训练目标调整：

```yaml
features:
  # 1024px 训练时开启重计算
  recompute: true

training:
  train_iters: 10000
  lr: 1.0e-5
  # lr_min 必须不大于 lr，否则参数解析阶段报 "Learning rate ... < minimum lr ..."
  lr_min: 1.0e-6
  lr_decay_style: cosine
  lr_warmup_ratio: 0.01
  save: ./outputs/flux3_image_klein/checkpoints
  save_format: dcp
  save_interval: 500
  no_save_optim: false
  no_save_rng: false
```

示例 YAML 默认没有配置有效的 `training.save`，因此不会写出训练 checkpoint。正式训练
需要设置 `training.save`；`save_interval` 仅控制周期保存间隔。

## 环境变量声明

| 环境变量 | 说明 | 默认值 |
| --- | --- | --- |
| `NPUS_PER_NODE` | 每节点训练进程数 | `8` |
| `NNODES` | 节点数 | `1` |
| `NODE_RANK` | 当前节点编号 | `0` |
| `MASTER_ADDR` | 主节点地址 | `localhost` |
| `MASTER_PORT` | torchrun rendezvous 端口 | `6000` |
| `CONFIG_PATH` | 训练 YAML 路径 | 本目录 `flux3_image_klein_config.yaml` |
| `FSDP_TURBO_ROOT` | FSDPTurbo 仓库路径 | 同级 `../FSDPTurbo` |
| `PYTORCH_NPU_ALLOC_CONF` | torch-npu 内存分配配置 | `expandable_segments:True` |
| `TASK_QUEUE_ENABLE` | 下发队列优化开关，脚本固定设置 | `2` |
| `CPU_AFFINITY_CONF` | CPU 亲和性配置，脚本固定设置 | `1` |

## 注意事项

- 启动脚本默认加载 `/usr/local/Ascend/cann/set_env.sh`，如果本机 CANN 安装路径不同，
  需要修改脚本或先在当前 shell 中加载正确的环境；
- 当前只验证 T2I DiT 全参数微调，不包含 LoRA 和独立参考图编辑训练；
- text encoder 和 VAE 只用于离线预计算，不参与在线训练；
- 当前要求 `micro_batch_size=1`，扩大有效 batch 请使用梯度累积；
- 当前示例只验证 `tensor_parallel_size=1`、`ulysses_parallel_size=1`；
- 修改分辨率、文本编码方式或参考图条件后，需要重新生成全部缓存；
- 1024×1024 训练的显存需求显著高于 256×256 smoke 配置，建议开启重计算。
