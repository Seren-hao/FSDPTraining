# MiniMax-H3 使用指南（FSDPTraining）

## 目录

- [版本说明](#版本说明)
  - [参考实现](#参考实现)
  - [支持范围](#支持范围)
- [环境安装](#环境安装)
- [权重下载](#权重下载)
- [数据集准备及处理](#数据集准备及处理)
  - [任务与缓存格式](#任务与缓存格式)
  - [生成预计算缓存](#生成预计算缓存)
- [微调](#微调)
  - [配置文件](#配置文件)
  - [启动训练](#启动训练)
  - [正式训练配置](#正式训练配置)
- [环境变量声明](#环境变量声明)
- [注意事项](#注意事项)
  - [GPU\NPU BF16 反向精度注意事项](#gpunpu-bf16-反向精度注意事项)

## 版本说明

### 参考实现

MiniMax-H3 的 DiT 结构、权重命名、数据预处理和 Flow Matching 训练语义参考
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)：

```text
url=https://github.com/modelscope/DiffSynth-Studio.git
commit_id=0ad850953156c028c6334ea8c17c50032a1ef169
```

模型权重来自 [MiniMax/MiniMax-H3](https://modelscope.cn/models/MiniMax/MiniMax-H3)。

### 支持范围

当前实现使用 FSDPTraining 和 FSDPTurbo 进行 DiT 全参数微调，不包含 text encoder、
Video VAE 和 Audio VAE 的在线训练。训练数据需要先通过 DiffSynth-Studio 编码为 `.pth` 缓存。
当前提供 FL2VA 训练入口，T2VA 和 Ref2VA 未纳入本示例的支持范围。

| 任务 | 条件输入 | Transformer | 配置文件 | 启动脚本 |
| --- | --- | --- | --- | --- |
| FL2VA | prompt、首帧、尾帧 | `FL2VA/transformer` | `minimax_h3_fl2va.yaml` | `finetune_minimax_h3_fl2va.sh` |

## 环境安装

先安装匹配版本的 Ascend Driver、CANN、PyTorch 和 torch-npu。
本仓要求 Python 3.12、PyTorch 2.10.0 和 Transformers 5.21.0；FSDPTraining 和 FSDPTurbo
需安装在同一个 Python 环境。已有环境时直接激活，不必重复创建。

```bash
git clone https://gitcode.com/Ascend/FSDPTraining.git
git clone https://gitcode.com/Ascend/FSDPTurbo.git
conda create -n minimax_h3 python=3.12 -y
conda activate minimax_h3
python -m pip install -e ./FSDPTurbo -e ./FSDPTraining \
  torch-npu==2.10.0.post7 torchvision==0.25.0 torchaudio==2.10.0 \
  --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
cd FSDPTraining
```

生成 MiniMax-H3 预计算缓存时还需要 DiffSynth-Studio，请根据其安装指南安装依赖。
具体参考 `DiffSynth-Studio/examples/minimax_h3/model_training` 下的脚本。

## 权重下载

FL2VA 使用 FL2VA 权重。在 FSDPTraining 根目录下载到示例 YAML 默认引用的位置：

```bash
python -m pip install modelscope
modelscope download \
  --model MiniMax/MiniMax-H3 \
  --local_dir ./checkpoints/MiniMax-H3 \
  --include 'FL2VA/**' LICENSE README.md
```

训练需要的核心目录如下：

```text
checkpoints/MiniMax-H3/
└── FL2VA/
    ├── transformer/
    ├── text_encoder/
    ├── video_vae/
    └── audio_vae/
```

FSDPTraining 训练阶段只读取 `transformer` 目录；其他组件由 DiffSynth-Studio
在数据预处理阶段使用。已有权重时可建立目录软链接，或修改 YAML 中对应路径。

## 数据集准备及处理

### 任务与缓存格式

FL2VA 的监督目标为目标视频及其同步音频，条件输入为 prompt、首帧和尾帧。
CSV 至少需要以下字段：

```csv
video,prompt,input_audio
videos/example.mp4,"A person is speaking.",videos/example.mp4
```

预计算缓存需包含首尾帧条件 `keyframe_cond_anchor`。
MiniMax-H3 使用 24 FPS；视频高度和宽度需要是 32 的倍数，帧数需要满足 `17n+5`。
修改任务、分辨率或帧数后必须重新生成缓存。

### 生成预计算缓存

使用 DiffSynth-Studio 的 `sft:data_process` 生成缓存，参考入口为：

```text
examples/minimax_h3/model_training/full/MiniMax-H3-FL2VA.sh
```

该文件包含多个数据处理和训练阶段，准备本示例数据时只执行 FL2VA 的数据处理段。
也可以直接调用 DiffSynth-Studio 的统一训练入口，并设置：

- `--task sft:data_process`；
- `--model_id_with_origin_paths` 指向 FL2VA 的 text encoder、Video VAE 和 Audio VAE；
- `--extra_inputs input_audio,input_image,end_image`。

缓存目录结构可以包含 rank 子目录，FSDPTraining 会递归、按路径排序读取所有 `.pth` 文件：

```text
data/minimax_h3/fl2va_cache/
├── 0/
│   ├── 0.pth
│   └── 1.pth
└── 1/
    ├── 0.pth
    └── 1.pth
```

原始视频目录不能直接作为训练 YAML 的 `dataset_dir`；已有缓存可直接指定其目录，
或将 `data/minimax_h3/fl2va_cache` 链接到缓存位置。

## 微调

### 配置文件

示例配置用于单机8卡、100个 optimizer step 的功能和数值验证，使用 BF16
前向、FP32 梯度归约、AdamW、固定数据顺序和固定随机输入。

| 配置项 | FL2VA |
| --- | ---: |
| `dit_num_layers` | 10 |
| `ulysses_parallel_size` | 1 |
| `gradient_accumulation_steps` | 1 |
| `dataset_repeat` | 4 |
| 8卡 global batch | 8 |

当前 `tools.profile.enable=true`，采样范围为 `start_step=10`、`end_step=11`。
配置修改后以实际 YAML 为准。

运行前确认 YAML 中的以下路径与本地资产一致：

| 配置项 | 说明 |
| --- | --- |
| `data.dataset_param.basic_parameters.dataset_dir` | DiffSynth-Studio 生成的 `.pth` 缓存目录 |
| `model.model_name_or_path` | 包含 `config.json` 的 transformer 目录 |
| `training.load` | 初始 HF transformer 权重目录，应与 `model_name_or_path` 一致 |

### 启动训练

激活训练环境后，从 FSDPTraining 仓库根目录运行：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NPUS_PER_NODE=8
bash examples/minimax_h3/finetune_minimax_h3_fl2va.sh
```

启动脚本通过 `ASCEND_ENV` 初始化 CANN，其他安装路径可在运行前设置该变量。
训练日志默认写入 `logs/minimax_h3/train_*.log`。可通过环境变量覆盖配置和日志目录：

```bash
CONFIG_PATH=/path/to/minimax_h3_fl2va.yaml \
LOG_DIR=logs/minimax_h3_custom \
bash examples/minimax_h3/finetune_minimax_h3_fl2va.sh
```

多机训练可设置 `NNODES`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。并行配置变化后，
需要重新计算 data parallel size 和梯度累积步数，以保持预期 global batch。
例如单机8卡改为 `ulysses_parallel_size=2` 时，设 `gradient_accumulation_steps=2` 可保持 global batch 为8。

### 正式训练配置

示例 YAML 保留了减层和确定性设置，适合快速验证，不建议直接作为正式长程训练配置。
正式训练时复制本示例 YAML，并按训练目标调整：

```yaml
data:
  dataset_param:
    basic_parameters:
      dataset_repeat: 1
  dataloader_param:
    shuffle: true

model:
  dit_num_layers: 50
  # 删除 loss_replay_seed

training:
  train_iters: 1000
  clip_grad: 1.0
  save: ./outputs/minimax_h3/checkpoints
  save_format: dcp
  save_interval: 100
  no_save_optim: false
  no_save_rng: false
```

`dit_num_layers` 应与训练目标一致。完整 MiniMax-H3 transformer 包含 50 个 DiT block；
减层仅用于资源受限的开发验证。

默认 `training.save: ''` 不保存checkpoint；仅将 `save_interval` 设为0不会禁止训练结束时保存。

## 环境变量声明

| 环境变量 | 说明 | 默认值 |
| --- | --- | --- |
| `ASCEND_ENV` | CANN 环境初始化脚本 | `/mnt/share/cann_install_path/cann920/ascend-toolkit/set_env.sh` |
| `ASCEND_RT_VISIBLE_DEVICES` | 当前进程可见的 NPU 列表 | `0,1,2,3,4,5,6,7` |
| `NPUS_PER_NODE` | 每节点训练进程数 | `8` |
| `NNODES` | 节点数 | `1` |
| `NODE_RANK` | 当前节点编号 | `0` |
| `MASTER_ADDR` | 主节点地址 | `localhost` |
| `MASTER_PORT` | torchrun rendezvous 端口 | `29635` |
| `CONFIG_PATH` | 训练 YAML 路径 | 本目录 `minimax_h3_fl2va.yaml` |
| `LOG_DIR` | 训练日志目录 | `logs/minimax_h3` |
| `HCCL_DETERMINISTIC` | HCCL 确定性计算开关，脚本固定设置 | `True` |
| `PYTORCH_NPU_ALLOC_CONF` | torch-npu 内存分配配置 | `expandable_segments:True` |

## 注意事项

- FL2VA 必须加载 FL2VA transformer，并使用包含首尾帧条件的 FL2VA 缓存；
- `model.model_name_or_path` 与 `training.load` 应指向同一份初始 transformer 权重；
- `ulysses_parallel_size > 1` 时需要使用 `flash_attention_2`，Attention head数须能被并行度整除；
- 当前只支持 Ulysses CP，`ring_attention_size` 保持为1，`micro_batch_size` 保持为1；
- 不要移除或将 AdaLN 调制函数中的 `.float()` 移到 `index_select` 之后；这会改变 BF16
  反向重复索引的累加精度，导致训练轨迹分叉；
- 示例配置的 `loss_replay_seed` 和固定数据顺序用于确定性验证，正式训练应按实际任务配置。
  `loss_replay_seed` 固定噪声及 timestep 随机输入，不复用loss值；跨仓对照时两边应使用相同层数及训练设置。

### GPU\NPU BF16 反向精度注意事项

MiniMax-H3 的 AdaLN 调制会使用 `index_select` 从 `shift`、`scale` 和 `gate` 中选择
token 对应的参数行。前向阶段是 gather；反向阶段则需要将重复索引对应的梯度执行
index-add 归约。对 BF16 输入，NPU 的 `index_select` 反向会在归约过程中升精度到
FP32，而 GPU 通常按 BF16 累加，因此会出现以下差异：

- `NPU BF16` 的反向结果接近 `NPU FP32` 和 `GPU FP32`；
- `GPU BF16` 的反向结果可能不同；
- 差异主要出现在训练反向和 optimizer 更新，前向推理不受该反向归约差异影响。

为保持 GPU/NPU 训练精度对齐，AdaLN 调制路径需要在 `index_select` **之前**将参数转为
FP32，并在输出端恢复为输入 dtype。当前实现应保持如下形式：

```python
def _modulate_scale_shift(x, shift, scale, indices):
    return (
        x * (1.0 + scale.float().index_select(0, indices))
        + shift.float().index_select(0, indices)
    ).to(x.dtype)


def _modulate_gate(x, gate, other, indices):
    return (x + gate.float().index_select(0, indices) * other).to(x.dtype)
```

这里的 `.float()` 须位于 `index_select` 前面，才能使反向的重复索引归约使用 FP32
累加；不要求将整个 DiT block、Attention 或推理流程改为 FP32。
