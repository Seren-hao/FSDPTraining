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
  - [FA 算子重放](#fa-算子重放)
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
commit_id=35e72140b917cfae1ff66932373bb8f83d66e7aa
```

数据预处理依赖上游 PyPI 包 `diffsynth`。该包不随仓库统一安装（训练等其他任务
不需要它），仅生成预计算缓存需要：使用前单独安装锁定版本
`pip install diffsynth==2.2.3`，无需单独克隆 DiffSynth-Studio。
`2.2.3` 与上述 commit 在音频视频条件侧完全一致（全包仅 `pipelines/minimax_h3_image.py`
一个文件不同，预处理不涉及该文件）。上游代码不做任何修改；torchaudio 解码不可用的
环境由预处理入口在进程内回退到 PyAV（见「生成预计算缓存」）。

模型权重来自 [MiniMax/MiniMax-H3](https://modelscope.cn/models/MiniMax/MiniMax-H3)。

### 支持范围

当前实现使用 FSDPTraining 和 FSDPTurbo 进行 DiT 全参数微调，不包含 text encoder、
Video VAE 和 Audio VAE 的在线训练。训练数据需要先编码为 `.pth` 缓存，预处理入口已内置本仓
（见数据集准备及处理一节），无需单独安装 DiffSynth-Studio。当前提供 FL2VA 训练入口；
T2VA 和 Ref2VA 的训练入口未纳入本示例，但三种任务的预计算缓存均可在仓内生成。

| 任务 | 条件输入 | Transformer | 配置文件 | 启动脚本 | 预处理脚本 |
| --- | --- | --- | --- | --- | --- |
| FL2VA | prompt、首帧、尾帧 | `FL2VA/transformer` | `minimax_h3_fl2va.yaml` | `finetune_minimax_h3_fl2va.sh` | `preprocess_minimax_h3_fl2va.sh` |
| Ref2VA | prompt、参考图 | — | — | — | `preprocess_minimax_h3_ref2va.sh` |
| T2VA | prompt | — | — | — | `preprocess_minimax_h3_t2va.sh` |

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

生成 MiniMax-H3 预计算缓存不需要单独克隆 DiffSynth-Studio，但需要安装预处理专用
的上游 `diffsynth` 包（text encoder、Video VAE、Audio VAE 与数据加载；训练等任务
不需要该包，故未列入仓库统一依赖）：

```bash
python -m pip install diffsynth==2.2.3
```

版本对应关系与本地适配见版本说明一节。

## 权重下载

T2VA 和 FL2VA 共用 FL2VA 权重，Ref2VA 使用 Ref2VA 权重。在 FSDPTraining 根目录下载所需任务的权重：

```bash
python -m pip install modelscope
modelscope download \
  --model MiniMax/MiniMax-H3 \
  --local_dir ./checkpoints/MiniMax-H3 \
  --include 'FL2VA/**' 'Ref2VA/**' LICENSE README.md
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

FSDPTraining 训练阶段只读取 `transformer` 目录；其他组件由仓内预处理脚本
在数据预处理阶段使用。已有权重时可建立目录软链接，或修改 YAML 中对应路径。

## 数据集准备及处理

### 任务与缓存格式

三种任务的监督目标都是目标视频及其同步音频。T2VA 和 FL2VA 的 CSV 至少需要以下字段：

```csv
video,prompt,input_audio
videos/example.mp4,"A person is speaking.",videos/example.mp4
```

预计算缓存需包含首尾帧条件 `keyframe_cond_anchor`。
MiniMax-H3 使用 24 FPS；视频高度和宽度需要是 32 的倍数，帧数需要满足 `17n+5`。
修改任务、分辨率或帧数后必须重新生成缓存。

### 生成预计算缓存

本仓内置预处理入口 `fsdp_training/models/minimax_h3/data_process.py`，等价于 DiffSynth-Studio
的 `sft:data_process` 任务，条件侧组件直接来自单独安装的 `diffsynth==2.2.3`
（安装方法见环境安装一节；版本对应关系见版本说明一节）。torchaudio 解码不可用的环境（如部分 NPU 容器），
入口会在进程内自动回退到 PyAV 解码音频，不修改上游代码。
三种任务各提供一个启动脚本，从仓库根目录运行：

```bash
# FL2VA：条件 = prompt + 首尾帧 + 音视频
bash examples/minimax_h3/preprocess_minimax_h3_fl2va.sh
# Ref2VA：条件 = prompt + 参考图 + 音视频（metadata 为 metadata.json，参考图经 references 字段指定）
bash examples/minimax_h3/preprocess_minimax_h3_ref2va.sh
# T2VA：条件 = prompt + 音视频
bash examples/minimax_h3/preprocess_minimax_h3_t2va.sh
```

脚本通过 torchrun 拉起全部进程，按 rank 对数据集做 stride 分片，每个进程将样本缓存写入
`<OUTPUT_PATH>/<rank>/<i>.pth`。权重与数据的默认路径如下，均可通过环境变量覆盖：

| 环境变量 | 说明 | 默认值 |
| --- | --- | --- |
| `MODEL_ROOT` | 权重根目录 | `./checkpoints/MiniMax-H3/<TASK>` |
| `MODEL_PATHS` | 条件侧模型列表（JSON 数组） | `<MODEL_ROOT>/text_encoder`、`<MODEL_ROOT>/video_vae/source`、`<MODEL_ROOT>/audio_vae` |
| `PROCESSOR_PATH` | Qwen3-VL processor 路径 | `<MODEL_ROOT>/processor` |
| `DATASET_BASE_PATH` | 数据集根目录 | `data/diffsynth_example_dataset/minimax_h3/<TASK>` |
| `DATASET_METADATA_PATH` | metadata 文件路径 | `<DATASET_BASE_PATH>/metadata.csv`（Ref2VA 为 `metadata.json`） |
| `DATASET_NUM_WORKERS` | DataLoader 工作进程数 | `8` |
| `HEIGHT` / `WIDTH` | 目标分辨率（须为 32 的倍数） | `480` / `832` |
| `NUM_FRAMES` | 采样帧数（须满足 17n+5，如 39、56、124） | `124` |
| `OUTPUT_PATH` | 缓存输出目录 | `./data/minimax_h3/<task>_cache` |
| `LOG_DIR` | 预处理日志目录 | `logs` |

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

示例默认单机 8 卡、完整 50 层，使用 BF16 前向、FP32 梯度归约和 AdamW。
默认训练 1000 步、关闭确定性与 profiler。任务所需数据和权重由各自 YAML 指定。

运行前确认 YAML 中的以下路径与本地资产一致：

| 配置项 | 说明 |
| --- | --- |
| `data.dataset_param.basic_parameters.dataset_dir` | 仓内预处理脚本生成的 `.pth` 缓存目录 |
| `model.model_name_or_path` | 包含 `config.json` 的 transformer 目录 |
| `training.load` | 初始 HF transformer 权重目录，应与 `model_name_or_path` 一致 |

### 启动训练

激活训练环境后，从 FSDPTraining 仓库根目录运行：

```bash
# 选择对应的训练脚本
bash examples/minimax_h3/finetune_minimax_h3_fl2va.sh
# bash examples/minimax_h3/finetune_minimax_h3_t2va.sh
# bash examples/minimax_h3/finetune_minimax_h3_ref2va.sh
```

多机训练可设置 `NNODES`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。并行配置变化后，
需要重新计算 data parallel size 和梯度累积步数，以保持预期 global batch。
例如单机8卡改为 `ulysses_parallel_size=2` 时，设 `gradient_accumulation_steps=2` 可保持 global batch 为8。

### FL2VA 性能配置

从相同的 HF 权重、缓存、随机种子和并行配置开始，每次改变一个配置项。可先用
`parallel.ulysses_parallel_size: 8` 建立 CP8 基线，再启用下列模型选项：

| 选项 | 默认值 | 作用 |
| --- | --- | --- |
| `model.ulysses_use_host_seq_len` | `false` | 在单有效段 CP 路径用已有的有效长度裁剪 FA 输入，并补零后交换输出。 |
| `model.adaln_cast_before_modulation` | `false` | FP32 索引后立即回转输入 dtype，减少 FP32 调制中间张量。回转位置会改变低精度舍入，需要单独核对训练精度。 |
| `model.enable_fused_swiglu` | `true` | NPU 上融合 DiT 主干和文本 refiner 的 SwiGLU。设为 `false` 可使用 SiLU 和逐元素乘法进行对照。 |
| `model.ulysses_async_qkv` | `false` | 分路投影 Q/K/V 并与输入 All-to-All 重叠。 |
| `model.ulysses_mc2` | `false` | 将输出 All-to-All 与线性投影融合。 |
| `model.ulysses_mc2_comm_mode` | `null` | 使用 CANN 的默认通信模式，也可按部署环境指定 `ai_cpu` 或 `ccu`。 |

通算重叠用于 NPU 上的单有效段、等长分片全参训练。输出融合要求 CP 组大小为
2、4、8 或 16、BF16/FP16 和配套 CANN 算子。LoRA 须关闭 Async QKV 和 MC²。

### FA 算子重放

FL2VA 示例以 `features.recompute_plan.op_replay_scopes` 在 DiT block 的 `attn`
中缓存 `npu.npu_fusion_attention.default` 的前向结果。用 `features.swap_plan.enable_prefetch`
对照预取。需要验证 MindSpeed-MM 的 swap 容量时，再将 `features.swap_plan.capacity_mb`
从 1024 调到 4096，分别记录两项配置对步时和内存的影响。
反向的激活重计算命中缓存时跳过 FA 前向重算，FA 的梯度计算照常执行。
该功能要求开启 non-reentrant 重计算，并使用 `flash_attention_2`。

### 正式训练配置

正式训练时复制对应任务的 YAML，按数据规模调整训练步数，并配置检查点保存路径：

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

- 训练权重及预计算缓存需要和任务对应，T2VA 与 FL2VA 使用不同的缓存；
- `model.model_name_or_path` 与 `training.load` 应指向同一份初始 transformer 权重；
- `ulysses_parallel_size > 1` 时需要使用 `flash_attention_2`，Attention head数须能被并行度整除；
- 当前只支持 Ulysses CP，`ring_attention_size` 保持为1，`micro_batch_size` 保持为1；
- 不要移除或将 AdaLN 调制函数中的 `.float()` 移到 `index_select` 之后；这会改变 BF16
  反向重复索引的累加精度，导致训练轨迹分叉；
- 精度对照时可在 `model` 中设置 `loss_replay_seed` 固定噪声和 timestep，并固定数据顺序、层数及其他训练设置。

### GPU\NPU BF16 反向精度注意事项

MiniMax-H3 的 AdaLN 调制会使用 `index_select` 从 `shift`、`scale` 和 `gate` 中选择
token 对应的参数行。前向阶段是 gather；反向阶段则需要将重复索引对应的梯度执行
index-add 归约。对 BF16 输入，NPU 的 `index_select` 反向会在归约过程中升精度到
FP32，而 GPU 通常按 BF16 累加，因此会出现以下差异：

- `NPU BF16` 的反向结果接近 `NPU FP32` 和 `GPU FP32`；
- `GPU BF16` 的反向结果可能不同；
- 差异主要出现在训练反向和 optimizer 更新，前向推理不受该反向归约差异影响。

为保持 GPU/NPU 训练精度对齐，AdaLN 调制路径需要在 `index_select` **之前**将参数转为
FP32。示例默认在输出端恢复输入 dtype。开启 `model.adaln_cast_before_modulation` 后，回转移动到索引之后、逐元素计算之前。
默认路径的计算形式如下：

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
