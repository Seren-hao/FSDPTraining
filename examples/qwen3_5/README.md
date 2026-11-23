# Qwen3_5 使用指南

## 目录

- [环境安装](#环境安装)
  - [安装CANN](#1-安装cann)
  - [环境搭建](#2-环境搭建)
  - [安装配套版本的TriTon-Ascend](#3-安装配套版本的triton-ascend)
  - [安装fla-npu以适配AscendC](#4-安装fla-npu以适配ascendc)
  - [安装FSDPTurbo](#5-安装fsdpturbo)
  - [安装MindSpeed-Ops](#6-安装mindspeed-ops以支持gdn)
- [微调](#微调)
  - [准备工作](#1-准备工作)
  - [配置参数](#2-配置参数)
  - [启动微调](#3-启动微调)
  - [LoRA 微调](#4-lora-微调)
- [推理](#推理)
- [评测](#评测)

## 环境安装

### 1. 安装CANN

安装配套版本的NPU驱动固件、CANN软件（Toolkit、ops和NNAL）并配置CANN环境变量，具体请参考《[CANN 软件安装](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/softwareinst/instg/instg_0000.html)》。

CANN软件提供进程级环境变量设置脚本，训练或推理场景下使用NPU执行业务代码前需要调用该脚本，否则业务代码将无法执行。

```shell
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

以上命令以root用户安装后的默认路径为例，请用户根据set_env.sh的实际路径进行替换。

### 2. 环境搭建

拉取FSDPTraining代码仓：

```bash
git clone https://gitcode.com/Ascend/FSDPTraining.git
cd FSDPTraining
# 安装并激活conda环境
conda create -n qwen3_5 python=3.12
conda activate qwen3_5
pip install -e .
pip install --upgrade --no-deps torch-npu==2.10.0.post7 torchvision==0.25.0
pip install ninja
```

### 3. 安装配套版本的Triton-Ascend

Triton-Ascend 以预编译 wheel 形式发布，直接从社区 wheel 源安装即可，不需要源码编译。这里不指定版本，由 pip 解析到该 wheel 源的最新版本：

```shell
# 若 pip 解析到 3.2.0 及以下版本，需要先卸载社区 Triton，再安装 Triton-Ascend。
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

pip 选中的版本仍需要与 PyTorch、TorchNPU 配套，配套关系以《Triton-Ascend》[安装指南](https://triton-ascend.readthedocs.io/zh-cn/latest/installation_guide.html) 的“快速安装”章节为准；装完可以执行下面的命令确认实际安装的版本：

```shell
python -c "from importlib.metadata import version; print('Triton-Ascend:', version('triton-ascend'))"
```

### 4. 安装fla-npu以适配AscendC

fla-npu 提供预编译 wheel，wheel 内置 OPP 和 op_api，装好即可使用，不需要编译，也不需要 `gawk`、`cmake` 等构建工具。按训练设备选择对应的包：

| 训练设备 | 包名 |
| --- | --- |
| Ascend 950PR&950DT系列产品 | flash-linear-attention-npu-a5 |
| Atlas A3训练系列产品 | flash-linear-attention-npu-a3 |
| Atlas A2训练系列产品 | flash-linear-attention-npu-a2 |

安装命令如下，以 Ascend 950PR&950DT系列产品为例：

```shell
# Atlas A3训练系列产品换成 flash-linear-attention-npu-a3
# Atlas A2训练系列产品换成 flash-linear-attention-npu-a2
pip install flash-linear-attention-npu-a5==26.10.0 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi/
```

也可以从 [fla-npu 26.10.0 Release](https://github.com/flashserve/flash-linear-attention-npu/releases/tag/v26.10.0-release) 页面下载与芯片、架构对应的 wheel，再执行 `pip install <下载的wheel文件>`。

> **说明：** wheel 元数据要求 `torch`、`torch_npu` 不低于 2.7.1；如果前面的步骤已经装好这些依赖，可以加 `--no-deps` 跳过依赖解析。wheel 的标签是 manylinux_2_34，要求 glibc 2.34 及以上。CANN 版本按目标芯片准备，Atlas A2训练系列产品、Atlas A3训练系列产品不低于 8.5.2，Ascend 950PR&950DT系列产品不低于 9.0.0。

检验fla_npu是否安装成功

```bash
# 显示实际装进环境的版本号，其他产品换成对应的包名。
python -c "from importlib.metadata import version; print('fla-npu:', version('flash-linear-attention-npu-a5'))"

# import fla_npu 成功表示 wheel 内嵌 OPP 和 op_api 可正常加载；显示 Kimi-K3 AscendC API check passed. 表示 Kimi-K3 所需接口齐全。
python -c "import fla_npu; from fla_npu.ops import ascendc; names = ('chunk_fwd_o', 'chunk_kda_fwd', 'chunk_kda_bwd'); missing = [name for name in names if not hasattr(ascendc, name)]; assert not missing, f'missing fla-npu Kimi-K3 AscendC APIs: {missing}'; print('Kimi-K3 AscendC API check passed.')"
```

安装与版本说明见 fla-npu 仓 README：[flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu/blob/v26.10.0-release/README.md)。

### 5. 安装FSDPTurbo

拉取并安装Ascend的FSDPTurbo：

```shell
cd ..
git clone https://gitcode.com/Ascend/FSDPTurbo.git
pip install -e ./FSDPTurbo
```

### 6. 安装MindSpeed-Ops以支持GDN

Qwen3.5 使用 FSDPTurbo 的 Gated Delta Net（GDN）实现。当模型配置 `gdn_implementation: ascendc` 时，GDN 需要同时安装 fla-npu 和 MindSpeed-Ops；其中 MindSpeed-Ops 提供 GDN 使用的 Triton 算子。请先完成上述 Triton-Ascend 和 fla-npu 安装，再执行：

```shell
git clone https://gitcode.com/Ascend/MindSpeed-Ops.git
cd MindSpeed-Ops
pip install -e . --no-build-isolation --no-deps
cd ..
```

---

## 微调

### 1. 准备工作

配置脚本前需要完成前置准备工作，包括：**环境安装**、**权重下载及转换**、**数据集准备及处理**。

### 2. 配置参数

【数据目录配置】

根据实际情况修改`xxx_config.yaml`中的数据集路径，包括`model_name_or_path`、`dataset_dir`、`dataset`等字段。

示例：如果数据及其对应的json都在`/home/user/data/`目录下，其中json目录为`/home/user/data/video_data_path.json`，此时配置如下：`dataset_dir`配置为`/home/user/data/`、`dataset`配置为`/home/user/data/video_data_path.json`。

【计算实现配置】

建议沿用[示例配置](qwen3_5_35B_config.yaml)，将`model.gdn_implementation`和`model.causal_conv1d_implementation`都设为`ascendc`。这样可以固定使用AscendC融合算子，缺少所需依赖时会报错。依赖齐全时，两项都设为`auto`也会调用相同的算子。

`auto`根据输入张量所在设备和可用依赖，按预设顺序选择实现。在本示例的NPU微调中，两个算子分别按下表选择。

| 配置项 | `auto`在NPU上的选择顺序 |
| --- | --- |
| `gdn_implementation` | fla-npu和MindSpeed-Ops均可用时使用AscendC。缺少任一依赖时尝试调用Flash Linear Attention（`fla`）的分块GDN实现，此时需能导入`fla.ops.gated_delta_rule`。 |
| `causal_conv1d_implementation` | 优先使用fla-npu的AscendC实现。fla-npu不可用而Triton可用时，优先使用MindSpeed-Ops的Triton卷积，无法导入该卷积时使用FSDPTurbo自带的Triton实现。fla-npu和Triton均不可用时使用PyTorch实现。 |

需要用PyTorch实现做数值对照时，可将对应项设为`eager`。比较不同实现的训练性能时，建议固定设备、序列长度和批大小，比较预热后的每步耗时。

【单机运行配置】
以qwen3_5模型为例：
配置`examples/qwen3_5/finetune_qwen3_5.sh`参数如下

```shell
# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/ascend-toolkit/set_env.sh
NPUS_PER_NODE=16 # Atlas A3训练系列产品设置为16，Ascend 950PR&950DT系列产品设置为8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
```

### 3. 启动微调

启动脚本如下：

```shell
bash examples/qwen3_5/finetune_qwen3_5_xxB.sh
```

### 4. LoRA 微调

在 [qwen3_5_35B_config.yaml](qwen3_5_35B_config.yaml) 的 `training` 下增加 `lora` 配置，并将 `training.lora.enable` 设为 `true`，即可进行 LoRA 微调。

LoRA 的参数说明、权重保存方式、启动命令、加载预训练 LoRA 权重以及合并到 HF 权重的方法，见 [LoRA 微调文档](../../docs/zh/tasks/lora_finetune.md)。

## 推理

推理统一使用 FSDPTraining 原生入口，不在模型目录中维护单独的推理 YAML、启动脚本或输入数据。

配置参数、Qwen3.5 最小配置、启动命令和输入输出格式示例，见 [原生推理文档](../../docs/zh/tasks/inference.md)。

分布式推理时，视觉塔必须保持复制，不要将 `model.visual` 或
`model.visual.blocks.{*}` 加入 `parallel.fsdp_plan.apply_modules`。各 rank
会处理不同样本；如果文本 rank 跳过视觉塔，而图片/视频 rank 进入被 FSDP
分片的视觉塔，HCCL collective 的顺序和参数尺寸会不一致。当前入口在检测到
“文本与图片/视频混合输入 + 视觉塔分片”时会直接给出配置错误。

## 评测

评测复用原生推理入口完成逐条生成，再按任务注册的评测器打分。Qwen3.5 已支持
VQA v2.0 验证集评测，数据集准备、评测配置、启动命令和计分规则见
[评测框架文档](../../docs/zh/tasks/evaluation.md)。
