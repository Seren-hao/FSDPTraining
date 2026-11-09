# Qwen3_5 使用指南

<p align="left">
</p>

## 目录

- [环境安装](#环境安装)
  - [安装CANN](#1-安装CANN)
  - [环境搭建](#2-环境搭建)
  - [安装配套版本的TriTon-Ascend](#3-安装配套版本的triton-ascend)
  - [安装fla-npu以适配AscendC](#4-安装fla-npu以适配ascendc)
  - [安装FSDPTurbo](#5-安装fsdpturbo)
  - [安装MindSpeed-Ops](#6-安装mindspeed-ops)
- [微调](#微调)
  - [准备工作](#1-准备工作)
  - [配置参数](#2-配置参数)
  - [启动微调](#3-启动微调)
  - [LoRA 微调](#4-lora-微调)
- [推理](#推理)
- [评测](#评测)

## 环境安装

<a id="jump1.1"></a>

### 1. 安装CANN
安装配套版本的NPU驱动固件、CANN软件（Toolkit、ops和NNAL）并配置CANN环境变量，具体请参考《[CANN 软件安装](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/softwareinst/instg/instg_0000.html)》。

CANN软件提供进程级环境变量设置脚本，训练或推理场景下使用NPU执行业务代码前需要调用该脚本，否则业务代码将无法执行。

```shell
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

以上命令以root用户安装后的默认路径为例，请用户根据set_env.sh的实际路径进行替换。

<a id="jump1.2"></a>
### 2. 环境搭建
拉取FSDPTraining代码仓：

```
git clone https://gitcode.com/Ascend/FSDPTraining.git
cd FSDPTraining
# 安装并激活conda环境
conda create -n qwen3_5 python=3.12
conda activate qwen3_5
pip install -e .
pip install --upgrade --no-deps torch-npu==2.10.0.post7 torchvision==0.25.0
pip install ninja
```

<a id="jump1.3"></a>
### 3. 安装配套版本的Triton-Ascend

安装配套版本的Triton-Ascend，请参考《Triton-Ascend》中的"[通过pip安装Triton-Ascend](https://triton-ascend.readthedocs.io/zh-cn/latest/installation_guide.html#piptriton-ascend)"章节，获取配套版本的Triton-Ascend安装指令。

可参考如下安装命令：

```shell
# 注意：triton-ascend 3.2.0 及以下 Triton-Ascend 和 Triton 不能同时存在。需要先卸载社区 Triton，再安装 Triton-Ascend。
pip install triton-ascend==3.2.2 --extra-index-url=https://triton-ascend.osinfra.cn/pypi/simple
```
<a id="jump1.4"></a>
### 4. 安装fla-npu以适配AscendC

拉取flash-linear-attention-npu代码仓，并进入代码仓根目录

```bash
git clone https://github.com/flashserve/flash-linear-attention-npu -b v26.9.1
cd flash-linear-attention-npu
```

安装步骤：可参考fla-npu仓README：[flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu/blob/v26.9.1/README.md)

> **说明：** 请确保构建环境已安装 `gawk` 和 `cmake>=3.16`，否则后续环境检查或编译会失败。可参考以下命令安装：

```shell
# Ubuntu / Debian
apt-get update
apt-get install -y gawk
# openEuler / CentOS / RHEL
yum install -y gawk

# 避免旧版系统软件源安装到低于 3.16 的 cmake
python -m pip install "cmake>=3.16"
cmake --version
```

推荐使用以下安装命令

```shell
# source 实际的cann路径
source /usr/local/Ascend/cann/set_env.sh

python -m pip install -r requirements.txt
python scripts/check_npu_env.py

# 按训练设备选择目标 SoC：A2=ascend910b，A3=ascend910_93，950=ascend950。
# 以下命令以 A3 为例；A2/950 请分别替换为 ascend910b/ascend950。
FLA_NPU_SOC=ascend910_93 python scripts/build_wheel.py

# 输入以下命令后，按 Tab 键补全 wheel 文件名，再按 Enter 执行。
# 请确认补全的 .whl 文件名与 build_wheel.py 本次构建输出一致。
python -m pip install --force-reinstall --no-deps dist/flash_linear_attention_npu
```

检验fla_npu是否安装成功

```bash
# import fla_npu 成功表示 wheel 内嵌 OPP 和 op_api 可正常加载；显示 True 表示 Kimi-K3 所需接口齐全。
python -c "import fla_npu; from fla_npu.ops import ascendc; names = ('chunk_fwd_o', 'chunk_kda_fwd', 'chunk_kda_bwd'); missing = [name for name in names if not hasattr(ascendc, name)]; assert not missing, f'missing fla-npu Kimi-K3 AscendC APIs: {missing}'; print('Kimi-K3 AscendC API check passed.')"

# 显示Packaged wheel API check passed.
python scripts/check_packaged_wheel_api.py
```

<a id="jump1.5"></a>
### 5. 安装FSDPTurbo

拉取并安装Ascend的FSDPTurbo：

```shell
cd ..
git clone https://gitcode.com/Ascend/FSDPTurbo.git
cd FSDPTurbo
pip install -e .
cd ..
```

<a id="jump1.6"></a>
### 6. 安装MindSpeed-Ops以支持GDN

Qwen3.5 使用 FSDPTurbo 的 Gated Delta Net（GDN）实现。当模型配置 `gdn_implementation: ascendc` 时，GDN 需要同时安装 fla-npu 和 MindSpeed-Ops；其中 MindSpeed-Ops 提供 GDN 使用的 Triton 算子。请先完成上述 Triton-Ascend 和 fla-npu 安装，再执行：

```shell
git clone https://gitcode.com/Ascend/MindSpeed-Ops.git
cd MindSpeed-Ops
pip install -e . --no-build-isolation --no-deps
cd ..
```

---

<a id="jump2"></a>

## 微调

<a id="jump2.1"></a>
### 1. 准备工作

配置脚本前需要完成前置准备工作，包括：**环境安装**、**权重下载及转换**、**数据集准备及处理**。

<a id="jump2.2"></a>
### 2. 配置参数

【数据目录配置】

根据实际情况修改`xxx_config.yaml`中的数据集路径，包括`model_name_or_path`、`dataset_dir`、`dataset`等字段。

示例：如果数据及其对应的json都在`/home/user/data/`目录下，其中json目录为`/home/user/data/video_data_path.json`，此时配置如下：`dataset_dir`配置为`/home/user/data/`、`dataset`配置为`/home/user/data/video_data_path.json`。

【计算实现配置】

`gdn_implementation` 和 `causal_conv1d_implementation` 均支持 `eager`、`auto` 和 `ascendc`，并非只支持 AscendC。`eager` 使用 PyTorch 实现；`auto` 根据设备和可用依赖选择实现；`ascendc` 要求 NPU，且不会在 AscendC 不可用时静默回退。示例配置使用 `ascendc`，GDN 依赖见上面的 MindSpeed-Ops 安装说明。其他配置的性能和设备支持情况需按实际环境验证。

【单机运行配置】
以qwen3_5模型为例：
配置`examples/qwen3_5/finetune_qwen3_5.sh`参数如下

```shell
# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/ascend-toolkit/set_env.sh
NPUS_PER_NODE=16 # A3 系列设置为16，950 系列设置为8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
```

<a id="jump2.3"></a>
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
