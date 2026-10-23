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
- [微调](#微调)
  - [准备工作](#1-准备工作)
  - [配置参数](#2-配置参数)
  - [启动微调](#3-启动微调)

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
python -m pip install -e .
python -m pip install --upgrade --no-deps torch-npu==2.10.0.post7 torchvision==0.25.0
python -m pip install ninja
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
git clone https://github.com/flashserve/flash-linear-attention-npu -b v26.6.0
cd flash-linear-attention-npu
```

安装步骤：可参考fla-npu仓README：[flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu/blob/v26.6.0/README.md)

> **说明：** 请确保操作系统已安装 `gawk`和`cmake`，否则后续安装会失败。可参考以下命令安装：

```shell
# Ubuntu / Debian
apt-get update
apt-get install gawk cmake
# openEuler / CentOS / RHEL
yum update
yum install gawk cmake
```

推荐使用以下安装命令

```shell
# source 实际的cann路径
source /usr/local/Ascend/cann/set_env.sh

python -m pip install -r requirements.txt
python scripts/check_npu_env.py --build-only

# --soc 需指定为当前机器芯片类型 {ascend910b/ascend910_93/ascend950}
FLA_NPU_SOC=ascend910_93 python -m pip wheel --no-build-isolation --no-deps . -w dist
python -m pip install --force-reinstall --no-deps dist/flash_linear_attention_npu-*.whl
```

检验fla_npu是否安装成功

```bash
# 显示True
python -c "import fla_npu; import torch; print(hasattr(torch.ops.npu, 'npu_chunk_fwd_o'))"

# 显示Packaged wheel API check passed.
python scripts/check_packaged_wheel_api.py

# 显示flash-linear-attention-npu 26.6.0
pip list | grep fla
```

<a id="jump1.5"></a>
### 5. 安装FSDPTurbo

拉取并安装Ascend的FSDPTurbo：

```shell
git clone https://gitcode.com/Ascend/FSDPTurbo.git
cd FSDPTurbo
python -m pip install -e .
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
