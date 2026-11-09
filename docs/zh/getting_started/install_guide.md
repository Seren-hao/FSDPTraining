# FSDPTraining 源码安装指南

这篇文档说明如何在 Linux 昇腾 NPU 服务器上从源码安装 FSDPTraining。整套流程可以分成三段：先准备 CANN 和基础软件，再安装仓库本身及其依赖，最后做一次导入和算子检查。装完之后，建议按 [最小训练示例](quick_start.md) 再跑一遍双卡训练，确认训练链路是通的。

## 环境要求

### 硬件与操作系统

- 需要一台已经装好配套驱动和固件的昇腾 NPU 服务器。所有安装和训练命令都在 Linux Bash 中执行，命令里的路径按实际环境替换。
- 执行安装的用户需要能访问训练设备，同时 Host 内存、设备显存和磁盘空间要满足目标模型的要求。真实模型的资源需求见各模型对应的readme文档。

### 软件版本

当前核心依赖版本推荐如下，标注“按需安装”的组件只在对应模型场景下才需要安装：

| 组件 | 版本或要求 |
| --- | --- |
| Python | 3.12 |
| CANN | 9.2.0 |
| PyTorch | 2.10.0 |
| TorchNPU | 2.10.0.post7 |
| torchvision | 0.25.0 |
| Triton-Ascend | 按需安装，版本跟随 [社区推荐](https://github.com/triton-lang/triton-ascend) |
| Transformers | 5.21.0 |
| FSDPTurbo | main分支 |
| fla-npu | v26.9.1，按需安装 |
| MindSpeed-Ops | 源码安装，按需安装 |

## 安装前准备

### 检查设备、准备 CANN

先按设备型号和操作系统下载对应的驱动、固件，以及 CANN Toolkit、ops 等组件，下载入口见 [昇腾驱动与固件](https://www.hiascend.com/hardware/firmware-drivers) 和 [CANN 软件安装](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/softwareinst/instg/instg_0000.html)。如果目标模型依赖 NNAL/ATB，还需要把这两个组件一并装上。

```bash
npu-smi info
source /usr/local/Ascend/cann/set_env.sh
# 仅在已安装且模型依赖 NNAL/ATB 时执行。
# source /usr/local/Ascend/nnal/atb/set_env.sh
```

`set_env.sh` 的具体路径和安装方式有关。如果 CANN 装在 `ascend-toolkit` 之类的目录下，需要把路径换掉，同时同步修改模型启动脚本里的同一处路径。

### 准备基础工具

安装过程还需要 Git、Conda 和 pip。如果后续要编译扩展或者构建 fla-npu，还要准备与目标 CANN 匹配的编译工具链，以及 `gawk` 和 `cmake>=3.16`，具体要求以对应组件的安装说明为准。

```bash
git --version
conda --version
```

## 源码安装

整套流程按下面的顺序走：先建环境，再装 PyTorch 和 Triton 相关的依赖，最后取代码并安装仓库本体及可选组件。第 4 步会把 FSDPTraining、FSDPTurbo 和可选组件放在同一个父目录下；如果机器上已经有其中某个仓库的源码，直接进入现有目录继续操作即可，不用重复 clone。

### 1. 创建 Python 环境

先建环境，再装依赖。后面几步安装的 PyTorch、TorchNPU 以及仓库本体都装在这个环境里。

```bash
conda create -n fsdptrain python=3.12 -y
conda activate fsdptrain
python -m pip install --upgrade pip setuptools wheel
python --version
```

### 2. 安装 PyTorch 与 TorchNPU

按 [PyTorch 与 TorchNPU 安装指导](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download) 完成安装。这一步要特别注意版本配套：PyTorch、TorchNPU、CANN 和 Python 之间必须相互兼容，任何一项对不上，导入阶段就会直接报错，所以选包时以上表的版本和实际硬件为准。

### 3. 安装 Triton-Ascend（按需）

版本和安装方式以社区仓库 [triton-lang/triton-ascend](https://github.com/triton-lang/triton-ascend) 的说明为准，按社区推荐的配套版本安装。社区 README 给出的参考命令如下，其中的版本由 pip 解析到社区当前推荐版本：

```bash
python -m pip install triton-ascend \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
```

包和后端之间的配套关系，参见 [Triton-Ascend 安装指南](https://triton-ascend.readthedocs.io/zh-cn/latest/installation_guide.html)。需要提醒的是，后续安装其他依赖时可能会覆盖 Triton 的相关文件，一旦发生这种情况，要按社区说明重新修复并再执行一次导入检查——`pip list` 里显示的版本号正确，并不代表后端能正常工作。

### 4. 获取代码并安装 FSDPTraining 与 FSDPTurbo

在准备存放源码的父目录下执行：

```bash
git clone https://gitcode.com/Ascend/FSDPTraining.git
cd FSDPTraining
python -m pip install -e .
cd ..
git clone https://gitcode.com/Ascend/FSDPTurbo.git
python -m pip install -e ./FSDPTurbo
cd FSDPTraining
```

### 5. 按模型安装额外依赖

不同模型对算子库的要求不一样。Toy 示例不走 Qwen3.5 的 GDN AscendC 路径，所以不需要为它编译 fla-npu，也不需要安装 MindSpeed-Ops。其他模型按各自配置选择：

| 场景 | 额外准备 |
| --- | --- |
| Qwen3.5，`gdn_implementation: ascendc` | 安装 fla-npu 和 MindSpeed-Ops，并完成 Triton-Ascend 安装 |
| Qwen3.5，其他 GDN/卷积实现 | 按模型指南检查 `eager`、`auto` 或 `ascendc` 对设备和依赖的要求 |
| DeepSeek | 使用对应的 FSDPTurbo 模型适配，按模型指南准备配置、权重和数据 |
| TensorBoard 观测 | 额外执行 `python -m pip install tensorboard` |

下面以 Qwen3.5 使用的 fla-npu 为例，给出源码构建流程。这些命令在 FSDPTraining 根目录执行，开始之前先用系统包管理器装好 `gawk` 和所需的编译工具：

```bash
python -m pip install "cmake>=3.16"
cd ..
git clone --branch v26.9.1 https://github.com/flashserve/flash-linear-attention-npu.git
cd flash-linear-attention-npu
python -m pip install -r requirements.txt
python scripts/check_npu_env.py
# 以 A2 为例；A3 使用 ascend910_93，950 使用 ascend950。
FLA_NPU_SOC=ascend910b python scripts/build_wheel.py
# 选择本次构建、与目标芯片对应的唯一 wheel；不要混入历史构建产物。
python -m pip install --force-reinstall --no-deps dist/本次构建的wheel文件名.whl
cd ..
python flash-linear-attention-npu/scripts/check_packaged_wheel_api.py
git clone https://gitcode.com/Ascend/MindSpeed-Ops.git
python -m pip install -e ./MindSpeed-Ops --no-build-isolation --no-deps
cd FSDPTraining
```

上面命令里的 wheel 路径用的是占位符，执行前要替换成本次构建实际生成的文件名。安装完成后建议先离开 fla-npu 的源码目录，再执行包接口检查，这样才能确认用的是装进环境里的产物，而不是源码目录里的模块。`--no-deps` 只适用于前面已经把依赖都装好的场景，它跳过的是依赖解析，并不代表依赖错误可以被忽略。构建要求和模型专用检查分别参见 [fla-npu v26.9.1](https://github.com/flashserve/flash-linear-attention-npu/blob/v26.9.1/README.md) 和 [Qwen3.5 使用指南](../../../examples/qwen3_5/README.md)。

## 安装验证

### 检查依赖和导入

在已激活的环境和 FSDPTraining 根目录下执行以下命令：

```bash
python -m pip check
python -m pip show fsdp-training fsdp-turbo torch torch-npu torchvision transformers triton-ascend
python -c "import fsdp_training, fsdp_turbo, torch, torch_npu; print('基础模块导入成功')"
python -c "import triton.backends.ascend as ascend; from importlib.metadata import version; print('Triton-Ascend:', version('triton-ascend')); print('Backend:', ascend.__file__)"
```

如果出现依赖冲突，需要对照两个仓库的依赖声明和软件版本的配套关系逐项排查。

导入检查只验证 Python 包和动态库能否正常加载，并不代表目标模型的训练已经验证通过。

加载 CANN 环境之后，`pip check` 有时会报出一些缺依赖。如果这些依赖只涉及 CANN 自带的工具，可以临时排除 `PYTHONPATH` 的影响，再检查一次当前 Python 环境：

```bash
env -u PYTHONPATH python -m pip check
```

### 检查 NPU 基础运算

```bash
python - <<'PY'
import torch
import torch_npu

assert torch.npu.is_available(), "未检测到可用 NPU"
print("可见 NPU 数量:", torch.npu.device_count())
x = torch.ones((2, 2), device="npu:0")
y = x @ x
torch.npu.synchronize()
assert torch.equal(y.cpu(), torch.full((2, 2), 2.0))
print("NPU 矩阵乘检查通过")
PY
```

这一步能够通过，说明 NPU 可见、基础算子可用。但双卡通信和训练初始化还没有被覆盖，这部分要靠 [最小训练示例](quick_start.md) 来验证。

## 注意事项

- 所有 `python`、`pip` 和 `torchrun` 应该来自同一个环境。混用不同环境很容易出现包装到了 A 环境、命令却跑在 B 环境的情况，可以用 `command -v python pip torchrun` 确认三者的路径。
- 新建环境时优先使用当前源码声明的版本。
- 真实模型的硬件规模、权重和数据准备方式，参考 `examples` 目录下具体模型的 readme，例如 [Qwen3.5 多模态模型](../../../examples/qwen3_5/README.md) 和 [DeepSeek 语言模型](../../../examples/deepseek_v41/README.md)。
