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
| Triton-Ascend | 按需安装，预编译 wheel，版本需与 PyTorch、TorchNPU 配套 |
| Transformers | 5.21.0 |
| FSDPTurbo | main分支 |
| fla-npu | 26.10.0，按需安装，预编译 wheel |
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

安装过程还需要 Git、Conda 和 pip。如果后续要编译扩展，还要准备与目标 CANN 匹配的编译工具链，以及 `gawk` 和 `cmake>=3.16`，具体要求以对应组件的安装说明为准。Triton-Ascend 和 fla-npu 都通过预编译 wheel 安装，不需要准备编译工具链。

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

Triton-Ascend 以预编译 wheel 形式发布，直接从社区 wheel 源安装即可，不需要源码编译。这里不指定版本，由 pip 从该 wheel 源解析到最新版本：

```bash
python -m pip install triton-ascend \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
```

pip 选中的版本仍要与 PyTorch、TorchNPU 和 CANN 配套，配套关系见 [Triton-Ascend 安装指南](https://triton-ascend.readthedocs.io/zh-cn/latest/installation_guide.html) 和社区仓库 [triton-lang/triton-ascend](https://github.com/triton-lang/triton-ascend)，装完用下面的[检查依赖和导入](#检查依赖和导入)命令确认实际版本。如果需要复现某一套组合，把版本固定成 `triton-ascend==<版本>` 再安装即可。较老的 Triton-Ascend（3.2.0 及以下）不能和社区 Triton 共存，如果解析到这类版本，需要先卸载社区 Triton 再安装。另外，后续安装其他依赖时可能会覆盖 Triton 的相关文件，一旦发生这种情况，要按社区说明重新安装 wheel 并再执行一次导入检查——`pip list` 里显示的版本号正确，并不代表后端能正常工作。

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

不同模型对算子库的要求不一样。Toy 示例不走 Qwen3.5 的 GDN AscendC 路径，所以不需要安装 fla-npu，也不需要安装 MindSpeed-Ops。其他模型按各自配置选择：

| 场景 | 额外准备 |
| --- | --- |
| Qwen3.5，`gdn_implementation: ascendc` | 安装 fla-npu 和 MindSpeed-Ops，并完成 Triton-Ascend 安装 |
| Qwen3.5，其他 GDN/卷积实现 | 按模型指南检查 `eager`、`auto` 或 `ascendc` 对设备和依赖的要求 |
| DeepSeek | 使用对应的 FSDPTurbo 模型适配，按模型指南准备配置、权重和数据 |
| TensorBoard 观测 | 额外执行 `python -m pip install tensorboard` |

下面以 Qwen3.5 使用的 fla-npu 为例。fla-npu 提供预编译 wheel，wheel 内置 OPP 和 op_api，装好即可使用，不需要编译，也不需要 `gawk`、`cmake` 之类的构建工具。按训练设备选择对应的包：

| 训练设备 | 包名 |
| --- | --- |
| Ascend 950PR&950DT系列产品 | flash-linear-attention-npu-a5 |
| Atlas A3训练系列产品 | flash-linear-attention-npu-a3 |
| Atlas A2训练系列产品 | flash-linear-attention-npu-a2 |

下面的命令在 FSDPTraining 根目录执行：

```bash
# 以 Ascend 950PR&950DT系列产品为例
# Atlas A3训练系列产品换成 flash-linear-attention-npu-a3
# Atlas A2训练系列产品换成 flash-linear-attention-npu-a2
python -m pip install flash-linear-attention-npu-a5==26.10.0 \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/
cd ..
git clone https://gitcode.com/Ascend/MindSpeed-Ops.git
python -m pip install -e ./MindSpeed-Ops --no-build-isolation --no-deps
cd FSDPTraining
```

wheel 也可以从 [fla-npu 26.10.0 Release](https://github.com/flashserve/flash-linear-attention-npu/releases/tag/v26.10.0-release) 页面下载对应芯片和架构的文件，再执行 `python -m pip install <下载的wheel文件>`。wheel 的元数据要求 `torch`、`torch_npu` 不低于 2.7.1，pip 会据此解析依赖；如果前面的步骤已经把这些依赖装好，可以加 `--no-deps` 跳过依赖解析，但跳过解析并不代表依赖问题可以被忽略。wheel 的标签是 manylinux_2_34，要求 glibc 2.34 及以上；CANN 版本按目标芯片准备，Atlas A2训练系列产品、Atlas A3训练系列产品不低于 8.5.2，Ascend 950PR&950DT系列产品不低于 9.0.0。

安装完成后，确认装进环境的是目标版本，并且 AscendC 接口齐全：

```bash
python -c "from importlib.metadata import version; print('fla-npu:', version('flash-linear-attention-npu-a5'))"
python -c "import fla_npu; from fla_npu.ops import ascendc; names = ('chunk_fwd_o', 'chunk_kda_fwd', 'chunk_kda_bwd'); missing = [name for name in names if not hasattr(ascendc, name)]; assert not missing, f'missing fla-npu AscendC APIs: {missing}'; print('AscendC API check passed.')"
```

第一条命令用的是包名，换成 Atlas A2训练系列产品或 Atlas A3训练系列产品时要同步替换。如果当前目录下有 fla-npu 的源码，建议先切到其他目录再执行检查，这样才能确认用的是 wheel 装进环境的产物，而不是源码目录里的模块。wheel 的版本说明参见 [fla-npu 26.10.0](https://github.com/flashserve/flash-linear-attention-npu/blob/v26.10.0-release/README.md) 。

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
- 各用例的硬件规模、模型和数据准备方式，参考对应 readme，例如 [Qwen3.5 多模态模型](../../../examples/qwen3_5/README.md) 和 [DeepSeek-V4.1-Flash 训练指南](../../../examples/deepseek_v41/README.md)。
