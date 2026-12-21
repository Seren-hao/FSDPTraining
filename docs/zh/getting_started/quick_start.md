# 快速入门：用 Toy 模型跑通训练

这篇文档面向第一次上手的用户：用 Toy 模型把整个训练流程跑通，依次是准备环境、启动训练、查看结果。示例默认跑在单机 2 张昇腾 NPU 上，训练 20 步。Toy 的权重随机初始化，数据由插件自动生成，既不用下载模型权重和数据集，也不用改 YAML。

## 环境准备

先按 [源码安装指南](install_guide.md) 装好基础环境和 FSDPTraining。Toy 走的是 PyTorch 原生 FSDP2，FSDPTurbo、fla-npu 和 MindSpeed-Ops 这三个都用不到，可以不装。

装好之后，在 Linux Bash 里激活 Python 环境并进入仓库根目录：

```bash
conda activate fsdptrain
cd /path/to/FSDPTraining
source /usr/local/Ascend/cann/set_env.sh
npu-smi info
```

环境名、仓库路径和 CANN 路径换成实际值。`npu-smi info` 用来确认设备状态，正常情况下能看到两张空闲的 NPU；如果卡上还有别的任务在跑，后面训练很可能因为显存不足或者通信失败退出。

## Toy 模型与数据

仓库里已有 [Toy 训练配置](../../../examples/toy/toy_config.yaml) 和 [启动脚本](../../../examples/toy/finetune_toy.sh)。权重随机初始化，数据由插件即时生成，**不需要下载权重或数据集，默认 YAML 也不用改**。

## 启动前检查

打开 `examples/toy/finetune_toy.sh`，确认三处设置：

- `source` 后面的 CANN 环境脚本路径和实际安装位置一致。CANN 装在 `ascend-toolkit` 等目录时，路径会不一样。
- `NPUS_PER_NODE=2`，表示单机双卡，和示例的假设一致。
- `MASTER_PORT=6000` 没有被其他进程占用。端口冲突是首次运行比较常见的失败原因，换个空闲端口即可。

其余配置保持默认。

## 启动训练

在仓库根目录执行：

```bash
bash -o pipefail examples/toy/finetune_toy.sh
```

脚本会加载运行环境并启动训练，日志默认写到 `logs/train_<日期>_<时间>.log`。加 `pipefail` 是为了在通过管道保存日志的同时，仍能把训练进程的失败状态正常返回，否则训练中途失败也可能显示成成功。

## 查看结果

训练正常退出后，看终端输出或日志，确认下面几点：

- `iteration` 跑到 `20/20`，中途没有报错退出。
- `loss` 和 `grad norm` 是有限值，没有 NaN 或 Inf。
- 默认配置下 `global batch size` 是 `8`，最后一步的 `consumed samples` 是 `160`。

这几条都对得上，第一次训练就算跑通了。Toy 用的是随机合成数据，loss 不保证逐步下降，曲线抖动属于正常现象。

如果训练没能启动，先看日志里的第一个错误，再分别核对 CANN 环境脚本的路径、设备是否被占用、`MASTER_PORT` 是否冲突，这三点覆盖了大部分初次运行的问题。

## 后续阅读

Toy 跑通之后就可以换成真实模型：

- [Qwen3.5 多模态模型](../../../examples/qwen3_5/README.md)：准备权重和图文/视频数据，用于微调或推理。
- [DeepSeek-V4.1-Flash 训练指南](../../../examples/deepseek_v41/README.md)：准备模型配置、tokenizer 和数据，开始训练。
