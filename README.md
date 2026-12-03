# FSDPTraining

FSDPTraining是面向昇腾平台的大模型端到端训练最佳实践项目，面向大语言、多模态理解、多模态生成和全模态模型等应用场景，以PyTorch FSDP2为分布式后端，提供全参数训练、LoRA微调、原生推理和评测入口。

框架通过统一YAML配置和插件机制组织模型、数据集、并行策略及训练特性，覆盖数据准备、训练编排、检查点管理、断点续训和权重转换等流程。数据侧提供数据集注册、预处理、序列打包、分布式采样和异步预取；检查点侧支持Hugging Face safetensors与DCP权重的双向转换，并通过DCP保存和恢复模型、优化器、随机数及数据加载状态。新增模型或数据集可通过插件注册和适配接口接入训练流程。

整体架构由昇腾基础软硬件、FSDP2分布式后端和FSDPTraining训练框架组成。底层依托昇腾AI处理器、CANN及PyTorch/TorchNPU；FSDP2负责模型参数、梯度和优化器状态的分片管理；FSDPTraining负责训练流程编排，并复用FSDPTurbo的模型实现、Ulysses上下文并行、专家并行及专家参数分片能力。

训练优化围绕数据准备、参数通信、计算与显存管理展开，可按模型结构和训练规模配置参数预取、专家负载均衡、通信计算重叠、激活重计算、异步激活卸载和分块计算等特性，在显存占用与训练吞吐之间进行权衡。总体架构如下图所示，详细设计与能力说明参见 [项目简介](docs/zh/introduction.md)。

![FSDPTraining总体架构](docs/zh/figures/introduction/architecture_fsdptraining.jpg)

## 最新消息

---

- [Dec. 3, 2026]: 🚀 [Kimi K3 / Kimi K3.1 Pro 模型支持] 【beta】
- [Nov. 9, 2026]: 🚀 [MiniMax-H3 模型支持] 【beta】
- [Oct. 30, 2026]: 🚀 Qwen3.5 模型支持 【beta】
- [Oct. 30, 2026]: 🚀 DeepSeek-V4.1 模型支持 【beta】

## 目录结构

---

FSDPTraining项目的主要目录如下。

```text
FSDPTraining/
 ├── .gitcode                  # PR模板与CI流水线
 ├── ci                        # CI环境构建与测试触发脚本
 ├── docker                    # Docker镜像构建
 ├── docs
 │   └── zh                    # 中文文档
 ├── examples                  # 模型使用说明、训练配置与启动脚本
 ├── fsdp_training             # 训练框架代码
 │   ├── checkpoint            # HF/DCP检查点与离线权重转换
 │   ├── config                # YAML配置解析与命令行覆盖
 │   ├── data                  # 数据集、预处理、采样与DataLoader
 │   ├── distributed           # 设备网格与分布式并行
 │   ├── envs                  # 环境变量管理
 │   ├── features              # 训练优化特性接入
 │   ├── log                   # 日志、训练指标与TensorBoard
 │   ├── loss                  # 损失计算
 │   ├── models                # 模型注册与适配
 │   ├── ops                   # 算子与FSDP适配
 │   ├── optimizer             # 优化器、梯度裁剪与学习率调度
 │   ├── params                # 参数定义
 │   ├── tasks                 # 推理、评测与LoRA权重合并等任务入口
 │   ├── tools                 # 性能采集与内存快照
 │   ├── train                 # 训练入口与训练循环
 │   └── utils                 # 公共工具
 ├── pre-commit                # 代码检查配置
 ├── tests                     # 单元测试与系统测试
 ├── LICENSE
 ├── pyproject.toml            # 项目依赖与构建配置
 └── README.md
```

## 文档导航

---

- [项目简介](docs/zh/introduction.md)：了解框架定位、总体架构和主要能力。
- **入门指南**：从环境安装到启动训练。
  - [环境安装](#安装)
  - [快速上手](#快速上手)
- **训练配置与特性**：查询训练参数，了解分布式并行与显存优化的配置方法。
  - [训练参数](docs/zh/features/_arguments.md)
  - [特性列表](docs/zh/features/_supported_features.md)
  - [分布式并行](docs/zh/features/distributed/)
  - [显存优化](docs/zh/features/memory/)
- **任务与工具**：使用LoRA微调、原生推理、权重转换和训练性能分析工具。
  - [LoRA微调](docs/zh/tasks/lora_finetune.md)
  - [原生推理](docs/zh/tasks/inference.md)
  - [评测框架](docs/zh/tasks/evaluation.md)
  - [权重转换](docs/zh/tools/checkpoint_converter.md)
  - [性能数据采集](docs/zh/tools/profiling.md)
- **开发与贡献**：接入新模型与数据集，运行测试并贡献用例。
  - [模型与数据集适配](docs/zh/develop/model_adapation.md)
  - [测试用例贡献指南](tests/README.md)

## 入门指南

---

### 安装

在Linux昇腾NPU服务器上，按 [源码安装指南](docs/zh/getting_started/install_guide.md) 准备环境和依赖，再安装本项目：

```bash
git clone https://gitcode.com/Ascend/FSDPTraining.git
cd FSDPTraining
python -m pip install -e .
```

### 快速上手

Toy示例使用单机两张昇腾NPU运行20步训练，无需下载权重或数据集。根据实际环境调整启动脚本中的CANN路径和通信端口后，在仓库根目录执行：

```bash
bash -o pipefail examples/toy/finetune_toy.sh
```

详细步骤和结果检查参见 [快速入门指南](docs/zh/getting_started/quick_start.md)。

## 训练方案与特性

---

### 任务能力

- **全量微调**：通过统一训练入口更新模型的可训练参数，支持分布式训练。
- **LoRA微调**：通过训练低秩适配器完成微调，支持适配器权重的保存、加载及与基础权重合并。
- **断点续训**：保存并恢复模型、优化器、随机数及数据加载状态，从检查点继续训练。
- **数据工程**：提供数据集注册、预处理、批处理、序列打包、分布式采样和有状态数据加载能力。

### 支持特性

- **分布式特性**：支持FSDP2参数、梯度和优化器状态分片，Ulysses上下文并行、专家并行及专家FSDP，并提供专家负载均衡、分块专家计算和通信计算重叠能力。
- **加速特性**：支持数据预取、定制参数预取、激活重计算、异步激活卸载、激活暂存和算子重放，以及Chunk Loss、Chunk MBS等分块计算优化。

各特性的功能说明与配置方法参见 [特性列表](docs/zh/features/_supported_features.md)。

## 权重转换与断点续训

---

FSDPTraining支持Hugging Face safetensors与DCP检查点的双向转换。训练时可加载HF或DCP权重，DCP还可保存模型、优化器、学习率调度器、PyTorch随机数和数据加载状态，用于恢复训练进度。转换命令、参数与目录要求参见 [权重转换](docs/zh/tools/checkpoint_converter.md)。

LoRA支持适配器权重保存、加载及与基础权重合并，具体用法参见 [LoRA微调](docs/zh/tasks/lora_finetune.md)。

## 测试

---

FSDPTraining提供UT与ST两类测试。UT使用pytest验证独立功能，ST运行真实训练并检查步数和迭代耗时。测试运行方式、用例添加与CI流程参见 [测试用例贡献指南](tests/README.md)。

## License 声明

---

Ascend FSDPTraining提供的模型，如模型目录下存在License的，以该License为准。如模型目录下不存在License的，以Apache 2.0许可证许可，对应许可证文本可查阅Ascend FSDPTraining根目录[LICENSE](./LICENSE)文件。

## 贡献声明

---

### 1. 报告问题

- 提交问题前，请先检索仓库的 [Issues列表](https://gitcode.com/Ascend/FSDPTraining/issues)，查看是否已有相关讨论或解决方案。
- 如未找到对应问题，请 [新建Issue](https://gitcode.com/Ascend/FSDPTraining/issues/create/choose)，说明问题现象、复现步骤、预期结果和运行环境，并提供相关日志，便于定位问题。

### 2. 贡献代码流程

欢迎贡献代码、模型适配、测试用例和文档，提交改动时请遵循以下流程：

1. 在个人分支上开发，根据改动补充相应的测试和文档，并完成本地验证。
2. 向本仓库发起 [Pull Request（PR）](https://gitcode.com/Ascend/FSDPTraining/merge_requests)，按PR模板说明改动目的、实现方式和验证结果。
3. 与维护者沟通评审安排，根据评审意见修改代码并更新PR。
4. PR通过评审后，在评论区输入 `compile`，触发门禁流水线（CI），并根据检查结果修复问题。
5. 评审和CI检查通过后，由仓库维护者完成最终审核并合入目标分支。

测试运行方式与用例添加要求参见 [测试用例贡献指南](tests/README.md)。感谢您参与FSDPTraining的开发与完善！

## 致谢

---

感谢社区开发者对FSDPTraining的贡献。
