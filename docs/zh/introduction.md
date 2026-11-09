# FSDPTraining简介

FSDPTraining是面向昇腾平台的大模型端到端训练最佳实践，同时支持大语言、多模态理解、多模态生成、全模态等模型。它以PyTorch FSDP2为分布式后端，包含数据工程、权重转换、断点续训等能力，并结合FSDPTurbo的分布式与加速特性，为华为昇腾芯片提供极致性能的大模型训练解决方案。

## 总体架构

FSDPTraining昇腾大模型训练解决方案整体架构如下图，整体分为三个层次：

- 昇腾基础软硬件。包括昇腾AI处理器、昇腾服务器等硬件，为海量数据计算与模型训练提供强大的并行算力；CANN（Compute Architecture for Neural Networks），作为昇腾AI处理器的软件引擎，提供了高度优化的基础算子和通信库（HCCL）；PyTorch + TorchNPU支持业界主流的PyTorch深度学习框架，并通过TorchNPU插件将PyTorch的运算无缝对接到昇腾硬件，使得开发者能够使用熟悉的编程范式与API，发挥昇腾的算力优势。

- 分布式后端。基于PyTorch FSDP2完成模型参数、梯度和优化器状态的分片管理，提供高效的分布式训练能力，支持大规模模型的训练与优化。

- FSDPTraining。覆盖大语言、多模态理解、多模态生成和全模态模型，提供全量微调、LoRA微调、推理、评测、断点续训、数据工程和权重转换等端到端能力，负责训练流程编排、FSDP2接入和数据预取，使能FSDPTurbo的优化特性，充分发挥昇腾硬件的优势，支持大模型的高效训练与部署。

图1 FSDPTraining总体架构
![FSDPTraining 总体架构](figures/introduction/architecture_fsdptraining.jpg)

## 应用场景

| 场景 | 说明 |
| --- | --- |
| 大语言模型 | 面向文本理解、内容生成、知识问答等场景。 |
| 多模态理解模型 | 面向文本、图像和视频等多模态信息的联合感知与理解场景。 |
| 多模态生成模型 | 面向文生图、文生视频和图生视频等内容生成场景。 |
| 全模态模型 | 面向文本、图像、音频和视频的统一感知、理解与生成场景。 |

## 任务能力

FSDPTraining 以统一配置和插件机制组织模型、数据集、并行策略及训练特性，主要提供以下任务能力：

| 能力 | 说明 |
| --- | --- |
| 全量微调 | 使用统一训练入口更新模型可训练参数，并可组合FSDP2、专家并行、重计算等特性。 |
| LoRA 微调 | 支持LoRA 注入、适配器保存与加载，以及LoRA权重合并。详细说明参见 [LoRA 微调](tasks/lora_finetune.md)。 |
| 断点续训 | 通过分布式检查点保存并恢复模型、优化器、随机数及数据加载状态，使训练能够从已保存进度继续执行。 |
| 数据工程 | 提供数据集注册、预处理、批处理、packing、分布式采样和有状态数据加载能力。 |
| 权重转换 | 支持Hugging Face safetensors与DCP checkpoint之间的双向转换。详细说明参见 [权重转换](tools/checkpoint_converter.md)。 |

新增模型或数据集时，可参见 [模型与数据集迁移适配指南](develop/model_adapation.md) 完成插件注册、模型与数据构建、batch对齐及分布式配置。

## 分布式特性

FSDPTraining使用FSDP2作为分布式后端，并通过FSDPTurbo扩展序列并行和专家并行能力。

| 特性 | 归属 | 说明 |
| --- | --- | --- |
| FSDP2 | FSDPTraining | 对模型参数、梯度和优化器状态进行分片，在保持PyTorch原生编程方式的同时降低单卡显存占用。 |
| 序列并行 | FSDPTurbo | 提供Ulysses Context Parallel，将长序列沿序列维切分到不同设备。使用方法参见 [Ulysses Context Parallel](features/distributed/ulysses%20context_parallel.md)。 |
| 专家并行与EFSDP | FSDPTurbo | 支持专家切分、专家参数分片，以及All-to-All、AllGather Dispatcher等MoE通信方式。使用方法参见 [专家并行](features/distributed/expert_parallel.md)。 |
| MoE 并行优化 | FSDPTurbo | 支持专家负载均衡、Chunk MoE、通信计算重叠和专家重计算。相关说明参见 [专家负载均衡](features/distributed/ep_balance.md) 和 [分块专家计算](features/distributed/chunk_moe.md)。 |

## 加速特性

加速特性围绕数据加载、参数通信、激活显存和计算过程中的显存峰值展开，可根据模型结构及训练规模组合使用。

| 特性 | 归属 | 说明 |
| --- | --- | --- |
| 数据预取 | FSDPTraining | 通过CPU数据预取和异步H2D搬运，将数据准备与模型计算重叠，减少训练过程等待。 |
| 定制参数预取 | FSDPTurbo | 支持每个模型通过`set_modules_to_prefetch`定制前向参数预取和反向参数预取，提前发起后续模块所需参数的聚合通信。 |
| 重计算与激活管理 | FSDPTurbo | 支持激活重计算、异步激活卸载、Act Stash、Swap Core和Op Replay，在显存占用、重计算开销与数据搬运之间进行权衡。详细说明参见 [Act Stash](features/memory/act_stash.md)、[Swap Core](features/memory/swap_core.md) 和 [Op Replay](features/memory/op_replay.md)。 |
| 分块优化 | FSDPTurbo | 支持Chunk Loss和Chunk MBS，通过分块计算降低训练过程中的显存峰值。 |

不同优化特性可能存在组合约束。例如Chunk MBS当前不能与序列并行同时开启。启用特性前，请结合对应文档、模型结构和目标硬件环境进行配置与验证。
