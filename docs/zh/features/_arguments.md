# 训练参数

本文列出训练示例YAML中使用的通用参数，默认值以本仓代码声明为准。参数名按所属YAML段列出，嵌套字段使用点号路径。

## 模型参数（ModelArguments）

包含模型来源、注意力实现与精度等通用配置，对应YAML的model段。

| 参数名 | 类型 | 默认值 | 详细说明 |
| :--- | :--- | :--- | :--- |
| model_id | Optional[str] | None | 模型注册标识。指定后从本仓模型注册表构建模型，模型插件通过training.plugin导入。 |
| model_name_or_path | Optional[str] | None | 模型目录或标识，用于读取模型配置和构建模型。各适配器的文件要求见对应模型示例。 |
| trust_remote_code | bool | False | 是否允许Transformers加载模型自定义代码。 |
| attn_implementation | Optional[Literal['eager', 'sdpa', 'flash_attention_2', 'flash_attention_3', 'native-sparse']] | flash_attention_2 | 注意力实现方式，具体可用实现由模型适配器和运行设备决定。 |
| dtype | Optional[str] | auto | 自定义模型和Transformers meta初始化路径的参数类型转换。auto转换为FP32，None或空字符串跳过转换。 |

## 数据参数（DataArguments）

对应YAML的data段。此处仅列出通用必填参数，并说明模型、任务所需的数据配置差异，可选参数暂不展开。

### 通用必填参数

| 参数名 | 类型 | 默认值 | 详细说明 |
| :--- | :--- | :--- | :--- |
| dataset_param.dataset_type | str | 无（必填） | 数据集工厂的注册标识，通过training.plugin导入对应数据插件。 |
| dataloader_param.dataloader_mode | str | 无（必填） | 数据加载模式，支持base和sampler。 |
| dataloader_param.sampler_type | str | 无（必填） | 采样器类型，当前配置类要求显式提供；sampler模式支持BaseRandomBatchSampler和SeedRandomBatchSampler。 |
| dataloader_param.shuffle | bool | 无（必填） | sampler模式下是否打乱样本。 |
| dataloader_param.drop_last | bool | 无（必填） | sampler模式下是否丢弃末尾不完整批次，两种随机batch sampler要求为True。 |
| dataloader_param.pin_memory | bool | 无（必填） | 是否使用锁页内存。 |

### 数据集配置说明

dataset_param下的basic_parameters、preprocess_parameters和attr用于组织数据集配置。这三个字段下的具体参数及必填条件与模型、训练任务、输入模态和所选数据插件相关，同一模型在不同任务下也可能需要不同的配置。填写时应以当前数据处理流程的要求为准。

| 字段 | 应填写的内容 | 配置依据 |
| :--- | :--- | :--- |
| dataset_param.basic_parameters | 数据来源、序列长度、任务类型等数据基础配置。 | 按实际数据位置和训练任务填写，确保数据读取、样本组织及标签构造符合任务要求。 |
| dataset_param.preprocess_parameters | tokenizer/processor的加载信息，以及当前输入模态所需的预处理配置。 | 按模型使用的分词器、处理器和输入要求填写；具体参数取决于数据插件执行的预处理流程。 |
| dataset_param.attr | 数据列名、消息字段名及角色标识等映射信息。 | 按数据文件的实际结构填写，使数据插件能够正确识别文本、对话和媒体内容。 |

具体字段名、取值及必填范围以所选数据插件实现和对应任务配置为准。切换模型、任务、输入模态或数据格式时，需重新核对上述配置；需要自定义collator时，通过dataloader_param.collate_param.collator_id指定注册标识，确保其输出与模型输入要求匹配。

## 并行参数（ParallelArguments）

对应YAML的parallel段。此处仅列出FSDP的基本配置及启用CP、EP时所需的核心参数，可选参数暂不展开。CP、EP相关字段按实际启用的并行方式配置。

| 参数名 | 类型 | 默认值 | 详细说明 |
| :--- | :--- | :--- | :--- |
| fully_shard_parallel_size | Union[str, int] | auto | FSDP分片规模。auto按WORLD_SIZE除以tensor_parallel_size计算，显式值须整除WORLD_SIZE，并为CP总规模的整数倍。 |
| fsdp_plan.apply_modules | List[str] | [] | 单独建立FSDP单元的模块名称或匹配模式，按模型实际模块结构填写。常规路径在子模块分片后包裹根模型。 |
| ulysses_parallel_size | int | 1 | Ulysses上下文并行规模，1表示关闭。启用时需由模型实现configure_context_parallel。 |
| expert_parallel_size | int | 1 | 专家并行规模，1表示关闭。启用EP时设为大于1，并配置ep_plan.apply_modules与ep_plan.dispatcher。 |
| ep_plan.apply_modules | List[str] | [] | 启用EP时需配置的专家模块名称或匹配模式，按模型实际模块结构填写；专家总数须能被EP规模整除。 |
| ep_plan.dispatcher | Union[Literal['all2all', 'allgather', 'mc2', 'domino', 'chunkmoe'], Callable, str] | None | 专家分发实现，可选内置dispatcher，也可由Python调用方提供callable。启用EP时需显式选择。 |

## 训练参数（TrainingArguments）

对应YAML的training段。此处仅列出学习率、优化器、批大小、训练步数及插件加载等基本配置，可选参数暂不展开。

| 参数名 | 类型 | 默认值 | 详细说明 |
| :--- | :--- | :--- | :--- |
| lr | float | 5e-05 | 训练使用的目标学习率，按模型和任务设置。 |
| optimizer | Literal['adamw', 'adamw_swap', 'muon'] | adamw | 优化器类型，支持adamw、adamw_swap和muon。 |
| micro_batch_size | int | 1 | 单个数据并行rank的训练微批次大小。两种随机批采样器在各rank分配样本前，丢弃每轮末尾不足`micro_batch_size × 数据并行规模`的样本，保证各rank微批数相同。 |
| gradient_accumulation_steps | Optional[int] | None | 梯度累积次数，None时配置初始化为1。全局批大小按micro_batch_size、数据并行规模和该值的乘积计算。 |
| train_iters | int | 10000 | 训练总迭代数，每次优化器更新计一次。 |
| plugin | List[str] | [] | 模型与数据集插件的导入路径列表，用于注册当前训练所需的模型和数据处理入口。 |

## 工具参数（ToolsArguments）

对应YAML的tools段。此处仅列出工具开关、采集时间范围和输出目录等基本配置，可选采集项暂不展开。采集相关字段仅在启用对应工具时配置。

| 参数名 | 类型 | 默认值 | 详细说明 |
| :--- | :--- | :--- | :--- |
| profile.enable | bool | False | 是否启用性能采集。 |
| profile.static_param.save_path | str | ./profiling | 性能采集结果输出目录。 |
| profile.static_param.start_step | int | 10 | 从采集器启动后跳过的训练迭代数，0表示从采集器初始化时开始记录。 |
| profile.static_param.end_step | int | 11 | 采集窗口结束步数，采集范围为[start_step, end_step)，须大于start_step。 |
| memory_profile.enable | bool | False | 是否启用分配器内存历史记录与快照导出。 |
| memory_profile.start_step | int | 1 | 内存采集器开始记录的步数。 |
| memory_profile.end_step | int | 2 | 内存采集器导出快照并停止记录的步数。 |
| memory_profile.save_path | str | ./memory_snapshot | 内存快照输出目录。 |
| tensorboard.enable | bool | False | 是否将训练标量写入TensorBoard。 |

## 优化特性参数（FeatureArguments）

对应YAML的features段。此处仅列出损失计算方式、特性开关、作用模块及基本分块参数，可选调优项暂不展开。各特性按需启用，模块路径和分块配置需与模型结构及输入接口匹配。

| 参数名 | 类型 | 默认值 | 详细说明 |
| :--- | :--- | :--- | :--- |
| recompute | bool | False | 是否启用激活重计算。 |
| recompute_plan.apply_modules | List[str] | [] | 启用重计算时配置的模块或方法匹配模式列表，按模型实际模块结构填写。 |
| loss_cfg.loss_type | Optional[str] | raw | 损失计算方式，raw使用模型内部损失。框架损失支持default、per_token_loss和per_sample_loss。 |
| enable_chunk_loss | bool | False | 是否启用分块损失计算，与chunkloss_plan配合使用。 |
| chunkloss_plan.apply_module | str | lm_head | 应用分块损失计算的输出头模块名。 |
| chunkloss_plan.chunk_size | Optional[int] | None | 沿序列维使用的分块大小，启用默认实现时None按1024处理。 |
| enable_activation_offload | bool | False | Act Stash 激活卸载开关，需同时配置activation_offload_plan.apply_modules。 |
| activation_offload_plan.impl | str | stash | 激活卸载实现，仅支持stash。 |
| activation_offload_plan.apply_modules | Optional[List[str]] | None | 启用激活卸载时需配置的模块名称或匹配模式列表。 |
| enable_chunk_mbs | bool | False | 是否对选定模块启用微批次切分。 |
| chunkmbs_plan.apply_modules | List[str] | None | 应用微批次切分的模块列表，开启时不能为空。 |
| chunkmbs_plan.chunk_mbs | int | 1 | 切分后每个微批次的大小，开启时必须大于0。 |
