# FSDPTraining 模型与数据集迁移适配指南

本文说明如何把新模型和新数据集接入 FSDPTraining。核心目标是打通以下闭环：

```text
配置 -> 插件注册 -> 模型/数据构建 -> batch 对齐 -> loss.backward -> FSDP2 分片与检查点
```

建议先用单卡、小数据、少步数验证模型与数据契约，再开启 FSDP2 分片、重计算、专家并行等高级特性。

## 1. 接入流程

训练入口和关键组件如下：

```text
torchrun
  -> fsdp_training/train/trainer.py
  -> ConfigManager 解析顶层 YAML
  -> import_plugin 导入 training.plugin
  -> ModelHub.build 构建模型
  -> ParallelApplier 应用 EP、FSDP2 和 prefetch
  -> build_mm_dataset / build_mm_dataloader 构建数据
  -> TrainEngine: model(**batch, use_cache=False).loss.backward()
```

迁移时先保证以下名称一一对应：

| 配置项 | 代码侧 | 常见问题 |
|---|---|---|
| `model.model_id` | `@model_register.register("<model_id>")` | 注册名不一致 |
| `dataset_type` | `@data_register.register("<dataset_type>")` | 数据插件未导入或注册名不一致 |
| `training.plugin` | 模型和数据插件所在包 | 插件路径错误 |
| `batch` 的 key | 模型 `forward` 参数 | 字段名、shape 或 dtype 不匹配 |
| `fsdp_plan.apply_modules` | `named_modules()` 中的真实路径 | 使用泛化路径或路径未匹配 |

## 2. 迁移准备

开始编码前，先确认：

| 项目 | 需要明确的内容 |
|---|---|
| 数据 | 原始格式、字段、tokenizer/processor、长度与多模态预处理 |
| batch | `collate_fn` 输出的 key、tensor shape 和 dtype |
| 模型 I/O | `forward` 的必选/可选参数及 `**kwargs` 兼容性 |
| loss | 模型是否返回带 `.loss` 的对象，label shift 和 `ignore_index` 如何处理 |
| 配置 | `config.json` 是否存在，`model_type` 和 `architectures` 是否可识别 |
| 权重 | HF 权重、第三方权重或 DCP 权重的加载方式 |
| 模块路径 | `named_modules()` 中 transformer layer、attention、expert、`lm_head` 的真实名称 |
| 并行需求 | 是否需要 CP、EP、重计算、offload、chunk loss 或 LoRA |

首轮验证只保留必要变量：

1. 使用最小真实数据子集，固定单机少卡、短序列和少量 step。
2. 使用 `features.loss_cfg.loss_type: raw`。
3. 关闭 EP、recompute、prefetch、activation offload 和 chunk 相关特性。
4. 先验证单卡前向、反向和参数更新，再验证多卡 FSDP2。
5. 上述步骤验证通过后，再使能高阶特性和并行策略验证。

## 3. 目录规划

推荐按以下结构组织新增代码：

```text
examples/<case_name>/
├── <case_name>_config.yaml
└── finetune_<case_name>.sh

fsdp_training/models/<model_name>/
├── __init__.py
├── configuration_<model_name>.py   # 仅 AutoConfig 路线需要
└── modeling_<model_name>.py # （可选）模型类可以从第三方导入

fsdp_training/data/datasets/<dataset_name>/
└── <dataset_name>.py
```

配置与启动脚本放在 `examples`，模型和数据插件分别放在 `fsdp_training/models` 与 `fsdp_training/data/datasets`。

## 4. 接入模型

### 4.1 选择构建路线

`ModelHub` 会先对 `model.model_name_or_path` 调用 `AutoConfig.from_pretrained`：

| 路线 | 适用场景 | 实现重点 |
|---|---|---|
| AutoConfig 路线 | 模型目录有可识别的 `config.json` | 使用 `architectures` 对应的 Transformers 类，或通过 `model_id` 注册适配类 |
| 完全自定义路线 | 没有可识别的 AutoConfig，或需要自行解析权重 | 实现接收 `ModelArguments` 的 `BaseModel` |

AutoConfig 加载成功时，`ModelHub` 优先使用注册的 `model_id`，没有注册则使用 `architectures[0]`；加载失败时自动进入自定义模型构建。自定义路线必须配置 `model.model_id`。

### 4.2 最小模型接口

AutoConfig 路线可先注册自定义配置（推荐使用transformers config注册）：

```python
# fsdp_training/models/my_model/configuration_my_model.py
from transformers import PretrainedConfig


class MyModelConfig(PretrainedConfig):
    model_type = "my_model_type"

    def __init__(self, vocab_size=32000, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
```

```python
# fsdp_training/models/my_model/__init__.py
from transformers import AutoConfig

from .configuration_my_model import MyModelConfig

AutoConfig.register("my_model_type", MyModelConfig)
```

模型适配类需要同时支持普通构建和 meta 构建：

```python
from fsdp_training.models.base_model import BaseModel, WeightInitMixin
from fsdp_training.utils.register import model_register

from .modeling_my_model import MyForConditionalGeneration


@model_register.register("my_model")
class MyTrainingModel(
    MyForConditionalGeneration,
    BaseModel,
    WeightInitMixin,
):
    @classmethod
    def _from_config(cls, config, **kwargs):
        # 只构建结构，不读取权重文件。
        return cls(config, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path=None,
        config=None,
        **kwargs,
    ):
        if config is None:
            raise ValueError("config is required")

        model = cls._from_config(config)
        if pretrained_model_name_or_path:
            model.load_original_weights(
                pretrained_model_name_or_path,
                dtype=kwargs.get("dtype"),
            )
        return model
```

`load_original_weights` 需要由模型实现权重映射、分片加载和缺失权重检查。

完全自定义路线中，`from_pretrained` 接收完整的 `ModelArguments`：

```python
import torch

from fsdp_training.models.base_model import BaseModel
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.register import model_register


@model_register.register("my_custom_model")
class MyCustomModel(torch.nn.Module, BaseModel):
    @classmethod
    def _from_config(cls, config: ModelArguments, **kwargs):
        return cls(config, **kwargs)

    @classmethod
    def from_pretrained(cls, config: ModelArguments, **kwargs):
        model = cls._from_config(config, **kwargs)
        model.load_original_weights(config.model_name_or_path)
        return model
```

注意：

- `model.model_id` 对应模型注册名，不对应 `model_type`。
- 若导入的模型是标准的transformers模型，或者本身具有`_from_config`和`from_pretrained`方法，可以不用继承`BaseModel`和重写这两个方法。
- 自定义配置的 `model_type` 对应 `AutoConfig.register` 的第一个参数。
- `_from_config` 必须能只构建模块结构，不能读取实际 tensor。
- 自定义初始化规则与 `WeightInitMixin` 不兼容时，应覆盖 `_init_weights`。
- 模型专属 YAML 字段较多时，可在 `overwrite_transformer_config` 中显式合并；自定义路线直接读取 `ModelArguments`。

### 4.3 forward 与 loss

`TrainEngine` 固定执行：

```python
output = model(**batch, use_cache=False)
loss = output.loss
loss.backward()
```

因此模型输出必须提供 `.loss`。推荐返回 `ModelOutput` 或自定义 dataclass：

```python
from dataclasses import dataclass

import torch
from transformers.modeling_outputs import ModelOutput


@dataclass
class MyOutput(ModelOutput):
    loss: torch.Tensor = None
    logits: torch.Tensor = None


def forward(
    self,
    input_ids,
    labels=None,
    attention_mask=None,
    use_cache=False,
    **kwargs,
):
    logits = self.compute_logits(input_ids, attention_mask)
    loss = self.compute_loss(logits, labels) if labels is not None else None
    return MyOutput(loss=loss, logits=logits)
```


### 4.4 FSDP 模块路径

`fsdp_plan.apply_modules` 使用模型的完整模块路径。配置前先打印并核对：

```python
for name, module in model.named_modules():
    print(name, type(module).__name__)
```

`{*}` 表示数字索引，例如：

```text
model.layers.{*}
model.layers.{*}.mlp.experts
```

首次接入建议关闭 prefetch。启用 prefetch 后，`apply_modules` 的顺序会影响前向和反向预取顺序，不能随意调整。

## 5. 接入数据集

### 5.1 注册与构建

`build_mm_dataset` 会用以下参数调用注册对象：

```python
dataset_cls_or_func(
    basic_param=...,
    preprocess_param=...,
    dataset_param=...,
)
```

推荐使用工厂函数适配第三方数据集，要求返回的是一个`torch.utils.data.Dataset`类或子类：

```python
from fsdp_training.utils.register import data_register


@data_register.register("my_dataset")
def build_my_dataset(
    basic_param,
    preprocess_param=None,
    dataset_param=None,
    **kwargs,
):
    basic_param = basic_param or {}
    preprocess_param = preprocess_param or {}

    return MyDataset(
        data_path=basic_param["data_path"],
        tokenizer_path=preprocess_param.get("model_name_or_path"),
        cutoff_len=basic_param.get("cutoff_len", 2048),
    )
```

注册名必须唯一。重复导入或复用同名注册会直接报错。

### 5.2 batch 契约

`collate_fn` 返回的 key 会直接成为模型 `forward` 的关键字参数：

```python
def collate_fn(self, features):
    return {
        "input_ids": torch.stack([item["input_ids"] for item in features]),
        "labels": torch.stack([item["labels"] for item in features]),
        "attention_mask": torch.stack(
            [item["attention_mask"] for item in features]
        ),
    }
```

建议遵守以下规则：

- 与模型和任务相关，此处仅作示例。

### 5.3 collate_fn 选择

使用 `dataloader_mode: sampler` 时：

1. 配置了 `collate_param` 且 Dataset 实现了 `collate_fn`，优先使用 Dataset 的实现。
2. 否则通过 `collate_param.collator_id` 查找内置 collator。
3. `model_name` 字段已弃用，新配置应使用 `collator_id`。

自定义 batch 格式优先实现 Dataset 自己的 `collate_fn`。可保留通用参数：

```yaml
dataloader_param:
  collate_param:
    ignore_pad_token_for_loss: false
    pad_to_multiple_of: 8
```

## 6. 编写训练配置

最小配置骨架如下。`apply_modules` 需替换为新模型的真实模块路径：

```yaml
parallel:
  fully_shard_parallel_size: auto
  tensor_parallel_size: 1
  fsdp_plan:
    apply_modules:
      - model.layers.{*}
    param_dtype: bf16
    reduce_dtype: fp32
    num_to_forward_prefetch: 0
    num_to_backward_prefetch: 0
  ring_attention_size: 1
  ulysses_parallel_size: 1
  expert_parallel_size: 1

data:
  dataset_param:
    dataset_type: my_dataset
    basic_parameters:
      data_path: /path/to/train.jsonl
      cutoff_len: 2048
    preprocess_parameters:
      model_name_or_path: /path/to/tokenizer
  dataloader_param:
    dataloader_mode: sampler
    sampler_type: BaseRandomBatchSampler
    num_workers: 4
    pin_memory: true
    shuffle: true
    drop_last: true
    collate_param:
      ignore_pad_token_for_loss: false
      pad_to_multiple_of: 8

model:
  model_id: my_model
  model_name_or_path: /path/to/model_or_config
  trust_remote_code: true
  freeze: []

features:
  loss_cfg:
    loss_type: raw
  recompute: false

training:
  micro_batch_size: 1
  gradient_accumulation_steps: 1
  train_iters: 20
  lr: 1.0e-5
  lr_decay_style: cosine
  lr_warmup_ratio: 0.1
  weight_decay: 0.0
  clip_grad: 1.0
  seed: 42
  init_model_with_meta_device: false
  optimizer: adamw
  adam_fused: true
  plugin:
    - fsdp_training/models/my_model
    - fsdp_training/data/datasets/my_dataset
```

关键约束：

- `training.plugin` 必须覆盖模型和数据插件。
- `fully_shard_parallel_size: auto` 按 `world_size // tensor_parallel_size` 推导。
- 当前 `tensor_parallel_size` 必须为 `1`。
- `fully_shard_parallel_size: 1` 且未启用 meta 初始化时会走 DDP，适合单卡调试，不等同于 FSDP2 分片验证。
- 若配置了 `apply_modules`，至少一个模式必须匹配真实模块。
- 开启 EP 时，专家模块和 `hook_modules` 需按模型实际层级配置。

## 7. 权重加载与检查点

权重加载方式应与模型构建方式匹配：

| 场景 | 建议配置 |
|---|---|
| 普通构建，由模型加载 HF/第三方权重 | `init_model_with_meta_device: false` |
| 先建 meta 结构，再加载 HF 权重 | `init_model_with_meta_device: true`，设置 `training.load` 和 `load_format: hf` |
| 大模型使用 DCP 权重 | meta 初始化，`training.load` 指向 DCP 目录 |
| 从训练检查点续训 | 使用 DCP，并恢复模型、优化器、RNG 和数据进度 |

同一份基础权重只应由一个入口加载：

- 非 meta 路线由模型 `from_pretrained` 加载时，不再重复配置基础权重加载。
- meta 路线中，`_from_config` 只建结构，权重由 `training.load` 加载。
- 从 HF 权重初始化时，通常设置 `no_load_optim: true` 和 `no_load_rng: true`。
- `load_strict` 在正式训练中应尽量保持严格，以尽早发现 key 或 shape 不匹配。

HF 与 DCP 权重的离线转换参见[权重转换指南](../tools/checkpoint_converter.md)。

## 8. 启动训练

新增 `examples/<case_name>/finetune_<case_name>.sh`：

```bash
#!/usr/bin/env bash
source /usr/local/Ascend/cann/set_env.sh

NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0

torchrun \
  --nproc_per_node "${NPUS_PER_NODE}" \
  --nnodes "${NNODES}" \
  --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  fsdp_training/train/trainer.py \
  examples/<case_name>/<case_name>_config.yaml
```

多机训练时，每个节点使用相同的 `MASTER_ADDR`、`MASTER_PORT` 和 `NNODES`，并设置不同的 `NODE_RANK`。


## 9. 常见问题

| 现象 | 优先检查 |
|---|---|
| `ID ... is not registered` | `training.plugin`、注册名和配置名是否一致 |
| `ID ... is already registered` | 是否重复导入插件或复制了同名注册 |
| 自动进入 `Building custom model` | `config.json`、`model_type` 和 AutoConfig 注册是否正确 |
| `No data collator is specified` | `collate_param` 或 Dataset `collate_fn` 是否配置 |
| `[FSDP2] No module named ...` | `apply_modules` 是否匹配真实模块路径 |
| 模型没有 `.loss` | 模型是否计算 loss，输出对象是否提供 `loss` 属性 |
| `forward() got an unexpected keyword argument` | batch key 与模型签名是否一致 |
| loss 为 `None` 或无法反传 | `labels` 是否传入，shift 是否重复，loss 是否为标量 |
| meta 初始化后权重异常 | `training.load`、`load_format`、参数映射和 `load_strict` |
| 单卡正常、多卡出现 Tensor/DTensor 混用 | 分片层级、重计算边界和自定义 tensor 操作 |

迁移完成前至少确认：

- 数据与模型注册名唯一且与配置一致。
- batch key、shape、dtype 与模型 `forward` 一致。
- `output.loss` 可反传，参数能够正常更新。
- `_from_config` 能在 meta device 上构建结构。
- `from_pretrained` 与 `ModelHub` 的调用签名兼容。
- `apply_modules` 使用真实路径；未验证 prefetch 时保持为 `0`。
- 单卡验证通过后再验证多卡 FSDP2。
- 真实权重已正确加载，checkpoint 可保存并恢复。
- 高级特性逐项启用，每项都有可复现的验证结果。
