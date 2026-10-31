# FSDP2 LoRA 微调

## 使能 LoRA 微调

在 yaml 的 `training.lora` 中打开 `enable`，并按需配置其余参数。LoRA 微调使用与全量微调相同的训练入口 `fsdp_training/train/trainer.py`。

### 配置示例

```yaml
training:
  lora:
    enable: true
    rank: 8
    alpha: 16
    target_modules: all-linear
    dropout: 0.0
    lora_save_only: true
    pretrained_lora_path: null
    disable_peft_moe_conversion: true
```

把上面的 `training.lora` 配置加入训练 yaml（例如 [qwen3_5_35B_config.yaml](../../../examples/qwen3_5/qwen3_5_35B_config.yaml)），另存为 `/path/to/lora.yaml`。

### 参数说明

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `enable` | `false` | 是否开启 LoRA 微调 |
| `rank` | `8` | 低秩矩阵的秩，必须大于 0 |
| `alpha` | `16` | LoRA 缩放系数，必须大于 0。融合时的缩放比例为 `alpha / rank` |
| `target_modules` | `["q_proj", "k_proj", "v_proj"]` | 注入 LoRA 的模块，支持 `all-linear`、通配符和精确名称，见下文 |
| `dropout` | `0.0` | LoRA 层的 dropout，取值范围 `[0, 1)` |
| `lora_save_only` | `false` | 是否只保存 LoRA 权重，见[权重保存](#权重保存) |
| `pretrained_lora_path` | `null` | 预训练 LoRA 权重路径，见[加载预训练 LoRA 权重](#加载预训练-lora-权重) |
| `disable_peft_moe_conversion` | `true` | 是否关闭 PEFT 对 MoE 模型 `target_modules` 的自动转换。`true` 时 `gate_proj`、`up_proj`、`down_proj` 作为 `nn.Linear` 注入（例如 `shared_expert`）。`false` 时 PEFT 会把它们转换为 `target_parameters`，LoRA 作用于路由专家的 `nn.Parameter` |

### target_modules 配置说明

- `all-linear`：自动展开模型里所有 `nn.Linear` 叶子模块。`model.freeze` 中配置的模块（例如 ViT、aligner）不会注入 LoRA。
- 通配符：例如 `language_model.layers.{*}.q_proj`。
- 精确名称：直接写模块名。

## 加载预训练 LoRA 权重

在 yaml 中配置 `pretrained_lora_path`，或在启动命令后追加同名参数：

```yaml
training:
  lora:
    enable: true
    pretrained_lora_path: ./save_path/iter_00000xx/lora_adapter_iteration_xx.safetensors
```

```shell
torchrun ... fsdp_training/train/trainer.py <config.yaml> \
  training.lora.pretrained_lora_path=/path/to/lora_adapter.safetensors
```

## 权重保存

`training.lora.lora_save_only` 和 `training.save_format` 共同决定保存内容：

| 保存方式 | 关键配置 | 保存内容 | 适用场景 |
| :--- | :--- | :--- | :--- |
| 仅保存 LoRA | `lora_save_only: true` | 在保存目录下保存 LoRA 权重 safetensors 和 `adapter_config.json`，不保存基础权重和训练状态 | 分发或复用 adapter，后续与基础模型离线合并 |
| 保存 DCP checkpoint | `lora_save_only: false`、`save_format: dcp` | 以 DCP 格式保存基础权重和 LoRA 权重，不做融合 | 断点续训 |
| 保存 HF checkpoint | `lora_save_only: false`、`save_format: hf` | 保存时按 `base + (alpha / rank) * B @ A` 把 LoRA 融合进基础权重，得到标准 HF 权重 | 推理、部署 |

## 启动训练

使用 `torchrun` 启动 `trainer.py`，并用命令行参数覆盖 yaml 中的模型、数据和输出路径：

```shell
source /usr/local/Ascend/cann/set_env.sh

torchrun --nproc_per_node 8 --master_port 6000 \
  fsdp_training/train/trainer.py /path/to/lora.yaml \
  "model.model_name_or_path=/path/to/Qwen3.5-35B-A3B" \
  "data.dataset_param.preprocess_parameters.model_name_or_path=/path/to/Qwen3.5-35B-A3B" \
  "data.dataset_param.basic_parameters.dataset=/path/to/train.json" \
  "data.dataset_param.basic_parameters.dataset_dir=/path/to/dataset/root" \
  "data.dataset_param.basic_parameters.cache_dir=./cache/qwen3_5_35b_lora" \
  "training.load=/path/to/Qwen3.5-35B-A3B" \
  "training.save=./output/qwen3_5_35b_lora"
```

命令行参数使用 `a.b.c=value` 的形式，优先级高于 yaml。

## 合并 LoRA 权重到 HuggingFace 权重

使用 `lora_save_only: true` 保存的 adapter，可以用下面的命令与原始 HF 权重离线合并：

```shell
python -m fsdp_training.tasks.lora.merge \
  --base-hf-dir /path/to/Qwen3.5-35B-A3B \
  --lora-safetensors ./output/qwen3_5_35b_lora/iter_0000010/lora_adapter_iteration_10.safetensors \
  --output-dir ./output/qwen3_5_35b_merged \
  --device cpu
```

| 参数 | 说明 |
| :--- | :--- |
| `--base-hf-dir` | 基础 HF 权重目录，支持单文件和分片 safetensors |
| `--lora-safetensors` | LoRA adapter 的 safetensors 文件 |
| `--output-dir` | 合并后权重的输出目录，必须为空 |
| `--lora-alpha`、`--lora-rank` | 可选。默认读取 adapter 同目录下的 `adapter_config.json`，也可以显式指定 |
| `--target-modules` | 可选。只合并模块名包含这些子串的 adapter 层，默认合并全部 |
| `--device` | `cpu` 或 `npu`，默认 `cpu` |

合并时会校验：每一个 adapter 目标层都必须在基础 HF 权重中找到，缺失时报错。

合并后的 HF 权重可以直接用于推理，见[原生推理](inference.md)。

## 注意事项

- LoRA 微调依赖 `peft` 库，已在 `pyproject.toml` 中声明。
- Qwen3.5 MoE 模型的示例配置中 `disable_peft_moe_conversion` 为 `true`，LoRA 作用于 `nn.Linear` 层（如 `shared_expert`），不作用于路由专家。如需作用于路由专家，将其设为 `false`。
