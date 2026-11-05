# FSDPTraining 低精度训练指南

## 背景与挑战

大语言模型、视觉语言模型和视频生成模型不断扩大参数规模和序列长度，训练过程面临更高的计算、参数通信和显存压力。低精度是Ascend 950硬件的新特性，通过mxfp8等低精度量化提高计算效率。

## 解决方案

FSDPTraining 支持在 FSDP2 训练中使用低精度量化（例如 mxfp8）。量化转换在
TP、EP 和 FSDP 包装之前完成，可配合低精度 all-gather 降低参数通信量和显存占用。

低精度训练可能带来精度损失。正式训练前，建议使用目标模型和数据集验证收敛情况、
训练吞吐。

## 使用方法

### 1. 参数概览

量化功能配置在 `features` 下。`enable_quantization` 控制是否启用量化，具体参数放在
`features.quantization_plan` 中。字段定义位于
`fsdp_training/params/feature_args.py` 的 `QuantizeConfig`。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enable_quantization` | bool | `false` | 是否启用量化功能。该字段位于 `features` 下。 |
| `quant_recipe` | str | null | 量化配方名称，支持 `mxfp8`。 |
| `quant_format` | str | null | 量化数据类型格式，支持 `e4m3`、`hybrid` |
| `block_size` | int | 32 | 每次量化的元素个数，当前仅支持 `32` 量化块大小。 |
| `quant_apply_modules` | List[str] | [] | 应用量化的层或模块列表，如 `["model.language_model.layers.{*}"]` |
| `quant_ignored_modules` | List[str] | [] | 不应用量化的子模块列表，如 `["*lm_head", "*gate"]` |
| `converters` | List[str] | [] | 量化转换器列表，支持 `quantize.linear.mx`、`quantize.moe.mx` |
| `enable_fsdp_low_precision_all_gather` | bool | `true` | 是否启用低精度all-gather |
| `fsdp_low_precision_all_gather_mode` | str | `on-demand` | 低精度all-gather模式, 支持 `on-demand`、 `all` |

### 2. 核心参数说明

#### `quant_recipe`

`quant_recipe` 决定量化使用的缩放策略、缩放粒度、块大小及输入、权重和梯度的数据类型。
配方的完整形式如下：

```text
<scaling_strategy>_<scaling_granularity>[-blocksize0-blocksize1-blocksize2]_<inputs_dtype>_<weight_dtype>_<grads_dtype>
```

各字段含义如下：

| 字段 | 说明 |
|------|------|
| `scaling_strategy` | 缩放策略，如 `dynamic`、`delayed` |
| `scaling_granularity` | 缩放粒度，如 `mx`、`per_tensor`、`per_channel` |
| `blocksize0-blocksize1-blocksize2` | 可选，块大小（仅用于块量化） |
| `inputs_dtype` / `weight_dtype` / `grads_dtype` | 输入、权重、梯度的数据类型，如 `E4M3`、`E5M2` |

预定义配方 `mxfp8` 对应：

```text
dynamic_mx-1-1-32_E4M3_E4M3_E4M3
```

当前仅支持 `mxfp8` 缩放策略，其他配方是否可用取决于所安装的 FSDPTurbo 版本。

#### `quant_apply_modules`

用于指定参与量化的层或模块，支持模块名模式。例如：

```yaml
quant_apply_modules: ["model.layers.{*}"]                # 应用于所有 Transformer 层
quant_apply_modules: ["model.layers.0.self_attn"]        # 应用于第 0 层的自注意力模块
```

#### `quant_ignored_modules`

用于排除不适合量化或需要保持较高精度的子模块列表，支持通配符。

```yaml
quant_ignored_modules: ["*lm_head"]       # 不应用量化到 lm_head 模块
quant_ignored_modules: ["*gate"]          # 不应用量化到 MLP 中的 gate 部分
```

#### `converters`

量化转换器负责将匹配到的模型模块替换为相应的低精度实现。目前支持：

- `quantize.linear.mx`：用于普通线性层（如 FFN）的 MX 量化。
- `quantize.moe.mx`：用于 MoE 专家模块中 GMM 的 MX 量化。

MoE 模型可以同时配置这两种转换器；Dense 模型通常只需要
`quantize.linear.mx`。

#### `enable_fsdp_low_precision_all_gather`

启用后，FSDP 在参数 all-gather 时使用低精度权重，从而减少通信量和通信期间的
显存占用。关闭该选项不会关闭模型量化，只会停用低精度 all-gather。

在开启低精度训练的同时，可以进一步启用该模式以最大化效率提升。

#### `fsdp_low_precision_all_gather_mode`

指定低精度 all-gather 的通信模式：

| 模式 | 说明 |
|------|------|
| `on-demand` | 仅在前向或反向传播时，通信当前所需的低精度权重 |
| `all` | 前向和反向均通信全部低精度权重 |

当 `features.recompute` 已启用、低精度 all-gather 已开启且模式为 `on-demand` 时，
FSDPTraining 会在应用量化转换器前设置内部 `_recompute_aware` 标志，使转换器采用
兼容重计算的处理方式。`_recompute_aware` 是内部状态，不需要在 YAML 中配置。

`all` 模式可能增加通信量；低精度权重附带的缩放因子等元数据也可能带来额外显存开销。
建议在目标训练任务上分别验证性能和显存表现。

### 3. 配置示例

在现有训练配置文件YAML的 `features` 字段下启用量化并配置 `quantization_plan`：

```yaml
features:
  enable_quantization: true
  quantization_plan:
    quant_recipe: mxfp8
    quant_format: e4m3
    block_size: 32
    quant_apply_modules: ["model.language_model.layers.{*}"]
    quant_ignored_modules: ["*lm_head", "*gate"]
    converters: ["quantize.linear.mx", "quantize.moe.mx"]
    enable_fsdp_low_precision_all_gather: true
    fsdp_low_precision_all_gather_mode: "on-demand"
```

模型模块路径必须与 `model.named_modules()` 中的实际名称匹配。不同模型的模块层级可能
不同，请根据模型结构调整 `quant_apply_modules` 和 `quant_ignored_modules`。

## 注意事项

- 当前低精度训练功能仅支持 Ascend 950，Ascend 910B/910C 暂不支持。
- 低精度训练可能影响模型精度；建议先进行小规模精度验证，再用于完整训练。
- `enable_quantization` 默认为 `false`。启用时必须配置非空的 `quant_recipe`。
- 量化功能依赖 FSDPTurbo；转换器构建或模型转换失败时，训练会以
  `Failed to convert quantization plan` 终止。
