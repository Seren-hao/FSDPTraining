# FSDPTraining 权重

## 离线权重转换

FSDPTraining 可复用在线加载使用的 `WeightTransformPipeline`，独立完成
Hugging Face safetensors 与 DCP checkpoint 的双向转换。

### 转换器自动加载

离线命令行工具按 `model_id` 按需加载内置转换器，不需要手动 import 或传入 `--plugin`。
开发新模型时，只需在 `fsdp_training/models/<model_id>/convert.py` 中实现
`WeightTransformPipeline`，并使用 `@ckpt_register.register("<model_id>")` 注册。
模型目录名必须与注册 ID 一致，且为合法的 Python 标识符；无需修改公共注册表或维护模型清单。
命令行入口在显式 `--plugin` 加载之后调用 `auto_loading_converter()` 完成自动加载。
直接调用 Python API `hf_to_dcp()`、`dcp_to_hf()` 时，调用方需先导入对应转换模块，
或调用 `import_plugin(["fsdp_training.models.<model_id>.convert"], strict=True)` 完成注册。

`strict=True` 表示导入指定模块时，如果模块本身或其依赖缺失，立即抛出
`ModuleNotFoundError`，保留原始错误和调用栈。默认 `strict=False` 则打印该错误并跳过该插件。
自动加载使用严格模式，以便区分“转换模块不存在”和“转换模块内部缺少依赖”。

例如 `--model_id qwen3_5_moe` 仅按需导入
`fsdp_training.models.qwen3_5_moe.convert`，不会递归导入模型目录中的其他模块。
转换模块及父包的 `__init__.py` 应保持轻量，避免导入无关训练或数据依赖。

外部转换器、非标准文件路径或其他注册 ID 可继续使用 `--plugin` 指定转换模块，
例如 `--plugin my_package.weight_converter`。已注册的转换器优先使用。
建议指定具体模块；指定整个包会递归导入包内模块。

### MoE 专家权重合并与拆分

模型转换器提供 HF 权重键和 DCP 目标键。以下两种布局共用在线 HF 加载和离线转换入口。
`E` 为专家数，`I` 为专家中间维度，`H` 为隐藏维度。

| HF 存储方式 | 公共接口 | 转换规则 |
|---|---|---|
| 按专家保存，每个专家各有一个 `[I,H]` 的 gate 和 up，如 Qwen3.5 MoE 的 MTP 层 | `merge_moe_expert_weights()` / `split_moe_expert_weights()` | 模型按专家顺序提供交替排列的 gate/up 键。公共函数等齐整组权重，逐专家拼接和堆叠。默认转置后得到 `[E,H,2I]`，`transpose=False` 时得到 `[E,2I,H]`。 |
| 按层保存，所有专家共用一个 gate 键和一个 up 键，如 Step5 | `merge_stacked_moe_expert_weights()` / `split_stacked_moe_expert_weights()` | 模型提供有序的 gate/up 键、DCP 目标键和每个 HF 张量的预期形状 `[E,I,H]`。公共函数校验每次传入的权重，将二维 packed `[E×I,H]` 还原成三维，等两份权重到齐后合并成 `[E,2I,H]`。导出时按原键分别写为两份 `[E,I,H]` 张量。 |

整层接口也接受单个 down 键。模型提供预期形状 `[E,H,I]` 后，导入可接受
`[E×H,I]` 或 `[E,H,I]`，导出使用三维布局。gate/up 跨分片时，转换器把同一个
`_buffered` 前缀属性中的字典传给合并函数。未等齐时返回 `None`，合并成功后清理对应的键。
同类模型可在自己的 `convert.py` 中提供键名和维度，复用这些接口。

### HF 转 DCP

```bash
python -m fsdp_training.checkpoint.offline_converter hf_to_dcp \
  --model_id qwen3_5_moe \
  --hf_dir /path/to/hf_model \
  --dcp_dir /path/to/dcp_model
```

### DCP 转 HF

```bash
python -m fsdp_training.checkpoint.offline_converter dcp_to_hf \
  --model_id qwen3_5_moe \
  --dcp_dir /path/to/dcp_model \
  --hf_dir /path/to/hf_output \
  --origin_hf_dir /path/to/original_hf_model \
  --to_bf16
```

### 量化与反量化

发布的权重为低比特量化格式（例如NVFP4、MXFP8）时，先离线反量化为高精度HF权重，再执行 `hf_to_dcp`；
训练后执行 `dcp_to_hf` 得到高精度HF权重，需要时再离线量化回原始格式：

```bash
python -m fsdp_training.checkpoint.offline_converter dequantize \
  --model_id minimax_m3_1_flash \
  --hf_dir /path/to/quantized_hf_model \
  --save_dir /path/to/bf16_hf_model

python -m fsdp_training.checkpoint.offline_converter quantize \
  --model_id minimax_m3_1_flash \
  --hf_dir /path/to/bf16_hf_output \
  --save_dir /path/to/quantized_hf_output \
  --origin_hf_dir /path/to/quantized_hf_model
```

`dequantize` 只反量化主权重，其余文件原样复制，仅删除 `config.json` 中的 `quantization_config`。
`quantize` 从 `--origin_hf_dir` 读取每个权重的量化格式、推理用的缩放因子和资产。
输出保持输入分片的文件名，索引按实际写出的权重重新生成。

新模型支持量化时，在其 `WeightTransformPipeline` 中实现 `dequantize` 和 `quantize`：
`dequantize(key, tensor)` 与 `hf_to_dcp` 相同，可以缓冲同组张量，组齐后返回 `(key, tensor)`，
未完成时返回 `None`；`quantize(key, tensor)` 与 `dcp_to_hf` 相同，返回一个或多个张量。
量化/反量化算子、量化键约定、量化布局读取和资产处理等公共实现见
`fsdp_training/checkpoint/quant_utils.py`。未实现这两个方法的模型执行对应命令时报 `NotImplementedError`。

### 参数说明

| 参数 | 说明 |
|------|------|
| `--model_id` | 权重转换 pipeline ID，例如 `qwen3_5_moe`；内置转换器按约定路径自动加载。 |
| `--hf_dir` | `hf_to_dcp`、`dequantize`、`quantize` 时为 HF 输入目录；`dcp_to_hf` 时为 HF 输出目录。 |
| `--dcp_dir` | `hf_to_dcp` 时为 DCP 输出目录；`dcp_to_hf` 时为 DCP 输入目录。这两个命令必填。 |
| `--save_dir` | `dequantize`、`quantize` 的 HF 输出目录，必填。 |
| `--origin_hf_dir` | `dcp_to_hf`：原始 HF 目录，提供 config、tokenizer 和分片布局，必填。`quantize`：原始量化 HF 目录，必填。 |
| `--to_bf16` | 仅 `dcp_to_hf`：导出的浮点权重转为 BF16，包括 `--keep_origin_mtp_weights` 回填的 MTP 权重。 |
| `--keep_origin_mtp_weights` | 仅 `dcp_to_hf`：DCP 中没有 MTP 专家权重时，从 `--origin_hf_dir` 回填原始 MTP 权重。 |
| `--lora_alpha` | 仅 `dcp_to_hf`：与训练配置一致的 LoRA alpha，需与 `--lora_rank` 成对传入，用于将 DCP 中的 LoRA adapter 合并进基座权重后再导出 HF。 |
| `--lora_rank` | 仅 `dcp_to_hf`：与训练配置一致的 LoRA rank，需与 `--lora_alpha` 成对传入。 |
| `--num_workers` | 并行处理的分片数，默认 `0`，表示逐个分片串行转换。用法与限制见下文。 |
| `--plugin` | 选择 pipeline 前需要导入的插件包。 |

`dcp_to_hf` 的 `--dcp_dir` 可以指向带 tracker 的 DCP 根目录，也可以指向
包含 `.metadata` 的具体 `iter_*` 或 `release` 目录。为避免混合新旧分片，
输出目录必须为空。

转换会按原始 `model.safetensors.index.json` 校验分片和权重：索引引用的分片缺失，
或 DCP 中缺少非 MTP 权重时，转换直接报错。DCP 中没有 MTP 权重时默认不导出 MTP，
并给出告警；加 `--keep_origin_mtp_weights` 可从 `--origin_hf_dir` 回填原始 MTP 权重
（开启 `--to_bf16` 时同样转为 BF16）。导出目录中的索引按实际写出的权重重新生成。

### LoRA 权重离线合并说明

若训练开启了 LoRA 并以 DCP 格式保存了 checkpoint，可在 `dcp_to_hf` 时成对传入
`--lora_alpha` 与 `--lora_rank`（与训练配置保持一致），转换工具会按
`W + (lora_alpha / lora_rank) * B @ A` 在 FP32 精度下将 adapter 合并进基座权重
并转回基座精度导出，结果与在线 `save_format: "hf"` 合并导出一致；不传则按原始
基座权重导出并忽略 adapter 键。

### `--num_workers` 的用法与限制

转换以 HF 分片（safetensors 文件）为单位进行：

- `--num_workers 0`（默认）：串行，一次只处理一个分片，内存占用最低。
- `--num_workers N`（N > 0）：用 N 个线程同时处理 N 个分片。

**内存**：每个分片会被完整加载到内存。`hf_to_dcp` 使用 `load_file` 读入整个
safetensors 分片；`dcp_to_hf` 读入该分片对应的全部 DCP 权重，写出时还会生成一份
序列化缓冲。实测串行时内存峰值约为分片大小的 3~4 倍（开启 `--to_bf16` 时偏高）。
并行时多个分片同时驻留内存，峰值随 N 增大，可按下式保守估算：

```text
峰值内存 ≈ max(N, 1) × 4 × 最大分片大小
```

例如分片大小为 5 GB、`--num_workers 4` 时，需要预留约 80 GB 内存。另外，开启
`--keep_origin_mtp_weights` 时，原始 MTP 权重会在整个转换过程中常驻内存。
内存不足时进程会被系统直接终止（OOM），且没有 Python 报错，此时请减小 `--num_workers`
或改为默认的 `0`。串行模式下仍需至少容纳单个分片的峰值，这是本工具的最低内存要求。

**加速效果有限**：多个线程共享同一个 `WeightTransformPipeline`，转换计算在锁内串行
执行，并行主要用于重叠分片的读写 I/O。在本地 SSD 上的小规模测试中提速不明显；
在共享存储等 I/O 较慢的环境中收益可能更大。

**建议**：一般保持默认值 `0`。确认内存充足、且存储 I/O 是瓶颈时，可设为 `2`~`4`，
并按上式确认内存余量。设置值超过分片数时不会带来额外收益。
