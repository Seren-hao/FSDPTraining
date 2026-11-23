# FSDPTraining 原生推理

FSDPTraining 提供原生推理入口 `fsdp_training.tasks.inference.inference_runner`。它复用训练使用的 ModelHub、ParallelApplier，以及 HF/DCP checkpointer，支持分布式推理，并把结果保存为 JSON。

推理加载的是 HF（或 DCP）格式权重，权重可以是原始 HF 权重，也可以是 LoRA 合并后的权重（见 [LoRA 微调](lora_finetune.md)）。

## 支持模型

| 模型 | `inference.adapter` | 支持的输入 |
| :--- | :--- | :--- |
| Qwen3.5 | `qwen3_5_moe` | text、image、video |

## 配置说明

推理 yaml 包含 `parallel`、`model`、`features` 和 `inference` 四部分。下面给出
Qwen3.5 的最小配置，保存为独立的 `inference.yaml` 后即可用于启动推理：

```yaml
parallel:
  fully_shard_parallel_size: auto
  fsdp_plan:
    apply_modules:
      - model.language_model.embed_tokens
      - model.language_model
      - model.language_model.layers.{*}
      - model.language_model.layers.{*}.linear_attn
      - model.language_model.layers.{*}.mlp.experts
      - lm_head
      - mtp
    param_dtype: bf16
    reduce_dtype: fp32
  ulysses_parallel_size: 1
  expert_parallel_size: 1

model:
  model_id: qwen3_5_moe
  model_name_or_path: /path/to/Qwen3.5-35B-A3B
  attn_implementation: flash_attention_2
  gdn_implementation: ascendc
  causal_conv1d_implementation: ascendc
  use_grouped_expert_matmul: true

features:
  recompute: false
  enable_activation_offload: false
  enable_chunk_mbs: false

inference:
  load: /path/to/Qwen3.5-35B-A3B
  load_format: hf
  load_strict: true
  load_rank0_and_broadcast: false
  init_model_with_meta_device: true
  plugin:
    - fsdp_training/models/qwen3_5_moe
  adapter: qwen3_5_moe
  processor_path: /path/to/Qwen3.5-35B-A3B
  enable_thinking: false
  data_path: /path/to/infer.json
  output_path: ./output/qwen3_5_35b_inference.json
  generation:
    max_new_tokens: 64
    do_sample: false
    repetition_penalty: 1.0
    use_cache: true
```

> **分布式推理约束**
>
> 视觉塔必须保持复制，不要将 `model.visual` 或
> `model.visual.blocks.{*}` 加入 `parallel.fsdp_plan.apply_modules`。
> 分布式推理会把不同样本分给不同 rank。若一个 rank 处理纯文本并跳过视觉塔，
> 另一个 rank 处理图片或视频并进入被 FSDP 分片的视觉塔，各 rank 的
> collective 顺序和参数尺寸会不一致，最终触发 HCCL 通信错误。
>
> 当前推理入口会在检测到“文本与图片/视频混合输入 + 视觉塔 FSDP 分片”时
> 直接拒绝启动。若确实需要分片视觉塔，应只使用同一视觉模态的输入。

`inference` 部分的参数如下：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `load` | `null` | 权重路径 |
| `load_format` | `hf` | 权重格式，可选 `auto`、`hf`、`dcp` |
| `load_strict` | `true` | 是否严格匹配权重 key |
| `load_rank0_and_broadcast` | `false` | 是否只由 rank0 读取权重再广播 |
| `init_model_with_meta_device` | `true` | 是否用 meta device 初始化模型 |
| `plugin` | `[]` | 需要导入的模型插件，例如 `fsdp_training/models/qwen3_5_moe` |
| `adapter` | `qwen3_5` | 推理适配器 |
| `processor_path` | `null` | processor 路径，为空时使用 `model.model_name_or_path` |
| `enable_thinking` | `false` | 是否开启思考模式 |
| `data_path` | `null` | 输入 JSON 文件路径 |
| `output_path` | `null` | 结果 JSON 的保存路径 |
| `seed` | `42` | 随机种子 |
| `generation.max_new_tokens` | `512` | 最大生成长度 |
| `generation.do_sample` | `false` | 是否采样。为 `true` 时 `temperature`、`top_p`、`top_k` 才生效 |
| `generation.repetition_penalty` | `1.0` | 重复惩罚 |
| `generation.use_cache` | `true` | 是否使用 KV cache |

## 路径说明

- 模块入口使用 Python 包路径 `fsdp_training.tasks.inference.inference_runner`。请在仓库根目录执行，或先通过 `pip install -e .` 安装本包。
- `model.model_name_or_path`、`inference.load`、`inference.processor_path`、`inference.data_path` 和 `inference.output_path` 都可以使用绝对路径。使用相对路径时，路径按**启动命令的当前工作目录**解析，不按 YAML 文件所在目录解析。
- 输入 JSON 中 `image` 和 `video` 的相对路径同样按**启动命令的当前工作目录**解析。
- `inference.plugin` 是 Python 模块路径，不是文件路径。`fsdp_training/models/qwen3_5_moe` 会被转换为 `fsdp_training.models.qwen3_5_moe` 后导入。

## 启动推理

```shell
source /usr/local/Ascend/cann/set_env.sh

torchrun --nproc_per_node 8 --master_port 6001 \
  -m fsdp_training.tasks.inference.inference_runner \
  /path/to/inference.yaml \
  "model.model_name_or_path=/path/to/hf_weights" \
  "inference.load=/path/to/hf_weights" \
  "inference.processor_path=/path/to/hf_weights" \
  "inference.data_path=/path/to/infer.json" \
  "inference.output_path=./output/qwen3_5_35b_inference.json"
```

命令行参数使用 `a.b.c=value` 的形式，优先级高于 yaml。

## 输入数据格式

输入文件是一个 JSON 列表，每个元素是一个样本。支持两种写法。

使用 `text`，可选 `image` 和 `video`（字符串或字符串列表）：

```json
[
  {
    "text": "请用一句话介绍你自己。"
  }
]
```

使用 `messages` 直接传入消息列表，`type` 可以是 `text`、`image`、`video`：

```json
[
  {
    "messages": [
      {"type": "image", "value": "/path/to/image.jpg"},
      {"type": "text", "value": "请描述图片。"}
    ]
  }
]
```

## 输出

rank0 把结果写入 `inference.output_path`。输出是 JSON 列表，每个元素包含：

| 字段 | 说明 |
| :--- | :--- |
| `input` | 原始输入样本 |
| `output_text` | 生成的文本 |
| `input_token_count` | 输入 token 数 |
| `output_token_count` | 生成的 token 数 |
| `inference_duration` | 该样本的推理耗时，单位秒 |
| `global_index` | 样本在输入文件中的序号，从 0 开始 |
