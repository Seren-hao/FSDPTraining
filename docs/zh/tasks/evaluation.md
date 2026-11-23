# 评测框架

FSDPTraining 提供评测入口 `fsdp_training.tasks.evaluation.evaluation_runner`。它复用[原生推理](inference.md)完成模型构建、FSDP2 分片、权重加载和文本生成，再把逐条生成结果交给评测器打分，输出预测文件和评测指标。

评测框架由三部分组成：

- **评测数据集**（`fsdp_training/tasks/evaluation/eval_datasets/`）：把原始评测数据转换为推理样本，同时提供打分所需标注；
- **原生推理框架**（`fsdp_training/tasks/inference/`）：分布式生成模型回答，样本按 rank 分片并行推理；
- **评测器**（`fsdp_training/tasks/evaluation/eval_impl/`）：接收每条预测，累计得分并计算最终指标。

## 支持评测任务

| 评测数据集 | `evaluation.dataset_type` | 评测指标 | 说明 |
| :--- | :--- | :--- | :--- |
| VQA v2.0 验证集 | `vqa2_val` | `overall`、`answer_type`、`question_type` | 按 VQA v2.0 官方计分规则统计准确率，并分别按答案类型和问题类型汇总 |

## 数据集准备

从 VQA 数据集网站 [VQA v2.0](https://visualqa.org/download.html) 下载验证集的问题、标注和 COCO 2014 验证集图片，整理成以下目录：

```text
data/vqa2_val/
├── v2_OpenEnded_mscoco_val2014_questions.json
├── v2_mscoco_val2014_annotations.json
└── val2014/
    ├── COCO_val2014_000000000042.jpg
    ├── COCO_val2014_000000000073.jpg
    └── ...
```

内置 `VQA2ValDataset` 会读取问题和标注文件，根据 `image_id` 在 `val2014` 中构造图片路径，并在问题后追加以下回答约束：

```text
Answer the question using a single word or phrase.
```

## 配置说明

评测 yaml 复用推理的四段配置 `parallel`、`model`、`features`、`inference`，并额外增加 `evaluation` 段。下面是 Qwen3.5 在 VQA v2.0 验证集上的最小评测配置：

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
  init_model_with_meta_device: true
  plugin:
    - fsdp_training/models/qwen3_5_moe
  adapter: qwen3_5_moe
  processor_path: /path/to/Qwen3.5-35B-A3B
  enable_thinking: false
  generation:
    max_new_tokens: 32
    do_sample: false
    repetition_penalty: 1.0
    use_cache: true

evaluation:
  dataset_type: vqa2_val
  dataset_path: ./data/vqa2_val
  max_samples: null
  result_output_path: ./evaluation_outputs
```

与原生推理相同，**不要**将 `model.visual` 或 `model.visual.blocks.{*}` 加入 `parallel.fsdp_plan.apply_modules`，约束详见[原生推理文档](inference.md)。

`evaluation` 部分的参数如下：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `dataset_type` | `vqa2_val` | 评测任务注册名，须同时在 `eval_dataset_dict` 和 `eval_impl_dict` 中注册 |
| `dataset_path` | 无（必填） | 评测数据集的根目录或数据文件路径 |
| `max_samples` | `null` | 最多参与评测的样本数，`null` 表示全量；调试时可设置较小值 |
| `result_output_path` | `./evaluation_outputs` | 预测结果和评测指标的保存目录 |

## 路径说明

- 模块入口使用 Python 包路径 `fsdp_training.tasks.evaluation.evaluation_runner`。请在仓库根目录执行，或先通过 `pip install -e .` 安装本包。
- `evaluation.dataset_path`、`evaluation.result_output_path` 以及 `inference` 段的路径参数都支持绝对路径。使用相对路径时，路径按**启动命令的当前工作目录**解析，不按 YAML 文件所在目录解析。
- `evaluation.dataset_path` 指向 VQA 数据根目录，目录内需要包含 `val2014/`、问题文件和标注文件。

## 启动评测

```shell
source /usr/local/Ascend/cann/set_env.sh

torchrun --nproc_per_node 8 --master_port 6001 \
  -m fsdp_training.tasks.evaluation.evaluation_runner \
  /path/to/evaluation.yaml \
  "model.model_name_or_path=/path/to/hf_weights" \
  "inference.load=/path/to/hf_weights" \
  "inference.processor_path=/path/to/hf_weights" \
  "evaluation.dataset_path=/path/to/vqa2_val"
```

命令行参数使用 `a.b.c=value` 的形式，优先级高于 yaml。评测样本按 rank 分片，所有 rank 完成推理后，由 rank 0 汇总预测并计算指标。

## 输出

评测完成后，在 `evaluation.result_output_path` 目录生成两个结果文件：

```text
evaluation_outputs/
├── <adapter>_<dataset_type>_predictions.json
└── <adapter>_<dataset_type>_metrics.json
```

预测文件保存 `question_id` 与模型答案；指标文件包含 `overall`、`answer_type`、`question_type` 三部分准确率，控制台同时打印指标和文件路径。

## VQA v2.0 计分规则

VQA v2.0 每个问题有 10 个人工标注答案，采用官方的 soft accuracy 而不是简单的对错判断：

1. 先把模型答案和标注答案统一归一化（转小写、去标点、去冠词、数字与缩写映射等）；
2. 对第 `i` 个标注，统计**其余 9 个标注**中与模型答案相同的个数 `c_i`，该位置得 `min(1, c_i / 3)`；
3. 该题得分为 10 个位置的平均值，全部题目得分再取平均并乘以 100 即为准确率。

直观地说：模型答案获得 3 个及以上标注认同即得满分，只被少数标注认同只能得到部分分。因此指标通常是小数，而不是整数问答数。

## 新增评测任务

1. 在 `fsdp_training/tasks/evaluation/eval_datasets/` 新增数据集类：接收 `dataset_path` 和 `max_samples`，实现 `__len__` 和 `__getitem__`，每个样本返回推理输入（`text`，可选 `image`、`video` 或 `messages`）以及评测器所需的标注字段；
2. 在 `fsdp_training/tasks/evaluation/eval_impl/` 新增评测器，继承 `BaseEvaluator` 并实现 `update`（收集单条预测并更新状态）和 `finalize`（计算指标、保存结果并返回指标字典）；
3. 在两个目录的 `__init__.py` 中分别把类注册进 `eval_dataset_dict` 和 `eval_impl_dict`，并使用同一个 key；
4. 将配置中的 `evaluation.dataset_type` 设置为该 key。

## 注意事项

本评测流程仅适用于模型训练阶段的效果验证与结果比对，逐条生成未针对线上部署场景做性能优化。若有部署性能需求，请使用专业推理加速库。
