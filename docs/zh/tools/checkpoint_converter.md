# FSDPTraining 权重

## 离线权重转换

FSDPTraining 可复用在线加载使用的 `WeightTransformPipeline`，独立完成
Hugging Face safetensors 与 DCP checkpoint 的双向转换。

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

### 参数说明

| 参数 | 说明 |
|------|------|
| `--model_id` | 已注册的权重转换 pipeline ID，例如 `qwen3_5_moe`。 |
| `--hf_dir` | `hf_to_dcp` 时为 HF 输入目录；`dcp_to_hf` 时为 HF 输出目录。 |
| `--dcp_dir` | `hf_to_dcp` 时为 DCP 输出目录；`dcp_to_hf` 时为 DCP 输入目录。 |
| `--origin_hf_dir` | 原始 HF 目录，提供 config、tokenizer 和分片布局，`dcp_to_hf` 必填。 |
| `--to_bf16` | 仅 `dcp_to_hf`：导出的浮点权重转为 BF16，包括 `--keep_origin_mtp_weights` 回填的 MTP 权重。 |
| `--keep_origin_mtp_weights` | 仅 `dcp_to_hf`：DCP 中没有 MTP 专家权重时，从 `--origin_hf_dir` 回填原始 MTP 权重。 |
| `--num_workers` | 并行处理的分片数，默认 `0`，表示逐个分片串行转换。用法与限制见下文。 |
| `--plugin` | 选择 pipeline 前需要导入的插件包。 |

`dcp_to_hf` 的 `--dcp_dir` 可以指向带 tracker 的 DCP 根目录，也可以指向
包含 `.metadata` 的具体 `iter_*` 或 `release` 目录。为避免混合新旧分片，
输出目录必须为空。

转换会按原始 `model.safetensors.index.json` 校验分片和权重：索引引用的分片缺失，
或 DCP 中缺少非 MTP 权重时，转换直接报错。DCP 中没有 MTP 权重时默认不导出 MTP，
并给出告警；加 `--keep_origin_mtp_weights` 可从 `--origin_hf_dir` 回填原始 MTP 权重
（开启 `--to_bf16` 时同样转为 BF16）。导出目录中的索引按实际写出的权重重新生成。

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
