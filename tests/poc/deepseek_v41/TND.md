# DeepSeek-V4.1 packed-TND训练

packed-TND把多条文档在离线阶段拼成一条pack，文档之间不互相注意，再交给上下文并行（CP）按压缩比对齐切分。它对应Megatron/MindSpeed的`--pack` + `--neat-pack`；当前支持纯文本数据，图文批次仍走BSND。

## 开关

| FSDPTraining配置 | 含义 |
|---|---|
| `basic_parameters.neat_packing: true` | 打包且不跨文档注意；数据集工厂据此开启离线打包 |
| `model.neat_packing: true` | 建模时启用packed-TND的注意力类；必须与上一项同时打开 |
| `basic_parameters.cutoff_len` | 单个pack的token预算，不得超过模型config的`max_seq_len`（默认4096） |

数据集工厂（`data/datasets/deepseek_v41`）用内置的`deepseek_v41`模板把对话渲染成token，每篇补齐到模型压缩比的lcm后贪心装箱，产出`cu_seqlens`；collator把`cu_seqlens`转成`{"sfa_layout": "TND", "actual_seq_len": ...}`，不再做BSND的padding。图片暂不支持：配置了`images`/`videos`/`audios`列会直接报错。

## 最小配置

除下列必需项外，其余沿用同目录`deepseek_v41_tnd_config.yaml`；其中两个`model_name_or_path`与`dataset`是占位路径，运行前替换。数据为带`messages`的纯文本jsonl，`preprocess_parameters.model_name_or_path`指向的目录必须带`config.json`（工厂从它的`compress_ratios`算压缩比lcm）。

```yaml
data:
  dataset_param:
    dataset_type: deepseek_v41
    preprocess_parameters:
      model_name_or_path: /path/to/DeepSeek-V4.1-Flash
    basic_parameters:
      dataset: /path/to/text_sft.jsonl
      cutoff_len: 4096           # 不得超过模型config的max_seq_len
      neat_packing: true         # 开启离线打包

parallel:
  kvallgather_parallel_size: 2   # 1 = 零切分参照臂；2 = 两路序列切分
  ulysses_parallel_size: 1
  expert_parallel_size: 8

model:
  neat_packing: true             # 与basic_parameters.neat_packing同时打开
  use_sparse_flash_attn: true    # TND的硬前提

features:
  loss_cfg:
    loss_type: raw               # TND在整条流上做全局移位与归一
  enable_chunk_loss: false
  recompute: false

training:
  micro_batch_size: 1            # 一条pack就是一个micro batch
  plugin:
    - fsdp_training/models/deepseek_v41
    - fsdp_training/data/datasets/deepseek_v41
```

## 启动时发生了什么

1. 数据集工厂读取jsonl并归一化消息，用`deepseek_v41`模板编码成prompt/answer；
2. 从模型`config.json`的`compress_ratios`（顶层或`text_config`下）算出压缩比lcm，把每篇文档补齐到lcm的整数倍，再按`cutoff_len`贪心装箱，产出`cu_seqlens`；
3. collator看到`cu_seqlens`就把该行转成`{"sfa_layout": "TND", "actual_seq_len": ...}`，不padding、不渲染；
4. 模型在整条pack上做移位与归一化loss；`model.neat_packing`同时给模型注册了一个前向前置钩子，`kvallgather_parallel_size > 1`时由TND runtime按lcm单元把整条pack切成当前rank的片段，引擎照旧只做`model(**batch)`。

## 必须满足的约束

- **数据**：纯文本；带媒体列的配置会被拒绝；
- **开关**：`model.neat_packing`与`basic_parameters.neat_packing`必须同时为真，二者一致才能同时得到CP注意力类和离线打包；
- **长度上限**：`cutoff_len`不得超过模型config的`max_seq_len`（键名即`ModelArgs`字段名，缺省4096），否则pack的位置会超出RoPE预计算的频率表；
- **长度**：每篇文档的长度必须是所有生效压缩比的公倍数（由工厂补齐，模型侧还会再校验一次，不满足直接报错）；
- **batch**：`training.micro_batch_size`必须为1，否则collator会报错；
- **损失**：`features.loss_cfg.loss_type`必须为`raw`，且`enable_chunk_loss=false`——TND的loss在整条pack上做移位与归一，分块头按本地块归一，两者口径不同；
- **重计算**：`features.recompute=false`——注意力重放会读到后续源层覆盖后的KV运行态；
- **CP**：`ulysses_parallel_size`与`kcp_parallel_size`必须为1，序列切分只走`kvallgather_parallel_size`。

## 常见启动错误

| 现象 | 处理 |
|---|---|
| `TND sequence lengths must be divisible by every active compression ratio` | 工厂没有读到模型配置的`compress_ratios`，检查`preprocess_parameters.model_name_or_path`指向的`config.json` |
| `packed TND requires training.micro_batch_size=1` | 一个micro batch放了多条pack，改为1，用梯度累积扩大batch |
| `packed TND currently supports text-only data` | 数据带图片/视频/音频，暂不支持，改用纯文本或去掉`neat_packing` |
| loss 口径异常（未报错） | 检查`loss_type`是否为`raw`、是否开了`enable_chunk_loss`或`recompute` |
