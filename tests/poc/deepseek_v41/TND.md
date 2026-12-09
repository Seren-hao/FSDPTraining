# DeepSeek-V4.1 packed-TND训练

packed-TND把文档组成一条pack，文档之间不互相注意，再交给上下文并行（CP）按压缩比对齐切分。纯文本在数据集工厂离线打包；图文在collator中展开图像token后打包，两者共用`neat_packing`入口。

1M配置`config_1m_16p_A5_bf16.yaml`为**减参减层验证用例，仅使用双机16卡A5**。

## 开关

| FSDPTraining配置 | 含义 |
|---|---|
| `basic_parameters.neat_packing: true` | 纯文本离线打包；声明`attr.images`的图文记录交给Turbo collator打包 |
| `model.neat_packing: true` | 建模时启用packed-TND的注意力类；必须与上一项同时打开 |
| `basic_parameters.cutoff_len` | 单个pack的token预算，不得超过模型config的`max_seq_len`（默认4096） |
| `model.tnd_exchange_style` | `full_prefix`为默认值；1M示例使用`halo_prefix`，缩小raw KV通信范围 |

纯文本工厂用`deepseek_v41`模板编码对话，每篇补齐到压缩比LCM后贪心装箱，产出`cu_seqlens`；collator将其转成`{"sfa_layout": "TND", "actual_seq_len": ...}`。图文保留`messages/images`，由Turbo processor展开图像token，collator对齐各文档、调整图像位置并生成边界。普通图文记录是一条单文档pack；多文档使用`{"documents": [{"messages": [...], "images": [...]}, ...]}`，不在不同记录间自动装箱。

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
  ops_sparse_flash_mla: ascendc  # TND attention backend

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

- **数据**：支持纯文本、图文；图文须声明`attr.images`，视频和音频暂不支持；
- **开关**：`model.neat_packing`与`basic_parameters.neat_packing`必须同时为真；不再使用`model.sfa_layout`选择训练路径；
- **长度上限**：`cutoff_len`不得超过模型config的`max_seq_len`（键名即`ModelArgs`字段名，缺省4096），否则pack的位置会超出RoPE预计算的频率表；
- **长度**：每篇文档的长度必须是所有生效压缩比的公倍数；纯文本由工厂补齐，图文由collator补齐；
- **batch**：`training.micro_batch_size`必须为1，否则collator会报错；
- **损失**：`features.loss_cfg.loss_type`使用`raw`；可开启`enable_chunk_loss`，使用`model.head`和`legacy`实现，按全局有效目标数归一化并屏蔽跨文档目标；
- **重计算**：可开启整层重计算，设置`flatten_inputs: true`，同层不要同时配置整层和FFN的嵌套重计算；
- **CP**：`ulysses_parallel_size`、`ring_attention_size`和`tensor_parallel_size`必须为1，序列切分走`kvallgather_parallel_size`。

## 常见启动错误

| 现象 | 处理 |
|---|---|
| `TND sequence lengths must be divisible by every active compression ratio` | 工厂没有读到模型配置的`compress_ratios`，检查`preprocess_parameters.model_name_or_path`指向的`config.json` |
| `packed TND requires training.micro_batch_size=1` | 一个micro batch放了多条pack，改为1，用梯度累积扩大batch |
| `packed TND does not support video/audio columns` | 移除不受支持的视频或音频输入；图文须声明`attr.images` |
| loss口径异常（未报错） | 检查`loss_type: raw`、标签屏蔽和重计算配置；纯文本SFT与图文路径的监督范围不同 |
