# chunk_mbs

Chunk MBS（微批次切分）将指定模块的forward沿batch维切分为更小的微批次逐段执行，输出再拼接回原形状，降低单个模块前向/反向的显存峰值。微批次切分的背景与挑战、解决方案、核心工作机制详见[FSDPTurbo微批次切分](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docs/zh/features/chunk_batch.md)。

## 使用方法

### 配置示例

在`config.yaml`的`features`段开启：

```yaml
features:
  enable_chunk_mbs: true
  chunkmbs_plan:
    chunk_mbs: 1
    apply_modules:
      - model.layers.{*}
    batch_dim: 0
    chunk_arg_indexes: [0]
    chunk_kwarg_names: ["hidden_states", "attention_mask"]
```

### 参数详解

| 参数 | 默认值 | 说明 |
|---|---|---|
| `features.enable_chunk_mbs` | `false` | 微批次切分总开关 |
| `chunkmbs_plan.chunk_mbs` | `1` | 切分后的微批次大小，即每个微批次的batch size，必须为正数；切分份数为`ceil(完整batch大小 / chunk_mbs)` |
| `chunkmbs_plan.apply_modules` | `None` | 应用切分的模块列表，支持`model.layers.{*}`通配符，开启时不能为空 |
| `chunkmbs_plan.batch_dim` | `0` | 表示batch的张量维度，HuggingFace decoder层通常为`0` |
| `chunkmbs_plan.chunk_arg_indexes` | `[0]` | 需按batch切分的位置参数下标列表 |
| `chunkmbs_plan.chunk_kwarg_names` | `[]` | 需按batch切分的关键字参数名列表 |

开启`enable_chunk_mbs`时启动配置校验（见`fsdp_training/params/feature_args.py`）：

- 必须指定`chunk_arg_indexes`或`chunk_kwarg_names`至少其一，否则报配置校验错误；
- `apply_modules`不能为空、`chunk_mbs`必须为正数；
- 若`apply_modules`未匹配到任何模块，启动时报`RuntimeError`。

## 使用案例及效果

以`examples/qwen3_5/qwen3_5_35B_config.yaml`为例，该训练配置同时开启了重计算、激活值offload、chunk loss与微批次切分：

```yaml
features:
  enable_chunk_mbs: true
  chunkmbs_plan:
    apply_modules:
      - model.language_model.layers.{*}
    chunk_mbs: 2 # 这个表示的是chunk之后的micro batchsize
    batch_dim: 0
    chunk_arg_indexes: [0]
    chunk_kwarg_names: ["position_embeddings", "position_ids", "rope_deltas", "attention_mask"]
```

配合`training.micro_batch_size: 4`使用时，每个decoder层的forward被切为2次、每次以batch=2的输入执行。效果：

- 与batch size成正比的单层激活/临时workspace峰值约降为原来的一半（batch 4 → 2），在显存受限的硬件上为加大`micro_batch_size`或序列长度腾出空间；
- 位于包装最外层，切分后的每个微批次独立经过chunk layer、重计算与激活值offload，各特性显存收益叠加；
- 代价是每层forward执行次数增多，吞吐有一定下降，`chunk_mbs`越小显存越省、耗时越高，需在显存与性能之间权衡选取。

## 注意事项

- **与上下文并行（CP）不兼容，不能同时开启**，当前实现不支持二者组合使用。
- **切分参数需覆盖所有带batch维的输入**：`chunk_arg_indexes`与`chunk_kwarg_names`必须包含forward入参中所有携带batch维的tensor（如`hidden_states`与`attention_mask`需一致切分），否则会产生batch 1 vs mask 4之类的形状不匹配错误。
- **匹配模块需存在**：`apply_modules`中的pattern未命中任何模块时，启动阶段直接报`RuntimeError`，可先用模型结构确认模块命名（如qwen3_5为`model.language_model.layers.{*}`）。
