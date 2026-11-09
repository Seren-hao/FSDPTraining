# ChunkLoss

## 背景与挑战

训练大词表或长序列模型时，`lm_head`将隐状态投影为形状为`[batch_size, seq_len, vocab_size]`的logits。由于词表大小通常远大于隐空间维度，完整物化logits会造成较高的显存峰值；序列越长、词表越大，显存压力越明显。动态长度场景下，大块张量的反复分配还可能加剧显存碎片。

## 解决方案

ChunkLoss将输出层的loss计算按token分块，依次完成每个块的输出投影、loss计算和对应梯度计算。每个块处理完后即可释放临时logits，再将各块的loss和梯度汇总。这样无需同时保留整个序列的完整logits，降低了输出层计算的显存峰值。

分块时保持token与标签的对应关系，并沿用完整输入的归一化方式，使训练目标保持一致。

CCE（Cut Cross-Entropy）进一步沿词表维度分块，通过在线softmax逐步累积交叉熵计算所需的统计量，避免同时物化完整词表宽度的logits，进一步降低显存占用。

## 使用方法

### 配置示例

在训练YAML的`features`段中开启ChunkLoss，设置损失类型、目标输出层和分块大小：

```yaml
features:
  loss_cfg:
    loss_type: default
  enable_chunk_loss: true
  chunkloss_plan:
    apply_module: lm_head
    impl_type: legacy
    chunk_size: 512 # 每个chunk中的token数量上限
```

如需使用CCE，将`impl_type`设为`cce`，并设置词表分块大小：

```yaml
features:
  loss_cfg:
    loss_type: default
  enable_chunk_loss: true
  chunkloss_plan:
    apply_module: lm_head
    impl_type: cce
    vocab_tile_size: 4096
    # 可选：限制每次处理的有效token数
    chunk_size: 1024
```

CCE中，`chunk_size`控制每次处理的有效token数量上限，省略或设为`null`时不做token分块，词表分块仍生效。`vocab_tile_size`独立控制词表分块大小，可根据显存和耗时调整。

### 参数详解

| 配置项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `loss_cfg.loss_type` | `raw` | 通用ChunkLoss路径使用`default`、`per_sample_loss`或`per_token_loss`，支持范围由所选实现决定。`raw`交给模型自行计算，训练引擎不会注入该损失回调；模型自带的raw分块实现须以其适配说明为准。 |
| `enable_chunk_loss` | `false` | 统一的ChunkLoss开关，`legacy`和`cce`都需要开启。 |
| `chunkloss_plan.apply_module` | `lm_head` | 应用ChunkLoss的模块名称，必须唯一匹配一个无bias的`torch.nn.Linear`模块。 |
| `chunkloss_plan.impl_type` | `legacy` | 损失实现，可选`legacy`或`cce`。`cce`仅支持`default`和`per_token_loss`。 |
| `chunkloss_plan.chunk_size` | `null` | 每块的总token上限，仅接受正整数或`null`。启用`legacy`时，`null`补为1024；CCE保留`null`，表示不做外层token分块。 |
| `chunkloss_plan.vocab_tile_size` | `4096` | `cce`的词表分块大小，必须为正整数，仅在`impl_type: cce`时生效。 |

关闭ChunkLoss时使用`enable_chunk_loss: false`并保留默认的`impl_type: legacy`，配置归一化会清空chunk size和vocab tile，训练走普通logits损失路径。`impl_type: cce`与关闭开关的组合会报错。

## 使用案例及效果

以大词表的Qwen3.5-35B-A3B微调为例，可在模型配置的`features`中设置`loss_type: default`、`enable_chunk_loss: true`，并将`chunk_size`设为`512`。训练时逐块计算logits和损失，降低完整logits带来的显存峰值，从而为更长序列或更大的micro-batch留出空间。
在8卡Ascend 950上，使用Qwen3.5-35B-A3B配置（文本模型10层、视觉模型27层）进行微调，序列截断长度为1024，micro-batch size为4，`chunk_size`为512。对比结果如下：

| 损失计算方式 | 平均单步耗时 | 单卡最大显存分配峰值 |
| :--- | :--- | :--- |
| 未开启ChunkLoss | 722.9 ms | 30.31 GiB |
| ChunkLoss（`legacy`） | 714.2 ms | 28.42 GiB |

表中统计第6至29步的平均耗时，以及8卡中整步显存分配峰值的最大值。实际收益取决于训练配置和数据。
