# Ulysses 上下文并行

## 背景与挑战

长文本和多模态样本会产生很长的 token 序列。即使使用 FSDP 分片模型参数，单张设备仍需处理一段完整序列的中间激活；序列增长也会增加注意力计算和显存压力。[DeepSpeed Ulysses](https://github.com/deepspeedai/DeepSpeed/tree/master/blogs/deepspeed-ulysses) 提出了按序列切分、按注意力头计算的长序列训练方案。Ulysses 上下文并行（Context Parallelism，CP）把同一个样本的序列分配到多个进程，使各进程只保存和处理自己的序列分片。

## 解决方案

FSDPTraining 通过 `parallel.ulysses_parallel_size` 开启 Ulysses。训练框架创建 CP 和 Ulysses 通信组，再由模型的 `configure_context_parallel()` 将通信组绑定到支持 CP 的模块。以当前 Qwen3.5 MoE 适配为例，文本全注意力层与视觉注意力层使用 Ulysses；线性注意力层使用模型的 CP 实现。Ulysses 可以与 FSDP 一起使用，FSDP 管理参数分片，CP 管理序列分片。

## 核心工作机制

1. **切分序列**：同一 CP 组的进程读取同一个样本。模型沿序列维切分输入和相关位置数据，每个进程保留一段局部序列。CP 组内不能按数据并行方式给各进程分配不同样本。
2. **计算注意力**：在 Ulysses 注意力层，第一次 All-to-All 将 Q、K、V 从“局部序列、全部注意力头”转换为“完整序列、部分注意力头”。各进程据此计算自己负责的注意力头；第二次 All-to-All 将输出转换回“局部序列、全部注意力头”。GQA 的 K/V 头在不能直接按组切分时，由实现按需扩展后再交换。
3. **计算 loss 与梯度**：语言模型 loss 使用完整标签进行一次 shift，再按 CP 分片对齐本地 logits。各进程的有效 token loss 汇总为全局 loss；反向传播按实现补偿 FSDP 对 CP 进程的梯度平均。开启 Chunk Loss 时，汇总发生在本地分块 loss 计算之后。

![Ulysses 将序列分片与注意力头分片通过两次 All-to-All 互相转换的示意图](../../figures/ulysses/ulysses.png)

图源：[DeepSpeed-Ulysses 官方文章](https://github.com/deepspeedai/DeepSpeed/blob/master/blogs/deepspeed-ulysses/README.md)（[原图文件](https://github.com/deepspeedai/DeepSpeed/blob/master/blogs/deepspeed-ulysses/media/image3.png)）。图中的 `N` 为完整序列长度，`d` 为隐藏维度，`P` 为 Ulysses 进程数；示意图以 `P=4` 展示。左侧每个进程持有约 `N/P` 的序列，中间每个进程计算完整序列的一部分注意力头，右侧恢复为局部序列输出。

例如，序列长度为 1024、`ulysses_parallel_size: 2` 时，每个进程主要处理 512 个 token 的局部序列；注意力交换后，每个进程计算完整 1024 token 序列上的一部分注意力头。实际分片长度会受 padding 和样本长度影响。

## 使用方法

### 配置

在 `examples/qwen3_5/qwen3_5_35B_config.yaml` 中设置以下字段。Qwen3.5 MoE 的 CP 适配可参考 FSDPTurbo 的 `fsdp_turbo/models/qwen/qwen3_5_moe/modeling_qwen3_5_moe.py` 中的 `configure_context_parallel()`；其他模型也需要实现该接口并适配相应算子后才能使用该入口。

```yaml
parallel:
  fully_shard_parallel_size: auto
  ulysses_parallel_size: 2
  expert_parallel_size: 1

model:
  model_id: qwen3_5_moe
  attn_implementation: flash_attention_2
```

Qwen3.5 MoE 开启 CP 时仍需设置 `model.attn_implementation: flash_attention_2`；`configure_context_parallel()` 会检查文本和视觉注意力实现。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `parallel.ulysses_parallel_size` | `1` | Ulysses 通信组大小；`1` 为关闭，`2` 表示每两个进程共同处理一个样本的序列。 |
| `parallel.fully_shard_parallel_size` | `auto` | FSDP 分片组大小；`auto` 在当前未启用 TP 的配置下取总进程数。该值必须不小于 CP 总规模，并能被 CP 总规模整除。 |
| `parallel.data_parallel_size` | 自动计算 | 纯 Ulysses 时为总进程数除以 `ulysses_parallel_size`；显式指定时须与计算值一致。 |
当前 CP 路径只支持 Ulysses；TP、Ring Attention 和 KV-AllGather CP 尚未适配。

## 使用案例及效果

以两进程的 Qwen3.5 MoE 图文训练为例，设置 `ulysses_parallel_size: 2`、`expert_parallel_size: 1`。一个样本的序列由两个进程共同处理；与 CP=1 相比，每个进程处理的局部序列约为一半，注意力计算通过 All-to-All 保持对完整序列的可见性。

测试采用的 Qwen3.5-35B-A3B 的配置，保留隐藏维 2048、16 个 Q 头、2 个 K/V 头、head dim 256，以 BF16 随机激活分别运行 8192 和 16384 token。

| 完整序列长度 | Ulysses CP | 每卡局部 token | 每卡分配峰值（MiB） | 相对同长度 CP=1 |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 1 | 8192 | 1092.6 | 基线 |
| 8192 | 2 | 4096 | 582.4 | 降低 46.7% |
| 16384 | 1 | 16384 | 2113.3 | 基线 |
| 16384 | 2 | 8192 | 1092.7 | 降低 48.3% |


## 参考资料

- [DeepSpeed-Ulysses 官方设计与实验结果](https://github.com/deepspeedai/DeepSpeed/blob/master/blogs/deepspeed-ulysses/README.md)
- [DeepSpeed-Ulysses 官方使用教程](https://www.deepspeed.ai/tutorials/ds-sequence/)
- [DeepSpeed-Ulysses 原始论文](https://arxiv.org/abs/2309.14509)
