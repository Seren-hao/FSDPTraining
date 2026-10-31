# Async Activation Offload（异步激活卸载）

## 背景与挑战

随着模型参数规模和序列长度增长，训练过程中由 autograd 保存的激活值会占用大量设备显存。常见的显存优化手段存在以下限制：

- **激活重计算**：前向丢弃激活，反向重新计算，以额外计算换取显存，可能显著增加训练耗时。
- **序列并行**：将序列切分到多个设备以降低单卡激活占用，但会引入跨设备通信，通信耗时不一定能被计算掩盖。
- **同步激活卸载**：将激活搬到 host 可以节省显存，但如果 D2H/H2D 拷贝与计算串行执行，传输延迟会直接拉长训练 step。

Async Activation Offload 通过异步换出、按需换入和提前预取，在降低激活显存的同时减少拷贝对关键路径的影响。

## 解决方案

- **显存优化**：前向过程中将符合条件的激活从 device 侧异步拷贝到 host 侧锁页内存，拷贝完成后释放原激活的设备存储。
- **异步执行**：使用独立 swap 流执行 D2H/H2D 拷贝，并通过 event 与计算流建立顺序，使拷贝与计算重叠。
- **反向预取**：反向使用当前块的激活时，提前发起后续所需块激活的 H2D 拷贝，降低等待取回数据的概率。
- **按块管理**：按匹配模块划分激活的生命周期，以块编号和张量序号管理换出、取回及预取。

> 本文描述 `activation_offload_plan.impl: legacy` 的自管理实现。基于统一 [Swap Core](swap_core.md) 的实现参见 [Act Stash](act_stash.md)。

## 核心工作机制

1. 特性包装 `apply_modules` 匹配模块的 `forward`，并在模块内启用 `saved_tensors_hooks`。
2. 前向保存激活时，实现为基础过滤后的张量分配 host 锁页缓冲，在 swap 流上异步发起 D2H 拷贝；进入后续块时等待前一块的 D2H 完成，再释放相应设备存储。
3. 反向取回激活时恢复设备存储并发起 H2D 拷贝，计算流通过 event 等待数据就绪，随后按预取规则加载前序块的激活。
4. 匹配列表中的最后一个卸载块紧邻反向起点，其实现直接保留激活，避免一次收益有限的 D2H/H2D 往返。

当前 YAML 接线的换出范围是与模块第一个位置参数 `hidden_states` 具有相同 `data_ptr` 的保存张量。模型参数及其视图、空 storage 张量会被过滤。

## 使用方法

在训练 YAML 的 `features` 段开启激活卸载，并将 `impl` 设为 `legacy`：

```yaml
features:
  enable_activation_offload: true
  activation_offload_plan:
    impl: legacy
    apply_modules:
      - model.visual.blocks.{*}
      - model.language_model.layers.{*}
```

`apply_modules` 支持模块名 pattern；`{*}` 可匹配层级中的各个模块实例。条目顺序应与模型前向执行顺序一致，以正确建立块编号和预取关系。

### 参数详解

| 配置项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `enable_activation_offload` | bool | `false` | 激活卸载总开关。 |
| `activation_offload_plan.impl` | str | `"legacy"` | 卸载实现。`legacy` 为本文所述逐层 `hidden_states` 卸载；`stash` 为基于共享 SwapCache 的 [Act Stash](act_stash.md)。 |
| `activation_offload_plan.apply_modules` | List[str] / null | `null` | 应用卸载的模块 pattern 列表，必须显式配置。匹配顺序同时决定块编号及预取关系。 |

完整的 Qwen3.5 配置可参考 [qwen3_5_35B_config.yaml](../../../../examples/qwen3_5/qwen3_5_35B_config.yaml)。

## 使用案例及效果

- **多模态模型长序列**：self-attention 计算量随序列长度呈平方增长，可将 self-attention 前向激活换出，并在重计算时跳过该算子的重算，以降低重算耗时。
- **FSDP2 短序列**：短序列下计算可能无法掩盖参数聚合等通信开销。卸载重计算入口激活后，可利用释放的显存增大 micro-batch size 或序列长度，提高计算占比。

实际收益需结合模型结构、序列长度、卸载量、host 链路带宽和计算掩盖能力，在目标场景中实测评估。

## 注意事项

- **激活覆盖范围**：legacy 接线仅处理与 `hidden_states` 匹配的保存张量；checkpoint 边界输入及更广泛的 autograd 保存张量可通过 Act Stash 覆盖。
- **评估传输开销**：host 锁页内存和 D2H/H2D 带宽是额外资源约束。计算耗时无法掩盖拷贝时，端到端性能可能下降。
- **两种卸载实现二选一**：`legacy` 与 `stash` 由 `activation_offload_plan.impl` 互斥选择。Act Stash 支持统一容量管理、驱逐和链式预取；legacy 不使用 `swap_plan`。
- **与跳过重算功能配合**：Qwen3.5 的 `skip_flash_attn_recompute`、`skip_gdn_recompute` 使用 legacy 卸载协议，应与 `impl: legacy` 配套；选择 Act Stash 或 Op Replay 时按对应文档关闭这些开关。
