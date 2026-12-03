# Swap Core（张量交换底座）

## 背景与挑战

重计算、激活卸载和算子重放等显存优化特性，都需要在设备 HBM 与 host DDR 之间搬移张量。如果各特性分别管理拷贝流、host 缓冲和预取逻辑，会带来以下问题：

- 各特性的设备与 host 资源占用互相不可见，难以统一限制容量。
- 锁页内存反复申请和释放，额外开销较大。
- 驱逐、预取和迭代清理逻辑重复实现，行为不一致。
- 多特性组合时无法共享容量预算和拷贝资源。

Swap Core 将换入换出的物理机制统一到底座，各特性只需决定“换什么、何时取回”。

## 解决方案

Swap Core 由以下部分组成：

- **SwapManager**：持有唯一共享的 SwapCache，统一创建 swap 流、host arena 和容量预算；训练主循环在每个 step 结束时驱动清理和预取图学习。
- **SwapCache / SwapHandle**：通过 `put` 注册张量并获得 handle，通过 `pop` 凭 handle 取回；支持异步 D2H/H2D、容量驱逐和链式预取。
- **SlabArena**：管理 host 锁页内存，支持 slab 池化复用和逐张量按需分配。

Act Stash 和 Op Replay 是 Swap Core 的租户，共享同一份 `swap_plan` 配置和 SwapCache 实例：

- [Act Stash](act_stash.md)：换出 autograd 保存的激活，反向时取回。
- [Op Replay](op_replay.md)：换出白名单算子的前向输出，重计算时取回并跳过实际算子。

## 核心工作机制

1. **注册与换出**：租户调用 `put(tensor)` 获得 handle。缓存根据软上限和硬上限决定是否发起异步 D2H；软上限为 `capacity_mb × keep_rate`，硬上限为 `capacity_mb`。
2. **取回与预取**：租户调用 `pop(handle)` 取回张量。仍在设备上的数据可直接使用，已换出的数据通过 H2D 回读；开启预取后，SwapCache 根据首个 step 学习的 pop 顺序提前取回后续张量。
3. **容量驱逐**：需要释放设备空间时，按 `fifo` 或 `belady` 选择驱逐对象。D2H 完成前源张量仍占设备空间，容量预算也用于约束在途拷贝和预取。
4. **迭代清理**：仓库训练主循环在每个 step 结束时自动清理本步句柄和资源、归档统计并推进转移图学习。

`swap_plan` 在至少一个租户启用后生效，显存与性能收益由租户的具体策略产生。

## 使用方法

以下以 Act Stash 为例配置共享资源；Op Replay 使用同一段 `swap_plan`：

```yaml
features:
  enable_activation_offload: true
  activation_offload_plan:
    impl: stash
    apply_modules:
      - model.language_model.layers.{*}
  swap_plan:
    capacity_mb: 1024
    keep_rate: 0.0
    enable_prefetch: true
    cpu_arena_slab_size_mb: 2048
    cpu_arena_pool_policy: standard
    pin_memory: true
    eviction_policy: fifo
```

### 参数详解

| 配置项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `swap_plan.capacity_mb` | float | `1024.0` | 全部租户共享的设备缓存容量预算，单位 MiB。`<0` 不做容量管理、不换出；`=0` 每次 put 都驱逐并等待完成，无异步重叠；`>0` 启用异步容量管理。 |
| `swap_plan.keep_rate` | float | `0.0` | 设备驻留比例，范围 `[0,1]`，软上限为 `capacity_mb × keep_rate`。`0` 表示 put 后立即发起驱逐，最大化异步重叠；`1` 表示尽量驻留，达到硬上限后才驱逐。 |
| `swap_plan.enable_prefetch` | bool | `true` | 是否启用转移图链式预取。首个 step 学习 pop 顺序，后续 step 提前取回后续张量；结构可变负载建议关闭。 |
| `swap_plan.cpu_arena_slab_size_mb` | float / null | `2048.0` | host slab arena 的 slab 大小，单位 MiB。设为 `null` 时逐张量精确分配，释放后立即归还，不做 slab 池化。 |
| `swap_plan.cpu_arena_pool_policy` | str | `"standard"` | host slab 池策略：`all` 保留所有空 slab；`standard` 保留标准 slab、释放空的超大 slab；`none` 在 slab 变空后立即释放。仅配置 slab 大小时生效。 |
| `swap_plan.pin_memory` | bool | `true` | host arena 是否使用锁页内存。设为 `false` 可降低锁页内存压力，但非锁页拷贝会退化为同步执行。 |
| `swap_plan.eviction_policy` | str | `"fifo"` | `fifo`驱逐最早放入者；`belady`按已学习的访问顺序驱逐最远未来使用者；`size_order`优先驱逐最大的实际payload，同大小按FIFO。`keep_rate: 0`时立即驱逐；保留多个候选时策略差异才生效。 |

容量和驻留策略需要结合租户目标调整：

- **Act Stash 以节省显存为主**：`capacity_mb` 应小于换出总量，并给在途 D2H 和预取保留足够空间，否则拷贝等待可能暴露到计算关键路径。
- **Op Replay 以减少重算为主**：容量应服务于缓存命中和传输掩盖，不宜只追求最小预算；`capacity_mb < 0` 会使缓存输出持续驻留设备，可能显著增加峰值显存。
- **多租户组合**：所有租户共享预算，应按总换出量和组合后的性能目标统一调参。

## 使用案例及效果

- **Act Stash 单租户**：将 checkpoint 边界输入等激活换出，降低反向前的激活驻留；主要收益是显存下降，代价是 D2H/H2D 流量。
- **Op Replay 单租户**：将昂贵算子的输出暂存并在重计算时取回，减少重复计算；主要收益是 step time 下降，但会增加缓存和传输开销。
- **Act Stash + Op Replay**：分别覆盖 checkpoint 边界激活和 checkpoint 内白名单算子输出，同时实现显存优化与重算消除，共享容量和预取资源。

实际效果取决于换出总量、host 链路带宽、访问顺序和计算能否掩盖传输，建议在目标模型上实测评估。

## 注意事项

- **容量范围**：`capacity_mb` 仅约束 SwapCache 管理的载荷；参数、梯度、其他激活、运行时工作区和 DDR 总占用需单独评估。
- **禁止原地改写**：张量进入缓存后、取回前不得原地修改，否则可能静默产生错误数值；确需修改时请先 `clone()`。
- **结构可变负载**：不同 step 的取回顺序不稳定时，建议 `enable_prefetch: false` 并配合 `eviction_policy: fifo`。
- **同步模式用于排查**：`capacity_mb: 0` 会消除异步重叠，可用于定位时序问题，但不适合作为追求性能的常规配置。
- **精度验证**：新租户或新访问模式上线前，建议固定种子、关闭数据 shuffle 并设置 `training.use_deter_comp: true`，对比开关特性前后的逐 step loss 和 grad norm。
