# Op Replay（算子重放）

## 背景与挑战

激活重计算通过丢弃前向中间激活、在反向阶段重新执行前向来降低显存，但所有被包裹的计算都可能重复执行。对于融合 attention 等计算开销较大的算子，完全重算会增加训练耗时；如果简单保留全部算子输出，又会使激活长期占用设备显存。

因此需要一种更细粒度的策略：只保留“重算昂贵、输出相对较小”的算子结果，并通过统一缓存管理这些结果的设备容量、host 换出和预取，避免以无界显存换取性能。

## 解决方案

Op Replay 是 non-reentrant checkpoint 的选择性激活压缩策略，在重计算流程中缓存并重放关键算子：

- **选择性缓存**：前向仅拦截作用域内白名单算子，将输出注册到共享 SwapCache，并记录算子到输出 handle 的路由。
- **重放跳过计算**：反向重计算遇到相同算子时，按路由取回前向输出并跳过该算子的实际执行；其余算子仍正常重算。
- **异步换入换出**：通过 `swap_plan` 统一配置异步 D2H/H2D、设备容量、host arena、驱逐和预取，避免缓存输出无界驻留设备。
- **失败安全回退**：重放路由存在但缓存取回失败时，回退为实际重算，保证计算结果正确。
- **随机数状态对齐**：可保存并恢复每个缓存算子执行后的 CPU 和当前设备 RNG 状态，避免跳过算子导致后续随机数流错位。

Op Replay 依赖重计算和 FSDPTurbo，可与 [Act Stash](act_stash.md) 同时开启：Op Replay 管理 checkpoint 内白名单算子的输出，Act Stash 管理 checkpoint 边界输入及外层 autograd 保存的激活，两者覆盖范围互补。

## 核心工作机制

1. **建立重放作用域**：每个 scope 定义一组模块、一份算子白名单和 RNG 策略。模块进入 scope 时压入作用域栈，嵌套 scope 由最内层生效。
2. **前向记录**：checkpoint 的前向上下文启用 `TorchDispatchMode`。白名单算子正常执行后，其张量输出经 `SwapCache.put` 获得 handle；每个 checkpoint 使用独立 session，按算子类型以 FIFO 顺序记录路由。
3. **重计算重放**：checkpoint 的重计算上下文按相同算子和 FIFO 顺序查找路由，通过 `SwapCache.pop` 取回输出并直接返回，从而跳过算子执行。未记录到路由或取回失败时执行原算子。
4. **恢复 RNG**：`save_rng: true` 时，前向记录算子执行后的 RNG 快照；重放跳过算子后恢复该快照，使后续算子从与前向一致的位置继续消耗随机数。
5. **统一清理**：训练主循环在 step 结束时清理共享缓存；单个 checkpoint 重放结束后也会释放未消费的路由。

## 使用方法

启用 Op Replay 必须同时满足：

- `recompute: true`；
- `recompute_plan.apply_modules` 配置重计算边界；
- `recompute_plan.op_replay_scopes` 至少包含一个 scope；
- scope 的 `apply_modules` 位于重计算边界覆盖的模块子树内；
- 使用 non-reentrant checkpoint，即 `recompute_plan.use_reentrant: false`。当前配置仅支持该模式。

最小配置如下，省略 `cache_ops` 时使用内置白名单：

```yaml
features:
  recompute: true
  recompute_plan:
    apply_modules:
      - model.language_model.layers.{*}
    op_replay_scopes:
      - name: lm_attention
        apply_modules:
          - model.language_model.layers.{*}.self_attn
        save_rng: true
  swap_plan:
    capacity_mb: 1024
    keep_rate: 0.0
    enable_prefetch: true
```

### 重计算与 scope 参数详解

| 配置项 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `recompute` | bool | `false` | 激活重计算总开关，Op Replay 必须开启。 |
| `recompute_plan.apply_modules` | List[str] | `[]` | non-reentrant checkpoint 的作用模块列表。Op Replay scope 必须位于这些模块的子树内。 |
| `recompute_plan.use_reentrant` | bool | `false` | 当前仅支持 `false`，Op Replay 的前后向上下文由 non-reentrant checkpoint 注入。 |
| `recompute_plan.op_replay_scopes` | List | `[]` | Op Replay 作用域列表；空列表表示关闭 Op Replay，仅执行普通重计算。 |
| `...op_replay_scopes[].name` | str / null | `null` | scope 标签，仅用于日志，便于区分多个作用域。 |
| `...op_replay_scopes[].apply_modules` | List[str] | `[]` | 标记重放区域的模块 pattern 列表。只有该区域内的白名单算子会被记录和重放。 |
| `...op_replay_scopes[].save_rng` | bool | `true` | 是否记录并恢复缓存算子的 post-op CPU/设备 RNG 快照。涉及 dropout 或其他随机数消耗时建议保持开启。 |
| `...op_replay_scopes[].cache_ops` | List[str] / null | `null` | 需要缓存的 dispatcher 算子全名白名单。`null` 使用内置默认值；显式配置 `[]` 表示该 scope 不缓存任何算子。 |

多个 scope 匹配同一模块时，列表中第一个 scope 优先；不同 scope 形成嵌套区域时，运行时以最内层 scope 为准。Op Replay 采用单层 checkpoint，接线会拒绝重计算模块之间的祖先/后代嵌套。

### 算子白名单

内置默认白名单为：

```yaml
cache_ops:
  - aten._scaled_dot_product_flash_attention.default
  - npu.npu_fusion_attention.default
```

默认列表面向计算开销较大的融合 attention 算子。当前平台或 PyTorch 版本不存在其中某个默认算子时，会告警并跳过该条目。自定义 `cache_ops` 时使用严格的 `命名空间.算子名.overload` 格式，例如：

```yaml
cache_ops:
  - aten.matmul.default
```

自定义名称无法解析时会直接报配置错误。白名单应聚焦重算收益高、输出相对较小的算子，并综合评估输出大小和 D2H/H2D 流量。

### 如何获取正确的算子配置名称

`cache_ops` 填写 **dispatcher 实际算子名称**。同一个 Python 调用可能因设备、输入形状、PyTorch 版本或融合路径不同而派发为不同算子，因此应在目标设备和目标模型路径上采集实际调用，确保配置与执行路径一致。

可以使用 `TorchDispatchMode` 记录目标模块一次普通前向中的算子：

```python
from torch.utils._python_dispatch import TorchDispatchMode

recorded_ops = set()


class CollectOps(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        recorded_ops.add(str(func))
        return func(*args, **(kwargs or {}))


# 替换为目标模块及一份具有真实形状的输入，关闭 Op Replay 后执行一次普通前向
with CollectOps():
    output = target_module(*args, **kwargs)

print("\n".join(sorted(recorded_ops)))
```

输出中可能出现：

```text
aten.matmul.default
npu.npu_fusion_attention.default
```

将目标算子名原样复制到 `cache_ops` 即可，仍应只选择重算开销大、输出相对较小的算子。如果自定义计算未被采集到，通常需要先封装为独立的 dispatcher 算子。Dispatcher 与 Mode 的扩展说明见 [PyTorch 官方文档](https://pytorch.org/docs/stable/notes/extending.html#extending-all-pytorch-api-modes)。

### 自定义算子接入（`autograd.Function`）

Op Replay 在 dispatcher 层拦截算子。`cache_ops` 应填写自定义 `autograd.Function.forward` 内部实际调用的 `torch.ops` 算子全名，并在特性接线前完成注册，确保名称可解析到具体 overload。

以 `custom_linear` 为例，可以使用 `torch.library.custom_op` 将前向计算注册到 dispatcher：

```python
import torch


@torch.library.custom_op("my_ops::custom_linear", mutates_args=())
def custom_linear(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return hidden_states @ weight
```

该装饰器注册默认 overload，因此调用名称为 `torch.ops.my_ops.custom_linear.default`。确保注册模块在特性接线前已导入，算子采用函数式语义；已有 C++ 注册可直接使用实际名称。更多注册方式见 [PyTorch 自定义算子教程](https://pytorch.org/tutorials/advanced/custom_ops_landing_page.html)。

对应的 `autograd.Function` 示例如下，完整写法可参考 [PyTorch Autograd 扩展指南](https://pytorch.org/docs/stable/notes/extending.html#extending-torch-autograd)：

```python
import torch


class CustomLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, weight):
        ctx.save_for_backward(hidden_states, weight)
        return torch.ops.my_ops.custom_linear.default(hidden_states, weight)

    @staticmethod
    def backward(ctx, grad_output):
        hidden_states, weight = ctx.saved_tensors
        grad_input = grad_output @ weight.transpose(0, 1)
        grad_weight = (
            hidden_states.reshape(-1, hidden_states.shape[-1]).transpose(0, 1)
            @ grad_output.reshape(-1, grad_output.shape[-1])
        )
        return grad_input, grad_weight
```

模型通过 `CustomLinearFunction.apply(hidden_states, weight)` 调用该 Function，然后在 Op Replay scope 中配置内部自定义算子的完整名称：

```yaml
features:
  recompute: true
  recompute_plan:
    apply_modules:
      - model.language_model.layers.{*}
    op_replay_scopes:
      - name: custom_linear
        apply_modules:
          - model.language_model.layers.{*}.mlp
        save_rng: true
        cache_ops:
          - my_ops.custom_linear.default
```

重计算时仍会进入 `CustomLinearFunction.forward`，白名单调用则直接取回前向输出。Op Replay 的配置范围仅覆盖 forward 和重计算，backward 按原流程执行。

接入时还需注意：

- **精确控制缓存边界**：将完整的自定义前向封装为独立的 `torch.ops` 算子，使缓存范围与目标前向一致。
- **保持调用一致**：前向和重计算必须以相同顺序经过白名单算子，否则 FIFO 路由无法正确匹配。
- **使用函数式语义**：算子及其输出在取回前不得被原地改写；有随机数消耗时保持 `save_rng: true`。

### 共享资源配置

Op Replay 的容量、swap 流、host arena、驱逐和预取均由 Swap Core 统一管理。完整的 `swap_plan` 参数、默认值及通用调优说明见 [Swap Core 参数详解](swap_core.md#参数详解)。

`capacity_mb` 仅约束 SwapCache 载荷。Op Replay 应结合 step time、缓存命中和 host 传输开销选择容量；与 Act Stash 同开时，两者按总换出量共享该预算。

## 使用案例及效果

### 融合 attention 重算消除

对已经开启逐层重计算的语言模型，将 attention 子模块配置为 Op Replay scope，并保持默认白名单：

- 前向仍执行一次融合 attention，并暂存其输出；
- 反向重计算直接取回输出，跳过白名单中的融合 attention；
- 层内其他未列入白名单的算子继续重算，因此仍保留重计算的大部分显存收益。

该方案以可控的设备缓存预算和 D2H/H2D 流量换取重算时间下降。实际收益取决于 attention 的重算耗时占比和传输掩盖能力，建议通过目标模型实测评估。

### 与 Act Stash 组合

以下 Qwen3.5 配置同时使用 Op Replay 和 Act Stash，并关闭依赖 legacy 卸载协议的 skip 开关：

```yaml
model:
  skip_gdn_recompute: false
  skip_flash_attn_recompute: false

features:
  recompute: true
  recompute_plan:
    apply_modules:
      - model.visual.blocks.{*}
      - model.language_model.layers.{*}
    op_replay_scopes:
      - name: lm_layers
        apply_modules:
          - model.language_model.layers.{*}
        save_rng: true
  enable_activation_offload: true
  activation_offload_plan:
    impl: stash
    apply_modules:
      - model.visual.blocks.{*}
      - model.language_model.layers.{*}
  swap_plan:
    capacity_mb: 1024
    keep_rate: 0.0
    enable_prefetch: true
```

组合后，Op Replay 负责减少 checkpoint 内白名单算子的重算，Act Stash 负责降低 checkpoint 边界输入等激活的设备驻留。

## 注意事项

- **scope 生效范围**：scope 仅对 checkpoint 覆盖范围内的模块生效；启动日志中的 `Applying op replay` 可用于确认实际匹配模块。
- **保持前向与重计算调用顺序一致**：前向与重计算应保持相同控制流和算子调用次数，确保路由按算子类型和 FIFO 顺序正确匹配。
- **可重放算子范围**：自定义白名单应仅包含函数式、语义可重放的算子，缓存输出在取回前不得被原地修改。
- **谨慎关闭 RNG 对齐**：算子本身或后续计算涉及随机数时，`save_rng: false` 可能使重计算随机数流与前向不一致。
- **结构可变负载**：取回顺序跨 step 不稳定时，建议 `enable_prefetch: false` 并配合 `eviction_policy: fifo`，避免使用陈旧预取图。
- **关注 host 资源**：换出会增加 DDR/锁页内存占用。`pin_memory: false` 虽可缓解锁页内存不足，但同步拷贝可能抵消重放收益。
- **精度验证**：新增 scope 或白名单后，建议固定种子、关闭数据 shuffle 并设置 `training.use_deter_comp: true`，对比开关特性前后的逐 step loss 和 grad norm。先验证基线可复现，再进行逐位或约定容差验收。
