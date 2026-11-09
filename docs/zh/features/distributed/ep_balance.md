# EP 负载均衡配置

FSDPTraining 通过导入 **FSDPTurbo** 的 EP 实现使用专家负载均衡。冗余专家、动态路由重排及参数和梯度通信由 Turbo 提供，原理与实现说明见 [FSDPTurbo 专家并行文档的负载均衡接口](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docs/zh/features/expert_parallel.md#负载均衡接口)。

## 配置方法

先按 [FSDP2 专家并行配置](expert_parallel.md)开启 EP，再将以下字段合并到训练 YAML 的 `parallel` 段：

```yaml
parallel:
  expert_parallel_size: 2
  ep_plan:
    apply_modules:
      - model.language_model.layers.{*}.mlp.experts
    dispatcher: all2all
    enable_ep_balance: true
    max_dup_experts_num: 2
```

参数由 [parallel_args.py 中的 EPPlanConfig](../../../../fsdp_training/params/parallel_args.py)定义，以下字段均位于 `parallel.ep_plan` 下：

| 参数 | 默认值 | 配置说明 |
| --- | --- | --- |
| `enable_ep_balance` | `false` | 是否开启 Turbo EP 负载均衡。 |
| `max_dup_experts_num` | `2` | 每个 EP rank 的冗余专家数量上限，必须非负；根据显存预算和负载情况调整。 |
| `dispatcher` | `null` | 必须显式设置；开启负载均衡时，配置校验仅接受 `all2all` 或 `allgather`。 |

上述参数直接放在 `parallel.ep_plan` 下。模型与 dispatcher 的支持范围以配套 Turbo 版本为准；其他 EP 参数及训练侧调用入口见 [FSDP2 专家并行配置](expert_parallel.md)。
