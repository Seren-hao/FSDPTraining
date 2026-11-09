# FSDP2 专家并行（EP）配置

FSDPTraining 的专家并行使用 **FSDPTurbo** 实现。[训练侧调用入口](../../../../fsdp_training/distributed/torch_parallelize.py)从以下模块导入 EP 和专家 FSDP（EFSDP）函数，并传入并行设备网格及配置：

```python
from fsdp_turbo.distributed.expert_parallel.expert_parallel import expert_parallelize_modules
from fsdp_turbo.distributed.expert_parallel.expert_fully_shard_parallel import expert_fully_shard_modules
```

EP 原理、dispatcher、模型结构要求及负载均衡实现见 [FSDPTurbo 专家并行文档](https://gitcode.com/Ascend/FSDPTurbo/blob/main/docs/zh/features/expert_parallel.md)。对应实现为 [expert_parallel.py](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/distributed/expert_parallel/expert_parallel.py) 和 [expert_fully_shard_parallel.py](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/distributed/expert_parallel/expert_fully_shard_parallel.py)。

本文说明 FSDPTraining 的 [parallel_args.py](../../../../fsdp_training/params/parallel_args.py) 中 EP 参数的配置方法。**FSDPTraining 使用训练 YAML 的 `parallel` 段**；阅读 Turbo 文档时，应将其示例中的 `distributed` 段对应到这里的 `parallel` 段，并以本仓库的参数默认值为准。

## 配置示例

先安装配套 FSDPTurbo，然后在训练配置文件：examples/xxx/xxx_config.yaml中的 `parallel` 段中合并以下字段，其余训练配置沿用模型示例：

```yaml
parallel:
  expert_parallel_size: 2
  expert_data_parallel_size: 1
  # 未指定时，按 world_size // (expert_parallel_size * expert_data_parallel_size) 推导
  expert_fully_shard_parallel_size: null
  ep_plan:
    apply_modules:
      - model.language_model.layers.{*}.mlp.experts
    dispatcher: all2all
    use_fused_ops: true
    use_swiglu: true
  fsdp_plan:
    hook_modules:
      - model.language_model.layers.{*}
```

`expert_parallel_size > 1` 且 `ep_plan.apply_modules` 非空时，训练侧才会调用 Turbo EP。`{*}` 匹配层编号，专家路径需要与模型的 `named_modules()` 一致，模型本身需满足 Turbo 的专家结构要求。每层专家总数还需能被 EP 并行度整除。

## 并行度参数

以下字段位于 `parallel` 下，由 `ParallelArguments` 定义。

| 参数 | 默认值 | 配置说明 |
| --- | --- | --- |
| `expert_parallel_size` | `1` | EP 组规模；`1` 表示不开启专家切分。 |
| `expert_fully_shard_parallel_size` | `null` | 专家参数的 FSDP 分片组规模；未指定时按 `world_size // (expert_parallel_size * expert_data_parallel_size)` 推导。 |
| `expert_data_parallel_size` | `1` | 专家参数的数据并行副本数。 |
| `ep_plan` | `EPPlanConfig` 默认配置 | 专家模块、dispatcher、融合算子、分块与负载均衡配置，见下表。 |

配置需通过以下校验：

- `world_size` 能被 `expert_parallel_size × expert_fully_shard_parallel_size × expert_data_parallel_size` 整除。
- 当 `expert_data_parallel_size > 1` 且 `expert_fully_shard_parallel_size > 1` 时，要求 `expert_parallel_size > 1`。

例如使用 8 张卡，配置 EP 为 `2`、专家数据并行为 `1`，不指定专家 FSDP 大小时，专家 FSDP 大小推导为 `4`。普通 FSDP 的 `fully_shard_parallel_size` 与专家 FSDP 大小是分别配置的参数。

## 专家计划参数

以下字段均位于 `parallel.ep_plan` 下，由 `EPPlanConfig` 定义。

| 参数 | 默认值 | 配置说明 |
| --- | --- | --- |
| `apply_modules` | `[]` | 应用 EP 的专家模块路径列表，支持 `{*}` 等路径模式。 |
| `apply_efsdp_modules` | `[]` | 应用专家 FSDP 分片的模块列表；为空时，训练侧沿用 `apply_modules`。 |
| `dispatcher` | `null` | 应显式设置。内置名称为 `all2all`、`allgather`、`mc2`、`domino`、`chunkmoe`；还可传入字符串或 callable 使用 Turbo 自定义分发接口，具体约定见 Turbo 文档。 |
| `fixed_router` | `false` | 使用固定均匀路由的调试开关，会替代模型实际路由结果，改变训练语义，正常训练保持关闭。 |
| `use_fused_ops` | `true` | 控制 Turbo EP 的融合算子路径；具体支持情况由 dispatcher 和设备实现决定。 |
| `use_swiglu` | `true` | 使用 SwiGLU 激活；设为 `false` 时，Turbo 通用专家前向使用专家模块提供的 `act_fn`。 |
| `use_npu_fused_ops` | `true` | 本仓库保留的兼容字段；当前 Turbo EP 使用 `use_fused_ops` 控制融合算子。 |
| `gradient_divide_factor` | `null` | 专家梯度除法因子；未指定时由训练侧补全，通常无需手动配置。 |
| `moe_chunk_size` | `0` | `chunkmoe` 每块的 token 数，`0` 表示不按固定 token 数分块。 |
| `moe_num_chunks` | `0` | `chunkmoe` 的固定分块数，`0` 表示不按固定块数分块。 |
| `chunk_moe_recompute` | `false` | 开启 `chunkmoe` 专家计算部分的激活值重计算。 |
| `enable_ep_balance` | `false` | 开启 Turbo EP 负载均衡；配置校验仅允许搭配 `all2all` 或 `allgather`。 |
| `max_dup_experts_num` | `2` | 开启负载均衡时，每个 EP rank 的冗余专家数量上限，必须非负。 |

`gradient_divide_factor` 未指定时，训练侧先取 `world_size`；若当前 PyTorch 的 `FSDPModule` 不提供 `set_gradient_divide_factor`，则再除以实际专家数据并行组规模，兼容旧的梯度缩放接口。逻辑见 [apply_ep_modules](../../../../fsdp_training/distributed/torch_parallelize.py)。

### ChunkMoE 配置

使用分块专家计算时，将以下字段合并到 `parallel.ep_plan`：

```yaml
parallel:
  ep_plan:
    dispatcher: chunkmoe
    moe_num_chunks: 2
```

`moe_num_chunks` 和 `moe_chunk_size` 建议只设置一个正值；两者同时大于 `0` 时，配置会告警，实际以 `moe_num_chunks` 为准。两者均为 `0` 时不拆分为多个块。负载均衡配置见 [EP 负载均衡配置](ep_balance.md)。

## 与 FSDP 配置配合

开启专家 FSDP 时，`parallel.fsdp_plan.hook_modules` 应配置到稳定的上层模块，例如 `model.language_model.layers.{*}`。训练侧会从普通 `fsdp_plan.apply_modules` 中移除与 `ep_plan.apply_efsdp_modules` 完全相同的路径条目，避免专家模块重复分片。

完成 EP 配置并准备好模型、权重和数据后，沿用模型训练脚本启动：

```bash
bash examples/qwen3_5/finetune_qwen3_5_35B.sh
```
