# 分块专家计算

分块专家计算（Chunk MoE）是专家并行（EP）的一种dispatcher实现：将MoE层的token沿token维切分为多个chunk，逐块完成permute、All-to-All分发、专家计算、All-to-All回收与unpermute，从而降低专家计算的显存峰值，并让相邻chunk的通信与计算相互重叠。实现位于[fsdp_turbo/distributed/expert_parallel/dispatcher_chunkmoe.py](https://gitcode.com/gaojie_/FSDPTurbo/blob/main/fsdp_turbo/distributed/expert_parallel/dispatcher_chunkmoe.py)。

## 功能原理

标准`all2all`dispatcher一次处理全部token，专家计算的临时workspace与token数成正比。Chunk MoE将输入切块后分块执行，主要包含以下机制：

1. **token分块**：`hidden_states`、`top_k_index`、`top_k_weights`沿token维切分为`num_chunks`块。token数不足的rank尾部补空块，保证所有EP rank的chunk数一致。
2. **元数据批量预取**：`batched_pre_dispatch_metadata`对所有chunk只做**一次**`all_gather_into_tensor`和**一次**主机拷贝，一次得到每块的发送/接收splits、各rank token数与各本地专家token数；相比逐块统计，避免了`num_chunks`次集合通信与主机同步。
3. **成对流水**：每两个chunk为一组，由`forward_pair`统一处理。组内先对两块依次permute并**异步发起**dispatch All-to-All，再依次等待；专家计算完成后同样先对两块异步发起combine All-to-All，最后统一等待。由此第一块的通信可以覆盖第二块的permute/计算，回程通信彼此重叠。
4. **空块处理**：空块仍参与集合通信（其发送splits全为0），专家计算走`experts_computation`的0 token分支，保持零梯度与两个专家参数的连接；融合permute/unpermute在空输入上不可用，空块自动回退eager实现。
5. **自动微分**：`_A2AStart`负责发起异步All-to-All并保存通信handle，`_A2AEnd`负责等待并记录group与split信息；反向时按相反的splits重新发起通信，保证梯度正确回传。
6. **可选重计算**：`chunk_moe_recompute`开启后，每对chunk的专家计算用`torch.utils.checkpoint`（`use_reentrant=False`）包裹。

## 通信掩盖时序

下图以相邻两个chunk（`c`为当前块，`n = c + 1`为下一块）为例，展示`forward_pair`内的计算流与异步All-to-All通信流：

<img src="../../figures/chunk_moe/chunk_pair_overlap.png" alt="Chunk MoE相邻chunk的通信与计算重叠时序" width="100%"/>

- 当前块的专家计算`Expert(c)`掩盖下一块的分发通信`Dispatch(n)`。
- 下一块的专家计算`Expert(n)`掩盖当前块的回收通信`Combine(c)`。
- 当前块的后处理`Unpermute(c)`进一步掩盖部分`Combine(n)`；首个`Dispatch(c)`和末尾`Combine(n)`仍可能暴露。

反向由autograd镜像上述过程：`_A2AEnd.backward`发起梯度All-to-All，`_A2AStart.backward`等待完成，因此相邻chunk的梯度计算同样可以掩盖梯度通信。

## 配置方法

在`parallel.ep_plan`段将`dispatcher`设为`chunkmoe`，并通过chunk参数控制切分粒度：

```yaml
parallel:
  expert_parallel_size: 8
  ep_plan:
    apply_modules:
      - model.language_model.layers.{*}.mlp.experts
    dispatcher: "chunkmoe"
    moe_num_chunks: 2
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `ep_plan.dispatcher` | `all2all` | 设为`chunkmoe`启用分块专家计算 |
| `ep_plan.moe_num_chunks` | `0` | 固定chunk份数，`0`表示不启用该方式 |
| `ep_plan.moe_chunk_size` | `0` | 每个chunk的token数，`0`表示不启用该方式 |
| `ep_plan.chunk_moe_recompute` | `false` | 是否重计算专家计算 |
| `ep_plan.reuse_dispatch_splits` | `false` | 整层FFN重计算时复用本次前向的路由元数据，跳过重放中的计数、AllGather与阻塞主机拷贝 |
| `ep_plan.use_fused_ops` | `true` | 是否使用融合permute/unpermute/GEMM/SwiGLU |

### chunk数与chunk大小

| 配置 | chunk大小 | chunk份数 |
|---|---|---|
| `moe_num_chunks = N (> 0)` | `ceil(num_tokens / N)` | 固定为`N` |
| `moe_chunk_size = S (> 0)` | `S` | `ceil(num_tokens / S)`，跨EP rank取最大值 |
| 两者均为`0` | `num_tokens` | `1`（等价于不分块） |

> [!NOTE]
>
> `moe_num_chunks`与`moe_chunk_size`同时设置时，`moe_num_chunks`优先，`moe_chunk_size`被忽略，并在`EPPlanConfig.__post_init__`中输出一条告警。

按`moe_chunk_size`切分时，各rank的token数可能不同（如序列并行或变长序列），chunk份数通过`all_reduce(MAX)`对齐到全局最大值，token较少的rank尾部chunk为空。

### chunk数量与收益

- **`num_chunks = 2`**：一个pair恰好包含两个chunk，已经形成相邻chunk的通信/计算重叠，可以获得通信掩盖收益。但pair双缓冲仍需同时保留约两个chunk的通信与专家中间量，其规模接近整层，因此主要收益是通信掩盖，而不是降低显存峰值。
- **`num_chunks > 2`**：要降低内存峰值，至少需要3个chunk。此时单个chunk小于整层的一半，pair双缓冲对应的驻留规模才会随chunk变小而下降；继续增大chunk数可进一步降低峰值，但通信与小kernel启动开销也会增加。
- **实测`num_chunks = 4`**：当前实测中，训练耗时与未掩盖时基本持平，同时专家激活峰值显著降低。该结果反映了“以通信掩盖控制耗时开销、以分块和重计算降低激活峰值”的收益组合；具体数值会随模型、EP规模及通信/计算占比变化，并非通用性能保证。

## 重计算

`chunk_moe_recompute`的目标是减少专家计算激活峰值。开启后，各pair内专家计算的中间结果在重计算完成后直接计算梯度，从而降低激活峰值。开启重计算时需要注意，layer的其部分(Attention、shared experts、 gate)如有需要，需自行配置重计算。

使用完整FFN重计算时，可保留`chunk_moe_recompute: false`，设置`reuse_dispatch_splits: true`。
Training仅传递复用开关，缓存容量沿用Turbo默认上限8，防止未重放的条目持续累积。ChunkMoE按模块缓存全部chunk的host splits与device侧专家计数。
每个正常前向重新统计路由，反向重放按LIFO消费对应条目；所有EP rank须使用相同的检查点顺序。
同一专家模块的多个未完成前向须按逆序反向，不能任意交错计算图；缓存缺失时回退原统计路径。
仅使用内部chunk重计算时，元数据已位于checkpoint外，无需额外嵌套完整FFN重计算。

## 与其它特性的关系

- **与其它dispatcher互斥**：`ep_plan.dispatcher`只能取一个值，`chunkmoe`与`all2all`、`allgather`、`mc2`、`domino`二选一。
- **与EP负载均衡不兼容**：`enable_ep_balance`当前只支持`all2all`和`allgather`，与`chunkmoe`组合会在配置校验阶段直接报错。
- **融合算子**：融合路径由`use_fused_ops`统一控制（GEMM、Permute、Unpermute、SwiGLU）。空块不满足融合算子的非空输入约束，会自动回退eager实现，不需要额外配置。
- **量化**：`quant_config`与专家模块会透传给`experts_computation`，量化GEMM（如MXFP8）在分块路径下同样生效。
- **与微批次切分/重计算的区别**：分块专家计算在token维切分MoE内部流程，作用于专家并行路径；`chunk_batch`在batch维切分整个模块的forward；两者可以各自独立开启。

## 适用场景

- MoE层激活或专家计算workspace峰值随token数线性增长、显存紧张
- 希望让All-to-All通信与专家计算重叠，提升EP利用率
- 与`chunk_moe_recompute`叠加，进一步降低单层反向的激活峰值

## 注意事项

- **chunk数一致性**：所有EP rank的chunk数必须相同，由实现统一保证；不要通过运行期改动token划分绕过配置。
- **chunk粒度权衡**：chunk越多，显存峰值越低，但集合通信次数与kernel启动开销上升；chunk过少则收益有限。建议结合显存快照与profiling确定取值。
- **空块仍需计算**：空块会执行0 token的专家计算以保持autograd图与梯度连接，`moe_num_chunks`设置过大时会带来额外的无效开销。
