# 特性列表

本表汇总FSDPTraining支持的训练特性，并按特性大类归类，详细说明见各特性文档。

<table>
  <thead>
    <tr>
      <th>特性大类</th>
      <th>特性名称</th>
      <th>说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="5">并行特性</td>
      <td><a href="./distributed/fsdp2.md">全分片数据并行</a></td>
      <td>基于PyTorch FSDP2，支持模块分片、混合精度、参数预取与CPU卸载</td>
    </tr>
    <tr>
      <td><a href="./distributed/expert_parallel.md">专家并行</a></td>
      <td>MoE专家并行与专家FSDP分片，支持all2all/allgather/mc2/domino/chunkmoe dispatcher</td>
    </tr>
    <tr>
      <td><a href="./distributed/ulysses%20context_parallel.md">上下文并行</a></td>
      <td>沿序列维切分输入，通过All-to-All转换序列分片与注意力头分片，支持与FSDP组合</td>
    </tr>
    <tr>
      <td><a href="./distributed/chunk_moe.md">分块专家计算</a></td>
      <td>沿token维分块执行专家计算，重叠All-to-All通信与计算，支持分块重计算</td>
    </tr>
    <tr>
      <td><a href="./distributed/ep_balance.md">专家负载均衡</a></td>
      <td>通过冗余专家与动态路由重排均衡专家负载，支持all2all/allgather dispatcher</td>
    </tr>
    <tr>
      <td rowspan="5">内存优化特性</td>
      <td><a href="./memory/chunk_mbs.md">微批次切分</a></td>
      <td>沿batch维切分模块forward并拼接输出，降低单模块前向/反向显存峰值</td>
    </tr>
    <tr>
      <td><a href="./memory/async_activation_offload.md">异步激活卸载</a></td>
      <td>逐层异步卸载hidden_states到CPU锁页内存，支持反向按需取回与预取</td>
    </tr>
    <tr>
      <td><a href="./memory/act_stash.md">激活暂存</a></td>
      <td>通过saved_tensors_hooks筛选并暂存autograd保存的激活，反向按需取回，复用共享交换缓存</td>
    </tr>
    <tr>
      <td><a href="./memory/op_replay.md">算子重放</a></td>
      <td>缓存并重放白名单算子的前向输出，跳过相应重计算，支持随机数状态对齐</td>
    </tr>
    <tr>
      <td><a href="./memory/swap_core.md">张量交换底座</a></td>
      <td>统一管理HBM与DDR间的张量交换，支持共享容量、锁页内存复用、驱逐与链式预取</td>
    </tr>
  </tbody>
</table>
