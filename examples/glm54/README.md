# GLM54 图文预训练使用指南

本用例通过 `FSDPTraining` 原生入口 `fsdp_training/train/trainer.py` 接入 `FSDPTurbo` 中的 GLM54 多模态模型（`fsdp_turbo/models/glm/glm54`），默认提供 **16 机 128 卡全层全参（16K 序列）** 预训练配置。

## 环境准备

1. 安装配套昇腾驱动、固件与 CANN，并加载环境变量：
   ```bash
   source /usr/local/Ascend/cann/set_env.sh
   ```
2. 在同一 Python 环境中安装 `FSDPTurbo`、`FSDPTraining` 及包含 `transformers.models.glm_loop`（`GlmLoopConfig` / `GlmLoopForConditionalGeneration`）支持的配套 `transformers` 分支版本（官方 PyPI 发布的 `transformers 5.23.0` 尚未合入 `glm_loop` 模块，当前需使用基于 `>= 5.23.0` 扩展的配套 `transformers` 分支，待上游正式合入后可切换官方发行版）：
   ```bash
   pip install -e ./FSDPTurbo
   pip install -e ./FSDPTraining
   ```
3. 安装昇腾融合算子包 `flashinfer-ascend-a5`（提供 `flashinfer.glm_v5.*` 稀疏索引器与稀疏注意力算子）：
   - 每日构建（nightly）wheel 包可从昇腾 PyPI 镜像获取：https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/flashinfer-ascend-a5/
   ```bash
   pip install --pre flashinfer-ascend-a5 --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/
   python -c "import flashinfer; print(flashinfer.glm_v5.__all__)"
   ```

## 权重与数据集准备

### 1. 权重目录
将符合 `transformers.models.glm_loop` 规范的完整 HF 权重放置于 `./ckpt/hf_path/GLM54`（或在 YAML 中修改 `model.model_name_or_path` 与 `training.load`）。目录中需包含 `config.json`、tokenizer、`processor_config.json` 及 safetensors 权重文件。
- 当前 `training.load_strict: true` 严格加载适配 `transformers.models.glm_loop` 参数命名与组织方式：Loop Gate 命名为 `model.language_model.loop_damp_gates.*`，MoE 专家为聚合式 3D 参数（`layers.{i}.mlp.experts.gate_up_proj` / `down_proj`）及路由参数（`layers.{i}.mlp.gate.weight` / `e_score_correction_bias`）。若外部原始 BF16 权重的 Loop Gate 命名或分专家 2D 权重组织方式不同，需先做 state_dict 权重转换后再以 `load_strict: true` 加载。
- 如仅验证随机初始化流程，可注释 `training.load`，目录保留 `config.json`、tokenizer 与 `processor_config.json` 即可。

### 2. 数据集格式（内置 `lf` 多模态管线）
本示例直接复用仓内 `dataset_type: lf` 多模态数据管线（`template: glm5_next`、`collate_param.model_name: qwen3vl`），输入为标准图文 JSON：

```json
[
  {
    "messages": [
      {"role": "user", "content": "<image>Describe this image in detail."},
      {"role": "assistant", "content": "..."}
    ],
    "images": ["/path/to/image_0001.jpg"]
  }
]
```

- 在 [glm54_pretrain_16k_128p_A5_config.yaml](glm54_pretrain_16k_128p_A5_config.yaml) 中按实际路径修改 `data.dataset_param.basic_parameters.dataset` 与 `cache_dir`。
- `preprocess_parameters` 建议保留 `image_max_pixels: 262144`、`image_min_pixels: 1024`，并保持 `model.dtype: auto`（FP32 master weights + BF16 计算）。

## 启动全层全参 128p 预训练

在 16 个节点分别设置 `MASTER_ADDR` 与 `NODE_RANK`（`0..15`）后执行：

```bash
NNODES=16 NPUS_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=<node0_ip> MASTER_PORT=6000 \
  bash examples/glm54/pretrain_glm54.sh
```

可通过 `CONFIG_PATH`（或 `CONFIG_FILE`）指定自定义 YAML，也可在命令末尾透传覆盖参数：

```bash
CONFIG_PATH=examples/glm54/glm54_pretrain_16k_128p_A5_config.yaml \
  bash examples/glm54/pretrain_glm54.sh \
  model.model_name_or_path=/path/to/GLM54 \
  training.load=/path/to/GLM54 \
  data.dataset_param.basic_parameters.dataset=/path/to/dataset.json
```

## MoonEP 专家并行配置

当 `parallel.expert_parallel_size > 1` 且已安装 `FSDPTurbo` 与昇腾 `MoonEP`（`npu_patch`）时，可将 `parallel.ep_plan.dispatcher` 设为 `moonep` 以启用 CANN SHMEM/VMM 对称内存专家并行：

```yaml
parallel:
  expert_parallel_size: 8
  expert_fully_shard_parallel_size: 1
  ep_plan:
    apply_modules:
      - model.language_model.layers.{*}.mlp.experts
    apply_efsdp_modules: []          # efsdp=1 时必须为空，专家权重直接驻留 CANN VMM
    dispatcher: moonep
    moonep_config:
      shmem_stream_barrier: true     # 流内 CANN SHMEM 同步屏障
      npu_async_comm: false          # 昇腾默认同步通信流
      dispatch_use_udma: false       # 按需开启 4 项 UDMA（跨机 EP 场景评估，单机内默认关闭）
      combine_use_udma: false
      prefetch_use_udma: false
      grad_reduce_use_udma: false
```

## Packed-TND 与 Context Parallel (CP) 配置

GLM54 支持基于 `kvallgather_parallel_size` 的多模态 Packed-TND 上下文并行（含多文档贪心打包、逐文档独立 3D MRoPE、跨 CP 边界视觉切分与 image-free rank FSDP2 保活、以及 cycle-1 SWA 128 `halo_prefix` 通信压缩）：

```yaml
parallel:
  fully_shard_parallel_size: 8
  expert_parallel_size: 8
  kvallgather_parallel_size: 2   # 支持 1 / 2 / 4 / 8（CP=1 为零切分 packed-TND 基线）
  ulysses_parallel_size: 1
  ring_attention_size: 1

model:
  neat_packing: true
  tnd_exchange_style: halo_prefix  # 可选 full_prefix 或 halo_prefix（推荐 halo_prefix）

data:
  dataset_param:
    dataset_type: lf
    attr:
      images: images
      messages: messages
      role_tag: role
      content_tag: content
      user_tag: user
      assistant_tag: assistant
    basic_parameters:
      cutoff_len: 16384
      stage: pretrain
      packing: true                # lf 输出 cu_seqlens，Turbo GLM54 原生自动识别并走 Packed-TND 路径
      template: glm5_next
      preprocess_on_fly: false
  dataloader_param:
    collate_param:
      model_name: qwen3vl
      ignore_pad_token_for_loss: true
      pad_to_multiple_of: 8        # 需为 kvallgather_parallel_size 的整数倍

features:
  loss_cfg:
    loss_type: raw
  enable_chunk_loss: true          # 自动启用 cp_chunk_lm_loss + shifted_targets 跨文档屏蔽
training:
  micro_batch_size: 1              # Packed-TND 要求 micro_batch_size=1
```
