# UT、ST 用例表

CI 不读取或校验本表；实际执行范围由 `tests/ut/` 中 pytest 收集到的用例和
`tests/st/shell_scripts/` 下的 `*.sh` 脚本决定。

## UT

| 文件 | 运行设备 | NPU 卡数 | 测试内容 |
| --- | --- | --- | --- |
| tests/ut/test_flash_attention.py | CPU | 0 | 非Ring注意力输出与梯度、Ring入口拒绝及NPU注意力模块导入解耦 |
| tests/ut/test_chunk_loss.py | CPU | 0 | ChunkLoss 合并 BS、非 2 的幂切块、alpha 对齐及 loss/梯度一致性 |
| tests/ut/test_qwen3_5_turbo_config.py | CPU | 0 | Qwen3.5 计算后端映射、参数优先级与无效配置校验 |
| tests/ut/test_deepseek_v41_ops_config.py | CPU | 0 | DeepSeek-V4.1模型ops_前缀收集、CLI覆盖、RoPE默认值、CP组绑定与Turbo算子名及后端校验 |
| tests/ut/test_checkpoint_converter.py | CPU | 0 | Checkpoint 转换、分片往返、MTP 恢复与异常保护 |
| tests/ut/test_config_cli_override.py | CPU | 0 | CLI 点路径覆盖会经过 schema 校验并正确合并 |
| tests/ut/test_lora_merge.py | CPU | 0 | LoRA 合并公式、目标层校验、资源复制与非空输出保护 |
| tests/ut/test_inference_modalities.py | CPU | 0 | 混合模态分布式推理与视觉塔分片组合的配置保护 |
| tests/ut/test_task_entrypoints.py | CPU | 0 | 推理与评测任务入口位于 `fsdp_training.tasks` 下的导入路径检查 |
| tests/ut/test_recompute.py | CPU | 0 | Turbo 重计算接入、真实前反向与上下文组合 |
| tests/ut/test_multimodal_pretrain_packing.py | CPU | 0 | 多模态 pretrain packing：整篇文档不切开、`cu_seqlens` 与位置/label 边界、图片顺序、`micro_batch_size=1` 校验 |
| tests/ut/test_evaluation.py | CPU | 0 | VQA v2.0 数据索引与筛选、答案归一化、soft accuracy 打分与结果文件落盘 |
| tests/ut/test_quant_utils.py | CPU | 0 | 通用量化工具：NVFP4/MXFP8 量化与反量化往返、量化键识别、量化布局读取、资产拷贝与 `quantization_config` 清理、量化接口默认行为 |
| tests/ut/test_minimax_m3_convert.py | CPU | 0 | MiniMax-M3/M3.1-Flash 离线反量化/量化、专家打包与 HF/DCP 转换全流程 |

## ST

| 文件 | 运行设备 | NPU 卡数 | 测试内容 |
| --- | --- | --- | --- |
| tests/st/shell_scripts/finetune_qwen3_5_35B.sh | A2 | 8 | Qwen3.5-35B-A3B 微调完成、日志步数完整 |
| tests/st/shell_scripts/finetune_deepseek_v41.sh | A2 | 8 | DeepSeek-V4.1 小模型多模态训练完成、日志步数完整 |
