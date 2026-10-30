# UT、ST 用例表

## UT

| 文件 | 运行设备 | NPU 卡数 | 测试内容 |
| --- | --- | --- | --- |
| tests/ut/test_example.py | CPU | 0 | 普通断言与参数化示例 |
| tests/ut/test_checkpoint_converter.py | CPU | 0 | Checkpoint 转换、分片往返、MTP 恢复与异常保护 |

## ST

| 文件 | 运行设备 | NPU 卡数 | 测试内容 |
| --- | --- | --- | --- |
| tests/st/shell_scripts/finetune_qwen3_5_35B.sh | A2 | 8 | Qwen3.5-35B-A3B 微调完成、日志步数完整 |
