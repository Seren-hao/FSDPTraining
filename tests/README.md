# FSDPTraining 测试用例贡献指南

测试分为 UT（单元测试）和 ST（系统测试）。UT 使用 pytest 检查独立功能；ST 执行真实训练，再解析日志并与设备基线比较。用例统一登记在 [test_cases.yaml](test_cases.yaml)，新增用例时需同步更新本文的门禁看护列表。

## 一、CI 执行流程

在 PR 中通过 `compile` 触发 PR 流水线，流水线流程由 [pr-pipeline-mindspeed-FSDPTraning.yml](../.gitcode/workflows/pr-pipeline-mindspeed-FSDPTraning.yml) 决定。

[ci/build_ci_envs.sh](../ci/build_ci_envs.sh) 是 CI **镜像构建入口**，转发到 Docker 构建脚本。云端服务器根据流水线配置使用镜像创建容器，将代码放在 `${WORKSPACE}/CODE`，容器内通过 [ci/ci_trigger.sh](../ci/ci_trigger.sh) 启动测试：

```bash
bash "${WORKSPACE}/CODE/ci/ci_trigger.sh" "${WORKSPACE}" "${branch}" all
```

```text
compile → PR 流水线 → 云端创建容器 → ci/ci_trigger.sh
        → tests/run_tests.py → UT → ST 训练 → 日志解析与基线比较
```

执行过程如下：

1. Shell 加载 CANN，激活镜像内的 `ci_${branch}` Conda 环境，安装 `.[test]` 依赖并准备 Triton 缓存。
2. Shell 比较 `origin/${branch}` 与 `HEAD`，将变更路径写入 `${WORKSPACE}/modify.txt`，传给 [run_tests.py](run_tests.py)。只有变更列表非空且全部为文档或图片时跳过测试；列表缺失、为空、不可读或生成失败时继续测试。
3. Python 识别 A2/A3/A5 设备并读取清单。UT 合并 `cpu` 与当前设备组的目标；ST 仅执行当前设备组登记的用例。NPU 不可用或型号未知时失败。
4. `all` 先执行 UT，成功后再执行 ST；任一阶段失败，门禁失败。也可将第三个参数改为 `ut` 或 `st`，只运行对应阶段。

云端约定 UT 提供 CPU 与 4 张 NPU，ST 提供 CPU 与 8 张 NPU；设备分配和容器回收由云端管理。普通 UT 使用 pytest 运行，需要多卡的 UT 在用例内部启动分布式任务。

## 二、CI 门禁看护列表

| 类型 | 设备 | 模块 / 模型 | 看护内容 | 用例 |
| --- | --- | --- | --- | --- |
| UT | CPU，所有设备组共用 | pytest 示例 | 普通断言、参数化写法示例 | [test_example.py](ut/test_example.py) |
| ST | A2，单机 8 卡 | Qwen3.5-35B-A3B 微调 | 训练正常完成、日志步数完整 | [finetune_qwen3_5_35B.sh](st/shell_scripts/finetune_qwen3_5_35B.sh) |

当前 UT 只演示用例写法，不代表已覆盖模型或业务功能。A2/A3/A5 的设备专用 UT 均未登记；A3/A5 也尚无 ST 用例，选择这些设备执行 `st` 或 `all` 时，ST 阶段会报错。

ST 临时禁用耗时门禁，仍执行训练、日志解析和步数校验；loss、显存解析留档，不参与门禁，梯度范数不参与比较。恢复耗时门禁时，按基线的 `warm_up` 剔除预热步后计算平均值，耗时单位为毫秒：

```text
mean(实际 time[warm_up:]) ≤ mean(基线 time[warm_up:]) × 1.05
```

## 三、如何添加用例

### 3.1 添加 UT

1. 在 `ut/` 下新增 `test_<功能>.py`，测试函数命名为 `test_<行为>`。用例较多时按功能分目录，保持层级简短。
2. 编写聚焦的断言；多组输入可使用 pytest 参数化。可参考下面的最小示例：

   ```python
   import pytest

   @pytest.mark.parametrize("values, expected", [([], 0), ([1, 2], 3)])
   def test_sum(values, expected):
       assert sum(values) == expected
   ```

3. 在 `test_cases.yaml` 的 `ut.cpu` 中登记通用 CPU 用例；依赖特定 NPU 的用例只登记到 `ut.a2`、`ut.a3` 或 `ut.a5`。支持文件、目录和 `文件::测试函数`，同一目标可登记到多个设备组，执行前会去重。例如：

   ```yaml
   ut:
     cpu:
       - tests/ut/test_example.py
     a2:
       - tests/ut/test_npu_feature.py
     a3: []
     a5: []
   ```

   上面的 NPU 文件名仅为登记示例，新增真实文件后再加入清单。

4. 在仓库根目录运行本地 UT，并更新门禁看护列表：

   ```bash
   python -m pytest tests/ut -q
   # 也可只运行一个文件或测试函数。
   python -m pytest tests/ut/test_example.py::test_sorted_values -q
   ```

直接运行当前 CPU UT 不需要 NPU；CI 测试入口除纯文档/图片跳过外仍会检查 NPU。

### 3.2 添加 ST

1. 在 `st/shell_scripts/` 新增 `<用例名>.sh`，命名建议使用任务类型和模型名，如 `finetune_qwen3_5_35B.sh`。脚本负责环境变量和单机 8 卡 `torchrun`，保留训练退出码，不自行重定向日志。
2. 在 `st/run_configs/<用例名>/` 放置配置，由脚本引用。固定随机种子、关闭数据 shuffle，使用适当的减层或短步数配置；设置 `log_interval: 1`，使 `train_iters` 与基线步数一致。
3. 在目标设备验证训练，准备 `st/baseline_results/<设备>/<用例名>.json`。脚本名和基线名必须对应；不同设备分别准备基线，不跨设备复用。例如：

   ```json
   {
     "time": [1000, 100, 100],
     "warm_up": 1
   }
   ```

   `time` 是逐步耗时，必须为有限正数；`warm_up` 是预热步数，必须小于总步数，省略时默认为 2。可保留 `loss`、`memo info` 字段，供手动比较使用。

4. 将用例名登记到 `test_cases.yaml` 的 `st.a2`、`st.a3` 或 `st.a5`，不带路径和 `.sh` 后缀；同步更新门禁看护列表及资源说明。
5. 在已准备好 CANN、Conda、依赖和资源的环境中，从仓库根目录运行完整 ST：

   ```bash
   bash tests/st/st_run.sh a2 finetune_qwen3_5_35B
   ```

[st_run.sh](st/st_run.sh) 依次校验基线、执行训练、解析日志并调用 pytest 比较耗时。日志保存在 `st/run_logs/<设备>/<用例名>.log`，解析结果保存在 `st/run_jsons/<设备>/<用例名>.json`，同名产物在下次运行时覆盖。

已有训练日志时，可以单独执行比较，无需重新训练：

```bash
python -m pytest -x -s tests/st/test_ci_st.py::TestCIST::test_time \
    --baseline-json tests/st/baseline_results/a2/finetune_qwen3_5_35B.json \
    --generate-log tests/st/run_logs/a2/finetune_qwen3_5_35B.log \
    --generate-json tests/st/run_jsons/a2/finetune_qwen3_5_35B.json
```

需先确保输出 JSON 的父目录存在。手动比较 loss 或显存时，分别将 `test_time` 换为 `test_loss` 或 `test_allocated_memory`；默认容差分别为逐步 loss 相对误差 1%、按 rank 对齐的 allocated/max allocated 显存增幅 10%，启用的指标必须完整。这不会改变 CI 默认只比较耗时的行为。

## 四、简单开发原则

- 一个用例聚焦一个功能或明确的特性组合，使用有实际含义的断言，保持运行时间可控。
- CPU UT 不依赖 NPU、真实权重或数据集；硬件相关用例单独登记，避免混入通用 CPU 目标。
- ST 优先复用已有权重和数据，控制资源规模，保证训练配置、日志与设备基线对应；基线变更应说明来源和原因。
- 在用例或配置中写清资源路径。当前 ST 使用 `/home/ci_resource/models/Qwen3.5-35B-A3B` 和 `/home/ci_resource/data/qwen2.5vl/mllm_format_llava_instruct_data.json`，并依赖数据描述中引用的 `/data` 资源，由云端挂载，不自动下载。
- 日志、解析结果和缓存不提交到仓库；修改用例时同步维护清单和本文的看护列表。
