# FSDPTraining 测试用例贡献指南

UT（单元测试）用 pytest 检查独立功能。
ST（系统测试）运行真实训练，再解析日志并检查步数是否完整。

用例直接登记在 [UT、ST 用例表](TEST_CASES.md)。
新增、删除或改名时，要一起修改用例表。

## 一、CI 怎么运行

CI 镜像由 [ci/build_ci_envs.sh](../ci/build_ci_envs.sh) 提前构建。
PR 流水线使用这个镜像创建容器，运行检查和测试。
FLA-NPU 版本和源码提交固定在 [ci_versions.json](../docker/scripts/ci/ci_versions.json)，
构建脚本使用 `scripts/build_wheel.py` 为 A2（ascend910b）编译 wheel。
修改版本配置后需要重新构建镜像，并让流水线使用新镜像；仅修改配置不会更新已有镜像。

在 PR 中评论 `compile` 触发流水线。
阶段顺序见 [流水线配置](../.gitcode/workflows/pr-pipeline-mindspeed-FSDPTraning.yml)：

```text
stage1 only_doc → stage2 CodeCheck → stage3 UT-ST → 后处理 query_pipeline
```

1. **only_doc**：在 CPU 阶段检查变更，统一决定是否运行 UT/ST。
   只有文档、图片等变更时，跳过测试，不申请 NPU 服务器资源。
   修改 `tests/TEST_CASES.md` 或无法确认变更结果时，执行测试。具体范围以流水线过滤规则为准。
2. **CodeCheck**：运行 pre-commit、SCA 和 AntiPoison。独立 CPU 任务 `UT/ST case table check` 检查用例表与文件是否一致，纯文档变更也会执行这个任务。CI 的 pre-commit 不再重复检查清单，本地提交时仍检查。
3. **UT-ST**：创建 NPU 容器，检出代码，运行下面的命令。先跑 UT，成功后再跑 ST；任一步失败，任务失败。
4. **query_pipeline**：查询流水线结果，回写 PR 状态。

```bash
bash "${ATOMGIT_WORKSPACE}/CODE/ci/ci_trigger.sh" "${ATOMGIT_WORKSPACE}" main all
```

[ci_trigger.sh](../ci/ci_trigger.sh) 加载 CANN、激活 `ci_main` 环境，
复制 `FSDPTurbo/fsdp_turbo`，安装 `.[test]` 依赖，再调用 [run_tests.py](run_tests.py)。
设置Triton 缓存路径为 `/home/ci_resource/triton_cache/`。
参数 `all` 表示先 UT 后 ST，`ut` 或 `st` 表示只跑对应测试。
测试入口不再按变更文件跳过。
CI 将 CPU 检查通过的提交号传给测试入口；提交号一致且测试目录未修改时，只读取清单，不再扫描文件。
提交号缺失、不一致或测试目录有改动时，重新完整检查。直接运行入口默认完整检查。

当前 CI 使用 **Ascend 910B3（A2），单机 8 卡 NPU**。
UT、ST 在同一个容器里依次运行，均可使用 CPU 和全部 8 卡 NPU。
需要多卡的 UT 由用例自己启动分布式进程，设备分配和容器回收由云端负责。

当前 CI 没有 A3、A5 资源。在表格里填写 A3、A5，不会增加对应设备。
当前也没有登记 A3、A5 的 ST 和基线；在这些设备上跑 `st` 或 `all` 会报错。

## 二、怎么维护用例表

```mermaid
flowchart TD
    A[新增、删除或改名测试文件] --> B[修改用例表中对应的 UT 或 ST 行]
    B --> C[运行清单检查]
    C --> D{检查通过？}
    D -->|否| E[按报错修改表格或文件]
    E --> C
    D -->|是| F[运行测试，通过后提交]
```

[用例表](TEST_CASES.md)每行填写：文件路径、运行设备、NPU 卡数、测试内容。
只在已登记的 UT 文件里新增测试函数，不用改表。

在仓库根目录运行清单检查：

```bash
python tests/run_tests.py --check-cases
```

清单与文件不一致时，统一测试入口会报错停止。

## 三、怎么添加 UT

1. 在 `ut/` 下新增 `test_<功能>.py`，测试函数命名为 `test_<行为>`。用例多时按功能分目录。
2. 编写断言。多组输入可以用 pytest 参数化，例如：

   ```python
   import pytest

   @pytest.mark.parametrize("values, expected", [([], 0), ([1, 2], 3)])
   def test_sum(values, expected):
       assert sum(values) == expected
   ```

3. 在用例表的 UT 表中添加一行。每个文件只登记一次，不要填写目录或 `::` 单函数路径。例如：

   ```markdown
   | tests/ut/test_feature.py | CPU | 0 | 功能验证 |
   | tests/ut/test_npu_feature.py | A2, A3 | 8 | 八卡功能验证 |
   ```

4. 执行 `python tests/run_tests.py --check-cases`。
5. 在依赖齐全的环境运行 UT：

   ```bash
   python -m pytest tests/ut -q
   # 也可以只跑一个文件里的一个函数。
   python -m pytest tests/ut/test_example.py::test_sorted_values -q
   ```

## 四、怎么添加 ST

1. 在 `st/shell_scripts/` 新增 `<用例名>.sh`。脚本负责环境变量和单机 8 卡 `torchrun`，保留训练退出码，不自行重定向日志。
2. 在 `st/run_configs/<用例名>/` 放配置，由脚本引用。固定随机种子，关闭数据 shuffle；可减少层数和训练步数。设置 `log_interval: 1`，训练步数要与基线一致。
3. 在目标设备验证训练，准备 `st/baseline_results/<设备>/<用例名>.json`。设备目录用小写，如 `a2`。不同设备分别准备基线，文件名与脚本名对应。例如：

   ```json
   {
     "time": [1000, 100, 100],
     "warm_up": 1
   }
   ```

   `time` 是逐步耗时，单位为毫秒，必须是有限正数。
   `warm_up` 是跳过的预热步数，必须小于总步数；不填时默认为 2。
   可以保留 `loss`、`memo info` 字段，供手动比较。

4. 在用例表的 ST 表中添加一行。每个设备都要有对应基线。例如：

   ```markdown
   | tests/st/shell_scripts/finetune_qwen3_5_35B.sh | A2 | 8 | 微调完成与耗时回归 |
   ```

5. 执行 `python tests/run_tests.py --check-cases`。脚本、表格和设备基线必须对应，不再使用的文件应删除。
6. 准备好 CANN、环境依赖和 8 卡资源后，在仓库根目录运行：

   ```bash
   bash tests/st/st_run.sh a2 finetune_qwen3_5_35B
   ```

[st_run.sh](st/st_run.sh) 先校验基线，再训练、解析日志并检查步数。耗时比较暂时跳过。
日志保存在 `st/run_logs/<设备>/<用例名>.log`，结果保存在 `st/run_jsons/<设备>/<用例名>.json`。
下次运行会覆盖同名产物。

ST 临时禁用耗时门禁，仍执行训练、日志解析和步数校验。
恢复耗时门禁时，跳过预热步后，实际平均耗时不能超过基线的 1.05 倍：

```text
mean(实际 time[warm_up:]) ≤ mean(基线 time[warm_up:]) × 1.05
```

loss、显存只留档，梯度范数不参与比较。

已有训练日志时，可以单独解析并校验步数，不用重新训练；当前 `test_time` 会跳过耗时比较：

```bash
python -m pytest -x -s tests/st/test_ci_st.py::TestCIST::test_time \
    --baseline-json tests/st/baseline_results/a2/finetune_qwen3_5_35B.json \
    --generate-log tests/st/run_logs/a2/finetune_qwen3_5_35B.log \
    --generate-json tests/st/run_jsons/a2/finetune_qwen3_5_35B.json
```

先创建输出 JSON 的父目录。
手动比较 loss 或显存时，将 `test_time` 换成 `test_loss` 或 `test_allocated_memory`。
默认容差分别为逐步 loss 相对误差 1%、按 rank 对齐的 allocated/max allocated 显存增幅 10%。
比较的指标必须完整；手动比较不会改变 CI 当前禁用耗时门禁的行为。
