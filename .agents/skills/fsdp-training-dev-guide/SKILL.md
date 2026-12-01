---
name: "fsdp-training-dev-guide"
description: "FSDPTraining 开发守则（7 类 13 条，R1–R13）。在编写、修改、评审 fsdp_training/、examples/、tests/、docs/ 下的改动时使用：按规则逐条检视 PR diff，输出违规项与修改建议，区分【必须】与【建议】。"
---

# FSDPTraining 开发守则

本守则是 FSDPTraining 仓库的开发规范，供 agent 在**提交前自检**或**评审 PR**时逐条核对。规则分 7 类共 13 条（R1–R13），其中 12 条【必须】、1 条【建议】。

【必须】：判定违规即阻塞合入，需在本次 PR 内修复。
【建议】：偏离时在 PR 描述中说明理由即可，不作为打回依据。

## 一、何时使用

适用：

- 新增或修改 `fsdp_training/` 下的代码；
- 新增或修改 `examples/` 下的配置与启动脚本；
- 修改 `docs/`、`README.md` 等文档；
- 收到「检视这个 PR」「检查改动是否符合规范」类任务。

不适用：

- 上游仓库的算子实现、模型结构目录规范与编码风格；
- UT/ST 的目录约定、基线要求与 CI 流程（见 `tests/README.md`）。

## 二、检视流程

1. **确定范围**：`git diff --stat <base>...HEAD`；评审 PR 时用 `gitcode pr diff <num> -R Ascend/FSDPTraining`。
2. **补上下文**：
   - 模型适配 → `fsdp_training/models/modelhub.py`、`fsdp_training/models/base_model.py`
   - 数据接入 → `fsdp_training/data/__init__.py`、`fsdp_training/data/dataloader/dataloader.py`
   - collator 扩展 → `fsdp_training/data/dataloader/data_collator.py`、对应数据集插件及包 `__init__.py`
   - 注册扩展 → `fsdp_training/utils/register.py`
   - 配置项 → `fsdp_training/params/*_args.py`
3. **逐条核对** R1–R13，只判定**本次改动**，存量问题记录但不扩大整改范围。
4. **输出结论**（格式见第五节）。

## 三、规则索引

| 类别 | 规则 | 关注点 |
| --- | --- | --- |
| 一、架构与分层 | R1–R3 | 框架与实现的边界、依赖方向、可选依赖 |
| 二、扩展点与注册 | R4 | `Register`、注册器使用 |
| 三、模型适配 | R5–R6 | 模型目录、双入口契约 |
| 四、数据集与数据契约 | R7 | dataset 工厂签名 |
| 五、设备与算子 | R8–R9 | `torch.accelerator`、`torch_npu` 隔离 |
| 六、日志与环境变量 | R10–R11 | `print_rank`、`envs` 注册表 |
| 七、代码风格、测试与文档 | R12–R13 | 命名与目录拼写、文档与许可头 |

## 四、规则正文

### 一、架构与分层

#### R1 框架只做编排，模型实现不在框架层 【必须】

`train/`、`distributed/`、`features/`、`data/`、`checkpoint/`、`optimizer/`、`log/`、`tools/` 这些框架模块**不得**出现具体模型的结构代码、模型名判断或模型专属分支。需要模型参与的能力（前向替换、算子替换、loss 定制）必须通过配置、注册表或模型自身的钩子方法注入。

`models/toy_model` 作为随仓库提供的最小示例，允许被框架测试与示例引用，不受本条限制。

**判定**

```bash
D="fsdp_training/train fsdp_training/distributed fsdp_training/features \
fsdp_training/data fsdp_training/checkpoint fsdp_training/optimizer \
fsdp_training/log fsdp_training/tools"

# R1-a：按 model_id 分支
grep -rnE 'model_id[[:space:]]*==|model_id[[:space:]]*in[[:space:]]*\(' $D --include='*.py'

# R1-b：模型名出现在条件分支里（数据侧模板注册里的模型名不算）
grep -rnE '(if|elif)[^#]*"(qwen|deepseek|glm|kimi|minimax|flux)[0-9_.]*"' $D --include='*.py'
```

命中即需人工确认：可改为 `getattr(model, "<hook>", None)` 的钩子调用，或把模型专属逻辑下沉到 `models/<model_id>/`。`data/datasets/lf/registery/templates.py`、`func_utils/collator.py` 里的模型名属于数据侧模板注册，不是框架的模型分支。

```python
# ❌ 错误：框架层写模型名分支
if args.model.model_id == "qwen":
    model.configure_context_parallel(...)

# ✅ 正确：框架只调用模型声明的可选钩子
configure_cp = getattr(model, "configure_context_parallel", None)
if callable(configure_cp):
    configure_cp(cp_group=..., ulysses_group=...)
```

**当前基线**：框架侧只 import `models/modelhub.py` 与 `models/base_model.py`，没有引用任何具体模型目录；模型通过 `training.plugin` 注册。

#### R2 `models/` 与 `data/datasets/` 是扩展叶子，禁止反向依赖 【必须】

- `models/<model_id>/` 只能依赖：标准库、`torch`、`transformers` 等三方库，以及 FSDPTraining 的公共面（`utils/`、`params/`、`log/`、`distributed/parallel_state`、`models/base_model`）。
- `models/<model_id>/` **不得** import `train/`、`features/`、`checkpoint/checkpointer` 等编排层；不得 import 另一个模型目录。
- `data/datasets/<dataset>/` **不得** import `models/`；数据结构需要模型信息时，用 `dataset_param` 或构建参数传入。

**为什么**：模型目录要能被单独拷走复用（同一份适配代码要能同时服务训练、推理、评测、离线转换）；反向依赖会让「删模型/换模型」变成改框架。

**判定**

```bash
# 模型目录反向依赖编排层
grep -rnE 'from fsdp_training\.(train|features|checkpoint\.checkpointer)|from \.\.(train|features)' \
  fsdp_training/models --include='*.py'
# 数据集依赖模型
grep -rnE 'fsdp_training\.models|from \.\.+models' fsdp_training/data/datasets --include='*.py'
# 模型目录之间交叉引用（列出被 import 的模型目录名，人工确认非本目录）
grep -rnE 'from fsdp_training\.models\.[a-z0-9_]+\.[a-z0-9_]+ import' fsdp_training/models --include='*.py'
```

#### R3 `fsdp_turbo` 是可选依赖，必须延迟导入并给出明确报错 【必须】

FSDPTraining 在部分环境下可以不带 FSDPTurbo 运行（如 CPU 单测、只跑配置解析），以避免传递性依赖引发级联故障。任何对 `fsdp_turbo` 的导入都遵守：

1. **函数内导入**，不放在模块顶层（顶层导入会让 `import fsdp_training` 在无 FSDPTurbo 环境直接失败）；
2. 前置 `require_fsdp_turbo("<特性名>")` 守卫，报错信息带特性名；
3. 报错要让用户知道「缺什么、哪条配置触发的」。

**判定**

```bash
# 模块级导入（行首无缩进），排除两个惰性加载的例外目录
grep -rnE '^(from|import) fsdp_turbo' fsdp_training --include='*.py' \
  | grep -vE '^fsdp_training/(models/|features/memory/)'
# 新增导入是否配套守卫
git diff -U0 <base>...HEAD -- '*.py' | grep -nE '^\+.*(from|import) fsdp_turbo|^\+.*require_fsdp_turbo'
```

例外（判定时先排除）：

- `models/<model_id>/`：只在 `training.plugin` 加载时才会被导入；
- `features/memory/*`：模块本身在启用对应特性时才被函数内 import 加载，其顶层导入不影响无 FSDPTurbo 环境。

```python
# ✅ 正确
from fsdp_training.utils.import_utils import require_fsdp_turbo

require_fsdp_turbo("recompute")
from fsdp_turbo.memory.recompute.recompute import recompute_modules

# ❌ 错误：模块顶层直接导入，未装 FSDPTurbo 时整个包不可用
from fsdp_turbo.memory.recompute.recompute import recompute_modules
```

### 二、扩展点与注册

#### R4 六类扩展统一走 `Register`，不得自建字典注册表 【必须】

| 注册表 | 定义位置 | 注册值 | 配置来源 | 解析入口 |
| --- | --- | --- | --- | --- |
| `model_register` | `utils/register.py` | 模型类 | `model.model_id` | `ModelHub.build` |
| `data_register` | `utils/register.py` | `Dataset` 类或返回 `Dataset` 的工厂函数 | `data.dataset_param.dataset_type` | `build_mm_dataset` |
| `ckpt_register` | `utils/register.py` | `WeightTransformPipeline` 子类 | `--model_id` / `model.model_id` | `build_weight_transform`、`offline_converter` |
| `collator_register` | `utils/register.py` | collator 类 | `data.dataloader_param.collate_param.collator_id` | `data/dataloader/data_collator.py::resolve_data_collator` |
| `template_register` | `data/datasets/lf/registery/__init__.py` | `Template` 实例（注册期构造，只读） | `basic_parameters.template` | `get_template_and_fix_tokenizer` |
| `plugin_register` | 同上 | `BasePlugin` 子类 | 模板的 `mm_plugin` | `get_mm_plugin` |

约定：

- 全局四类（`model_register`、`data_register`、`collator_register`、`ckpt_register`）放 `utils/register.py`；只在 LF 数据任务内用的两类（`template_register`、`plugin_register`）放 `lf/registery/`，复用同一个 `Register` 类，不复制实现；非 LF 数据任务仍使用公共 `collator_register`，不依赖 LF 两类注册器。
- 新模型、新数据集任务、collator 和权重转换逻辑必须通过对应注册器管理，不得新增模块级 `DICT = {}` + 模块底部注册的旧写法。
- collator 实现由 `training.plugin` 对应插件导入，触发 `@collator_register.register(...)`；公共解析入口为 `data/dataloader/data_collator.py::resolve_data_collator`，只查询公共注册器，不通过导入 LF 数据集隐式触发注册。
- 迁移注册器或解析入口时，同步检查实现模块、包 `__init__.py` 的导入 / 重导出和所有调用方，确保注册与解析使用同一个注册器实例。

**判定**

```bash
# 新增扩展是否用了注册器
git diff <base>...HEAD -- '*.py' | grep -nE '^\+.*@(model|data|collator|ckpt|template|plugin)_register\.register'
# 是否引入了字典式注册
git diff <base>...HEAD -- '*.py' | grep -nE '^\+[A-Z_]+[[:space:]]*=[[:space:]]*\{\}'
# collator 迁移时检查所有导入 / 重导出及公共解析入口
git grep -nE 'collator_register|resolve_data_collator' -- fsdp_training
```

### 三、模型适配

#### R5 模型目录规范 `models/<model_id>/` 【必须】

```text
fsdp_training/models/<model_id>/
├── __init__.py                 # 导入 adaptor，触发 @model_register 注册
├── modeling_<model_id>.py      # 适配类：装配、CP/量化钩子、meta 构建
├── configuration_<model_id>.py # 仅 AutoConfig 路线需要（AutoConfig.register）
└── convert.py                  # 仅需要 HF↔DCP 权重转换时提供
```

- 目录名建议与注册 ID 保持一致：离线转换器按 `fsdp_training.models.<model_id>.convert` 自动加载，`model_id` 需是合法 Python 标识符；两者不一致时，转换器需改用 `--plugin` 显式指定。
- 模型专属配置或开关（`enable_engram`、`use_fused_*` 等）通过 `model` 段的扩展字段传入，由模型侧读取和校验，不塞进 `params/` 的框架配置。

**判定**

```bash
ls fsdp_training/models/<model_id>/
grep -n 'model_register.register' fsdp_training/models/<model_id>/*.py
# 需要权重转换时：
grep -n 'ckpt_register.register' fsdp_training/models/<model_id>/convert.py
```

#### R6 双入口契约 `from_pretrained` / `_from_config` 【必须】

`ModelHub` 只调用这两个类方法。两个入口**必须**提供，但**接口的实现形式与内部逻辑不强制**——是否继承 `BaseModel`、权重如何加载、返回对象如何组织，由模型自行决定。语义分工如下：

| 入口 | 何时调用 | 功能描述 |
| --- | --- | --- |
| `from_pretrained(config, **kwargs)` | `init_model_with_meta_device: false` | 返回可直接训练的模型；权重由模型自己加载（或按配置另行加载） |
| `_from_config(config, **kwargs)` | `init_model_with_meta_device: true`（在 `init_empty_weights()` 内） | **只建结构，不读任何 tensor**；之后由 `training.load` 物化并加载权重 |

**判定**

```bash
grep -nE 'def (_from_config|from_pretrained)|@classmethod' fsdp_training/models/<model_id>/*.py
# _from_config 内不得出现权重读取
awk '/def _from_config/,/def from_pretrained/' fsdp_training/models/<model_id>/modeling_*.py | grep -nE 'torch\.load|safetensors|from_pretrained|load_state_dict'
```

```python
class MyTrainingModel(MyForCausalLM, BaseModel, WeightInitMixin):
    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)          # 结构 only

    @classmethod
    def from_pretrained(cls, config=None, **kwargs):
        model = cls._from_config(config)
        model.load_original_weights(config.model_name_or_path, dtype=kwargs.get("dtype"))
        return model
```

注意：

- 标准 transformers 模型自带 `_from_config` / `from_pretrained` 时直接复用即可，无需继承 `BaseModel`；
- 完全自定义的模型必须自己实现这两个入口，否则 `ModelHub` 无法构建该模型。

### 四、数据集与数据契约

#### R7 dataset 工厂签名固定，返回 `Dataset` 【必须】

```python
@data_register.register("my_dataset")
def build_my_dataset(basic_param, preprocess_param=None, dataset_param=None, **kwargs):
    return MyDataset(
        data_path=basic_param["data_path"],
        tokenizer_path=(preprocess_param or {}).get("model_name_or_path"),
        cutoff_len=basic_param.get("cutoff_len", 2048),
    )
```

- `build_mm_dataset` 会校验 `dataset_type`、`basic_parameters`、`preprocess_parameters` 三个键是否存在，缺一即 `AssertionError`；
- 返回 `torch.utils.data.Dataset`（或子类）；也可以返回 `(train_dataset, val_dataset)` 元组，框架会按位置拆；
- 注册名唯一，与 `dataset_type` 一致；
- 数据集专属参数放 `basic_parameters`，模型 / tokenizer 相关放 `preprocess_parameters`，不要互相串。

**判定**

```bash
grep -n -A6 '@data_register.register' $(git diff --name-only <base>...HEAD -- '*/data/datasets/*.py')
```

### 五、设备与算子

#### R8 设备访问统一 `torch.accelerator` / `utils/device.py` 【必须】

禁止在业务代码里写 `torch.cuda.*` / `torch.npu.*` / `.cuda()` / `"npu"` 字面量设备。

**判定**

```bash
grep -rnE 'torch\.(cuda|npu)\.|\.cuda\(\)|\.npu\(\)|device[[:space:]]*=[[:space:]]*"npu"|to\("npu"\)' \
  fsdp_training --include='*.py'
```

`utils/device.py` 内部按后端分支属于封装本身，可接受；新增命中需改走 `torch.accelerator` 或 `utils/device.py` 的封装函数。

```python
# ✅
device = torch.accelerator.current_accelerator()
model.to(device)
torch.accelerator.set_device_index(local_rank)

# ❌
x = x.cuda()
device = torch.npu.current_device()
```

**当前基线**：`torch.npu.*` / `torch.cuda.*` 共 19 处调用，其中 15 处在 `utils/device.py`（封装本身，合理）；待整改 4 处：`optimizer/swap_optimizer.py:218`（`.cuda()`）、`tasks/lora/merge.py:151`（`torch.npu.empty_cache()`）、`ops/fully_shard/fully_shard.py:711,827`（`torch.cuda.Stream` 类型注解）。

#### R9 `torch_npu` 只在 device 封装里导入 【建议】

只允许在 `fsdp_training/utils/device.py` 中 `import torch_npu`。它是唯一负责设备探测与后端能力封装的位置。

其它模块（含 `checkpoint/`、`train/`）不得直接 `import torch_npu`：需要 NPU 专有能力时，优先调用 `utils/device.py` 已封装的函数，或把该能力下沉到 `utils/device.py`。

**判定**

```bash
grep -rn 'import torch_npu' fsdp_training --include='*.py'
# 导入处必须带可用性判断
grep -rn -A3 'import torch_npu' fsdp_training/utils/device.py
```

```python
IS_NPU_AVAILABLE = False
try:
    import torch_npu

    # torch_npu 在没有可见设备的机器上也能 import 成功，必须再确认设备可用
    IS_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()
except Exception:
    IS_NPU_AVAILABLE = False
```

**当前基线**：`ops/**`、`tools/profiler.py`、`tools/memory_profiler.py`、`train/train_engine.py`、`utils/utils.py` 仍有直接导入，属历史形态；改动到相关文件时按下沉方向收敛。本条为【建议】，只提示不阻塞。

### 六、日志与环境变量

#### R10 日志统一走 `print_rank`，禁止裸 `print` 【必须】

**判定**

```bash
grep -rnE '(^|[^.[:alnum:]_])print\(' fsdp_training --include='*.py'
git diff -U0 <base>...HEAD -- '*.py' | grep -nE '^\+.*(^|[^.[:alnum:]_])print\('
```

例外：注册与插件导入流程（`utils/register.py`）在 import 期把内置 `print` 当作 `print_rank` 的 `log_fn`，属可接受形态；建议后续统一收敛到 `logger`。

```python
from fsdp_training.log import print_rank
import logging

logger = logging.getLogger(__name__)
print_rank(logger.info, f"step={step} loss={loss.item()}")        # 默认仅 rank0
print_rank(logger.warning, "fallback to cpu", ranks=[0, 1])       # 多 rank
print_rank_once(logger.info, "warn once per call-site")
```

#### R11 环境变量集中登记，原则上不新增 【必须】

- 环境变量在 `fsdp_training/envs/envs.py` 用 `_register(...)` 登记：名称、默认值、`converter`、`description`，可选 `choices` / `validator`；
- 业务代码统一用 `from fsdp_training import envs; envs.get("NAME")`（或 `envs.NAME` 属性访问），**不得**散落 `os.environ.get("XXX")`；
- 删除 / 改名要保留旧名并告警（`deprecated` + `replacement`），不能静默失效；
- 分层选择：用户可见的行为用配置项（`params/*_args.py`），实现细节与调试开关建议用环境变量；
- 例外：注册与插件导入期模块不受本条约束，但建议遵循。

**判定**

```bash
git diff -U0 <base>...HEAD -- '*.py' | grep -nE '^\+.*os\.environ'
# 新增变量是否登记
git diff -U0 <base>...HEAD -- '*.py' | grep -nE '^\+.*os\.environ\.get\("([A-Z0-9_]+)"' 
grep -n '_register(' fsdp_training/envs/envs.py
```

### 七、代码风格、测试与文档

UT / ST 的目录约定、基线要求与 CI 流程见 `tests/README.md`，本节不重复。

#### R12 命名直观、目录拼写正确 【必须】

| 类型 | 约定 | 示例 |
| --- | --- | --- |
| 模块 / 函数 / 变量 | 小写下划线 | `apply_chunk_mbs`、`fsdp_plan` |
| 类 | 大驼峰 | `FeaturesApplier`、`TrainEngine` |
| 配置 plan 类 | `XxxPlanConfig` / `XxxArguments` | `FSDPPlanConfig`、`TrainingArguments` |
| 开关 | `enable_*` | `enable_chunk_loss` |
| 装配方法 | `apply_*`、`build_*`、`get_*` | `apply_recompute_models` |

已约定俗成的缩写可以保留：`fsdp`、`cp`、`ep`、`tp`、`dp`、`hsdp`、`mbs`。

目录与文件名拼写必须正确：已知的 `data/datasets/lf/registery/`（应为 `registry`）、`docs/zh/develop/model_adapation.md`（应为 `adaptation`）属历史遗留，新增目录不要沿用同样写法。

**判定**：人工核对本次新增/重命名的文件、目录、类、配置字段是否满足上表；`git diff --name-only --diff-filter=A <base>...HEAD` 列出新增文件。

#### R13 改动必须同步文档，新增文件必须带许可头 【必须】

**文档同步对照**

| 改动类型 | 必须更新 |
| --- | --- |
| 新增 / 变更特性 | `docs/zh/features/<feature>.md`（无则新建） |
| 新增 / 变更配置项 | `docs/zh/features/_arguments.md` 及对应特性文档 |
| 新增 / 变更模型支持 | `docs/zh/develop/model_adapation.md`、`README.md` 最新消息 |
| 新增 / 变更环境变量 | `docs/zh/getting_started/install_guide.md` 或对应特性文档 |
| 新增示例 | `examples/<case>/README.md` + `README.md` 文档导航 |

- `docs/zh/_menu.md` 是人工维护的发布目录，**默认不改**；需要改由维护者确认；
- 文档里的路径、模块名、函数名、配置键必须能在仓库里搜到；文档与代码冲突时以代码为准并修文档。

**判定**

```bash
# 新增 .py 是否带许可头
git diff --name-only --diff-filter=A <base>...HEAD -- '*.py' | xargs -r grep -L 'Licensed under the Apache License'
# 特性/配置类改动是否带文档
git diff --name-only <base>...HEAD | grep -E '^docs/|^README'
```

版权头格式：

```python
# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
```

## 五、输出格式

检视结论固定为下表，规则编号必须来自 R1–R13：

```markdown
## 检视结论：需修改（3 项【必须】、1 项【建议】）

| 规则 | 级别 | 位置 | 问题 | 建议 |
| --- | --- | --- | --- | --- |
| R9 | 建议 | fsdp_training/tools/profiler.py:26 | 顶层 import torch_npu | 下沉到 utils/device.py 封装，或改用封装函数 |
| R13 | 必须 | fsdp_training/features/foo.py | 新增文件缺少 Apache 许可头 | 补齐版权头 |

### 未覆盖
- 性能影响：需要 benchmark 才能判定；
- 渲染效果：文档需人工预览。
```

判定口径：

- 全部【必须】通过 → **通过**；
- 存在【必须】违规 → **需修改**，逐条给出修复建议；
- 仅【建议】违规 → **通过（含建议）**，在 PR 描述中说明或采纳。

## 六、提交前自检清单

- [ ] R1 框架目录无模型名判断、无模型专属分支
- [ ] R2 模型/数据集目录无反向依赖、无跨模型导入
- [ ] R3 `fsdp_turbo` 导入在函数内且有 `require_fsdp_turbo` 守卫
- [ ] R4 新扩展经注册器管理，无字典式注册；collator 使用公共注册器与解析入口，迁移时已同步包导入 / 重导出
- [ ] R5 模型目录结构符合约定，`model_id` 与目录名对应
- [ ] R6 自定义模型提供 `from_pretrained` / `_from_config`，`_from_config` 不读权重
- [ ] R7 dataset 工厂签名与三个 param 段正确
- [ ] R8 无 `torch.cuda.*` / `torch.npu.*` / `"npu"` 字面量
- [ ] R9 `torch_npu` 导入仅在 `utils/device.py`（本条为建议）
- [ ] R10 无裸 `print`，日志走 `print_rank`
- [ ] R11 无散落 `os.environ`，新环境变量已在 `envs/envs.py` 登记
- [ ] R12 命名符合约定，新增目录拼写正确
- [ ] R13 相关文档已同步，新增 `.py` 带许可头，未擅自改 `_menu.md`

## 七、维护说明

- 规则正文与《FSDPTraining 开发手册》保持一致；手册落地到 `docs/zh/develop/dev_guide.md` 后，以手册为规范源，本文件为可执行检视清单。
- 新增规则追加到所属类别末尾，编号顺延（R14、R15…），已发布编号不复用、不重排；删除规则保留编号空缺。
- 规则与代码冲突时以代码为准，并在同一 PR 内修正本文件。
