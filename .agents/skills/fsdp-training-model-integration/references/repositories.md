# 双仓职责与运行环境

两份Skill启动时读取；跨仓改动、依赖变化或执行位置变化时复核相关接口。以下路径相对各自仓根，以当前源码为准，不要求两仓相邻，也不固定本机路径。

## 定位、版本与职责

定位`TRAINING_ROOT`（含`fsdp_training/`）和`TURBO_ROOT`（含`fsdp_turbo/`），读取各仓已有的`AGENTS.md`及其要求的指南；没有该文件时按仓库开发文档继续。Training的安装说明要求分别安装两仓；仅安装Training或import成功不证明目标Turbo生效及版本兼容。先查两仓`pyproject.toml`和Training的`docs/zh/getting_started/install_guide.md`，再结合当前设备的CANN、TorchNPU和Transformers约束选择兼容组合，不盲目升级共享环境。

| 改动 | 归属与依据 |
| --- | --- |
| 可复用模型forward、层/专家布局、融合算子与公共并行实现 | Turbo的`models/`、`modules/`、`ops/`、`distributed/`；遵循其分层、模型构造和算子后端规范 |
| ModelHub注册、构造参数映射、batch/loss适配与数据插件 | Training的`fsdp_training/models/`及`data/`；优先薄适配，避免重复计算实现 |
| 参数schema、特性装配、训练生命周期和checkpoint适配 | Training的`params/`、`features/`、`distributed/`、`train/`、`checkpoint/`；Turbo能力需明确桥接才能生效 |
| 可运行最佳实践与用户使用说明 | Training的`examples/<model>/`与`docs/`；Turbo公共能力变更同步其开发/接口文档 |

每次执行记录解释器、依赖版本和两仓HEAD、dirty差异、实际生效的未跟踪源码快照/摘要；分别保存仓名和路径。用运行解释器核对`fsdp_training`、`fsdp_turbo`及实际模型/算子/并行模块的`__file__`或解析来源，在远端重复检查；仅检查顶层包不足以排除旧模块混入。导入来源不符时先修正环境，再运行候选。

跨仓改动按所属仓库独立提交并关联依赖组合；记录实测的两仓源码身份，未改动的仓也不能省略。dirty状态不能用HEAD代替；不提交无关修改，不以本地commit表示已push。旧框架或不同源码合同的结果只能作历史参考，新Training入口另建基线。

## 接入时按需定位

Training真实链路为`torchrun → trainer.py → ConfigManager(Arguments) → training.plugin → ModelHub → FeaturesApplier → ParallelApplier → TrainEngine`。不要套用Turbo的`BaseTrainer`、`FSDPTurboConfig`或额外包裹`FSDPTurbo(config, model)`。按当前工作逐项读取：

| 工作 | Training源码与对照 | 核对内容 |
| --- | --- | --- |
| Training注册与构造路线 | `docs/zh/develop/model_adapation.md`、`models/modelhub.py`、`utils/register.py`；Qwen3.5薄适配与MiniMax-H3自定义构造 | 插件导入触发注册；AutoConfig成功时有`model_id`按ID取类，无ID才取architecture；AutoConfig失败走自定义构造。不要推定未注册ID会自动回退 |
| 配置到执行 | `params/argument.py`及相关参数类、`config/config_manager.py`、`features/apply_features.py`、`distributed/torch_parallelize.py` | YAML分为`model/data/parallel/training/tools/features`；查schema、字段转发及实现读取，确认plan命中。示例字段不能代替当前类定义 |
| 训练与权重 | `train/trainer.py`、`train/train_engine.py`、`models/base_model.py`、`utils/utils.py`、`checkpoint/` | 构造、特性/并行、meta物化、初始化/加载、优化器与保存恢复顺序；`model_name_or_path`不保证已加载权重，随机初始化及HF/DCP范围分别说明 |
| 数据和loss | 实际数据插件、`TrainEngine`及`loss/` | `model(**batch, use_cache=False)`及返回`.loss`的契约；TrainEngine可能设置loss实现，原生loss用`raw`并查实际命中；多模态保留实际训练目标，不默认套语言模型loss |
| 性能与特性 | `docs/zh/develop/performance_optimization.md`、[参数指南](../../../../docs/zh/features/_arguments.md)、`docs/zh/features/`、`docs/zh/tools/profiling.md`及装配源码 | Turbo已有功能是否被Training暴露、配置限制、前后向实际执行和计时边界；按优化Skill选择证据 |

表内源码目录位于`fsdp_training/`下；文档位于仓根。

## 结构基准与对照

新增模型或调整接入结构时读取本节；既有模型的局部优化只复查受影响职责，不要求重构整个模型。语义依据仍是目标模型的固定官方实现。Turbo默认以当前版本的`fsdp_turbo/models/deepseek/deepseek_v41/`为组织基准；用户指定优先。记录参照版本与实际文件，默认参照缺失时说明原因，选最接近的可用仓内实现继续，不能虚构路径或为此升级依赖。

| 职责 | DSV41定位线索 | 对照重点 |
| --- | --- | --- |
| 模型与组件 | `model.py`、`layers.py`、`attention.py`、`experts.py` | 骨干与组件职责清楚，通过构造参数选择并装配实现，避免多处遍历替换掩盖真实模块树 |
| 配置与构造 | `model_args.py`、`adapter.py`中的`build_deepseek_v41_model` | 配置到构造的转发可追踪；区分模型参数、实现选项与训练框架配置 |
| 权重与生命周期 | `state_dict_adapter.py`、`adapter.py`中的`prepare_deepseek_v41_model_for_fsdp`和`initialize_deepseek_v41_model` | 布局转换集中且可验证；构造、分片、物化、初始化/加载的顺序及共享参数、buffer归属明确 |
| 框架边界与复用 | 上表Training注册链路及Turbo公共接口 | Training保持薄适配，模型计算不重复；算子、设备与并行能力沿用所属公共接口 |

编码前用一张表记录`职责｜参考位置｜本次实现位置｜必要差异及依据`，交付时补充[结构验收结论](validation.md#结构验收)。仅检查本次涉及的职责，不要求同名文件、空适配器或每个模型都新增参数类；可直接复用的原生实现不为风格重写。参照中的测试默认形状、专属训练语义、兼容别名和hook不自动成为目标要求，模型目录之间不互相导入。

## 跨仓契约的验收边界

- 配置能解析只是第一步。比对Training创建/传递的plan与Turbo读取字段；缺字段、字段名相同但语义不同、默认值或kwargs未转发须修复桥接，并在实际Training入口检查命中。
- meta及CPU卸载须验证完整生命周期。某模型的`pre_fsdp_hook`不等于另一个模型的`shard_()/wire_replica_mesh()`；检查CPU表是否被错误物化到设备、是否在正确optimizer中更新，以及请求的保存恢复是否覆盖。
- 按注册/构造、真实batch/loss、并行装配、前后向与更新逐段验证，单独标明设备和模态。声明EP、CP或融合支持须有对应Training运行证据，不能只引用Turbo支持表。
- 优化开关、依赖或接口变化时只复查受影响链路；沿用旧证据须证明版本和输入合同仍匹配。两仓接口修复后用同一修复源码重建基线/候选，避免将兼容修复误计为加速收益。
