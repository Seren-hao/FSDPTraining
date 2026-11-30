# 昇腾理论峰值与MFU分母核对

在昇腾设备上建立MFU分母，或型号、参与设备、计算精度变化时读取。下表保留已有A2/A3/A5资料及来源差异，提供查证线索；须匹配本轮实机，不能按系列名自动套值。MFU分子、计时及目标规则沿用[测量约定](measurement.md#mfu与显存)。

## 核对流程

| 核对项 | 取证与处理 |
| --- | --- |
| 具体型号 | 在实际执行环境用设备管理信息及运行时SoC名称交叉核对，保存完整子型号、软件版本和原始输出。按安装版本使用设备工具或`acl.get_soc_name()`等接口；仅有“A2/A3/A5”、显存容量或架构族名不足以认定SKU，不猜型号后缀。[官方产品与SoC名称说明][soc] |
| 计算单元 | 记录rank→逻辑设备→die/芯片→物理NPU的实际映射，以及本轮参与范围；按来源定义的独立计算单元去重求和。不能仅凭卡数或world size推断芯片数；部分die未参与、虚拟分区或资源共享时须另有可用峰值依据，不能按整卡填满或凭比例猜测。 |
| 峰值口径 | 本表仅为BF16稠密Cube矩阵峰值，单位TFLOP/s。核对计算dtype、稠密/结构化稀疏、Cube或Cube+Vector、每die或每芯片；MoE只激活部分专家不等于可用硬件结构化稀疏峰值。FP32、FP8、INT8等需对应来源，不从BF16任意倍乘；混合精度和固定BF16归一化指标按测量约定标明。 |
| 匹配来源 | 对照本机CANN同型号平台配置或官方具体规格，核对核心数、额定/参考频率及指令口径；表内配置推算值须与实机身份对应。框架常量、营销合计值或按系列最高规格设定的基准值只作线索。来源分歧先核对单位、核心、频率和精度，不能静默选最小值提高MFU、取平均或混搭来源。 |
| 确认并固定分母 | 按测量约定向用户确认后，保存型号、参与单元及映射、dtype/峰值口径、每单元峰值、总峰值、来源URL/版本或本地配置摘要、推算式与选择依据。使用选定规格的额定/参考频率，不能用瞬时降频、利用率或实测GEMM吞吐替代理论峰值；同口径配对保持分母一致，改口径重新确认并另建对照。 |

型号、计算单元、精度或来源冲突不能可靠核实时，记录缺口，MFU标为“待确认/未完成”，不填猜测数值、零值或宣称达标。先查可访问的官方资料与本机信息，仍不足时只询问缺失信息；期间可继续已授权的同负载计时、吞吐筛选和不受阻优化，不自行降低目标。不能用吞吐提升代替MFU目标验收。

## BF16稠密Cube参考表

数值为每行所列单位的TFLOP/s；A2/A3为所引固定CANN配置推算，A5为白皮书Cube列。来源有差异的型号须按上表解释并锁定适用口径，未解决前不能认证分母。表中框架SKU映射仅作定位线索，不代替实机规格。

| 系列 | 型号或规格 | 计数单位 | BF16 Cube参考峰值（TFLOP/s） | 取值依据与限制 |
| --- | --- | --- | ---: | --- |
| A2 | 910B1 | 每物理NPU | 363.7248 | CANN：24核、1850MHz。TorchTitan-NPU取373.88，华为云参考表约378.88，存在来源差异。[配置][910B1] · [框架][titan] · [云参考][cloud] |
| A2 | 910B2、910B2C | 每物理NPU | 353.8944 | CANN：24核、1800MHz。型号和完整计算单元匹配后使用。[910B2][910B2] · [910B2C][910B2C] |
| A2 | 910B3 | 每物理NPU | 294.912 | CANN：20核、1800MHz，与所引框架取值一致。[配置][910B3] · [框架][titan] |
| A2 | 910B4、910B4-1 | 每物理NPU | 245.76 | CANN：20核、1500MHz；华为云对910B4另列约270。[910B4][910B4] · [910B4-1][910B4-1] · [云参考][cloud] |
| A3 | 910_9362、910_9363 | 每die | 245.76 | CANN：20核、1500MHz。所引TorchTitan-NPU对9362取353.8944，存在来源差异。[9362][910_9362] · [9363][910_9363] · [框架][titan] |
| A3 | 910_9372 | 每die | 294.912 | CANN：20核、1800MHz。[配置][910_9372] |
| A3 | 910_9381、910_9382 | 每die | 353.8944 | CANN：24核、1800MHz。只有同物理NPU的两个die全部参与时才合计707.7888。[9381][910_9381] · [9382][910_9382] |
| A3 | 910_9391、910_9392 | 每die | 363.7248 | CANN：24核、1850MHz。所引TorchTitan-NPU对9392取353.8944，存在来源差异。[9391][910_9391] · [9392][910_9392] · [框架][titan] |
| A5 | 950PR，28个Cube核 | 每芯片 | 378 | 白皮书表3-1另列Cube+Vector合计425，不能替换本列。[白皮书][white] |
| A5 | 950PR，32个Cube核 | 每芯片 | 432 | 白皮书另列Cube+Vector合计486。[白皮书][white] |
| A5 | 950DT，28个Cube核 | 每芯片 | 378 | 白皮书另列Cube+Vector合计425。[白皮书][white] |
| A5 | 950DT，32个Cube核 | 每芯片 | 432 | 白皮书另列Cube+Vector合计486；所引框架将9582关联此档，仍须核对实机。[白皮书][white] · [框架映射][titan] |
| A5 | 950DT，36个Cube核 | 每芯片 | 486 | 白皮书另列Cube+Vector合计547；所引框架将9591关联此档，仍须核对实机。[白皮书][white] · [框架映射][titan] |

## 计数与推算边界

- **A3：** HCCL文档将一个物理NPU描述为两个device（die），每device对应一个rank。须以本轮实际映射确认，不能把每die峰值当整物理NPU峰值，或在已按die计数后再次乘2。[HCCL定义][hccl]
- **A5：** 白皮书的Device指950 NPU芯片，表3-1按芯片给出算力；芯片内部含两个AI Die，不据此把表值再乘2。白皮书没有给出9582/9591型号映射；通用cann-bench参数按系列最高规格设置，不能据其950DT通用值认定实际核心数。[白皮书][white] · [基准口径][cann-bench]
- **A2/A3公式：** 使用所引CANN配置的Cube核数、参考频率及BF16矩阵指令M/N/K=16，一次乘加计2 FLOPs：`单元峰值TFLOP/s = Cube核数 × 参考频率MHz × (2×16×16×16) / 1,000,000`。该公式不能直接外推A5或其他dtype；MindStudio实现仅佐证相应指令口径的计算方法，BF16能力须核对具体平台配置。[配置示例][910B2] · [MindStudio实现][msprof]
- **总量：** `总峰值TFLOP/s = Σ实际参与独立单元的峰值`，同型号同规格时才简化为数量乘单元峰值。`MFU(%) = 全局有效模型FLOP/s ÷ (总峰值TFLOP/s × 10^12) × 100`。例如8个完整910B2计算单元为2831.1552 TFLOP/s；4个物理910_9381且全部8个die参与也为2831.1552，若只参与4个die则为1415.5776。这些是计数示例，不是对当前机器的检测结果。

旧资料中的A3“708”和“752”不能混用：DrivingSDK对双die 910C分别列FP16 Cube约708、Vector约44；CloudMatrix384论文初版列稠密BF16/FP16每die376、每物理NPU752，但未拆分Cube与Vector。两者不能直接互作同口径证明，也不能只用“A3”名称覆盖本表具体配置。[DrivingSDK][driving] · [论文§3.3.1][cm]

## 来源

平台配置和框架映射采用下列固定提交；白皮书、在线说明及基准页面在应用到具体设备时核对版本。无法访问来源不等于该规格已确认，已有本机或固定版本证据足够时也不必重复联网。

[soc]: https://www.hiascend.com/en-sg/document/detail/en/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html
[910B1]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910B1.ini
[910B2]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910B2.ini
[910B2C]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910B2C.ini
[910B3]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910B3.ini
[910B4]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910B4.ini
[910B4-1]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910B4-1.ini
[910_9362]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910_9362.ini
[910_9363]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910_9363.ini
[910_9372]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910_9372.ini
[910_9381]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910_9381.ini
[910_9382]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910_9382.ini
[910_9391]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910_9391.ini
[910_9392]: https://github.com/hicann/runtime/blob/8f16f26e162fd995ceb36c7c51d4c65414cc3063/src/platform/platform_config/cann/Ascend910_9392.ini
[titan]: https://github.com/hicann/torchtitan-npu/blob/10977d9d0061e2b6b7f848396698a0061627d4a9/torchtitan_npu/extensions/torchtitan/tools/utils.py#L19-L30
[cloud]: https://github.com/huaweicloud/huaweicloud-skills/blob/bab8206ee7560d0105492c42264651ceefc61033/skills/ai/modelarts/huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md#2-peak-flops-reference
[hccl]: https://www.hiascend.com/doc_center/source/en/canncommercial/850/commlib/hcclug/hcclug_000066.html
[white]: https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13
[cann-bench]: https://gitcode.com/cann/cann-bench/blob/master/docs/hap_thw_model/mc2_a5.md
[msprof]: https://github.com/Ascend/msprof-analyze/blob/master/msprof_analyze/cluster_analyse/cluster_kernels_analysis/operator_mfu/chip_peak_flops.py#L28-L41
[driving]: https://github.com/Ascend/DrivingSDK/blob/27375a9c561578d6aee7270edfac6ae7955942f5/mx_driving/tools/performance_predict/devices_info.csv
[cm]: https://arxiv.org/html/2506.12708v1#S3.SS3.SSS1
