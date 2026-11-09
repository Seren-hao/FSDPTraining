# 性能数据采集

## 概述

FSDPTraining基于 `torch_npu.profiler` 在昇腾设备上采集profiling数据。通过训练YAML中的 `tools.profile` 配置，可在指定训练迭代和指定rank上采集性能数据并导出结果。

## 推荐使用方法

以下给出两种常用配置，将其合并到训练YAML的 `tools` 段中。

1. 初步分析性能时，可以采集rank 0的CPU和NPU活动，查看计算、通信和算子调度情况，配置如下：

    ```yaml
    tools:
      profile:
        enable: true
        profile_type: static
        ranks: [0]
        static_param:
          start_step: 5
          end_step: 6 # 采集[5, 6)，区间左闭右开
          level: level1
          with_cpu: true
          save_path: ./profile_dir
    ```

2. 查看算子内存、调用栈和输入形状时，可开启 `with_stack`、`with_memory` 和 `record_shapes`。这些选项会增加采集数据量和运行开销，配置如下：

    ```yaml
    tools:
      profile:
        enable: true
        profile_type: static
        ranks: [0]
        static_param:
          start_step: 5
          end_step: 6
          level: level1
          with_cpu: true
          with_stack: true
          with_memory: true
          record_shapes: true
          save_path: ./profile_dir_with_stack
    ```

配置后，按对应模型的训练脚本启动即可采集。采集步数按本次Profiler启动后的训练迭代计数，每次优化器更新后推进一次，断点续训时重新计数。start_step为0时会包含模型构建等训练前活动。配置须满足 `0 <= start_step < end_step`，并运行到采集窗口结束。

## 采集参数说明

以下字段均位于 `tools.profile` 下。

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `enable` | bool | `false` | 是否启用profiling |
| `profile_type` | str | `static` | 采集类型，当前昇腾路径支持静态采集 |
| `ranks` | List[int] | `[0]` | 采集的全局rank列表，`[-1]` 表示所有rank |
| `static_param.start_step` | int | `10` | 开始采集的步数，包含该步。`0` 表示从Profiler初始化时开始记录 |
| `static_param.end_step` | int | `11` | 结束采集的步数，不包含该步，须大于start_step |
| `static_param.level` | str | `level1` | NPU采集级别，支持level0、level1和level2 |
| `static_param.with_cpu` | bool | `false` | 是否同时采集CPU活动 |
| `static_param.with_stack` | bool | `false` | 是否记录算子调用栈 |
| `static_param.with_memory` | bool | `false` | 是否采集算子内存分配与释放事件 |
| `static_param.record_shapes` | bool | `false` | 是否记录算子输入形状 |
| `static_param.save_path` | str | `./profiling` | profiling结果保存目录，相对路径以启动时的工作目录为准 |
| `static_param.data_simplification` | bool | `false` | 是否启用NPU采集数据简化模式 |
| `static_param.aic_metrics_type` | str | `PipeUtilization` | AI Core指标类型，支持PipeUtilization和ArithmeticUtilization |
| `static_param.analyse_flag` | bool | `true` | 是否在NPU采集结果导出时执行在线解析 |

## 输出文件

昇腾采集结果写入 `static_param.save_path` 指定的目录，由 `torch_npu.profiler` 按主机名、进程号和时间戳创建采集子目录，命名格式示例如下：

```shell
localhost.localdomain_3687609_20260129150104894_ascend_pt
```

采集并解析后的目录结构示例如下：

```shell
localhost.localdomain_3687609_20260129150104894_ascend_pt
    ├─ASCEND_PROFILER_OUTPUT
    ├─FRAMEWORK
    ├─logs
    └─PROF_000001_20260129150104896_KRPBOALLPQHOIAOA
        ├─device_0
        │  └─data
        ├─host
        │  └─data
        ├─mindstudio_profiler_log
        └─mindstudio_profiler_output
```

设置 `static_param.analyse_flag: false` 时，可在昇腾环境中使用本仓入口离线解析：

```shell
python -m fsdp_training.tools.profiler \
    --profiler-path ./profile_dir \
    --export-type text
```

`--export-type` 支持 `text` 和 `db`，可重复传入以导出两种格式。`--max-process-number` 可指定解析进程数。

## 可视化性能分析

可使用MindStudio Insight导入采集结果进行性能分析，工具部署方法见 [MindStudio Insight安装指南](https://gitcode.com/Ascend/msinsight/blob/master/docs/zh/install_guide/mindstudio_insight_install_guide.md)。

> [!NOTE]
>
> - 更多工具使用方法见 [MindStudio Insight系统调优](https://gitcode.com/Ascend/msinsight/blob/master/docs/zh/user_guide/system_tuning.md#%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E)。
> - 定制化profiling采集与解析可参考《CANN性能调优工具用户指南》的 [性能数据采集和自动解析](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/devaids/Profiling/atlasprofiling_16_0033.html) 章节。
