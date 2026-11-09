# FSDP2

## 背景与挑战

大模型训练的显存开销不仅来自模型参数，还包括梯度、优化器状态、激活值和计算过程中的临时张量。传统数据并行（DDP）在每个进程保存完整的模型状态副本，增加设备数量主要分摊输入数据，不能直接降低每卡保存模型状态所需的显存。因此，当模型状态超出单卡容量时，需要进一步对参数、梯度和优化器状态进行分片。

PyTorch的完全分片数据并行（FSDP）通过在进程间分摊模型状态，在模块计算前用All-Gather聚合所需参数，在反向传播中用Reduce-Scatter规约并切分梯度，使每个进程能够用本地梯度更新自己的参数分片。同时，FSDP将参数组织为通信组，并通过参数预取等方式重叠通信与计算，兼顾显存占用和训练吞吐。

FSDP1采用将一组参数展平、拼接为`FlatParameter`的方式组织通信组。分片后，一个进程持有的是展平张量的一段，原始参数可能在分片边界处被切开。该设计能够批量发起通信，但也带来以下挑战：

- **参数级操作与组合受限**：原本独立的参数被绑定到同一个展平张量中，冻结部分参数、使用不同精度或与其它并行策略组合时，需要处理原始参数与展平存储之间的映射和约束。
- **状态字典与初始化流程复杂**：检查点需要在原始参数名称、形状与展平分片之间转换；导出完整状态还可能引入参数聚合、额外通信和内存开销。若先在每个进程物化完整模型再分片，初始化阶段也可能先于训练遇到内存瓶颈。
- **通信与显存峰值需要共同管理**：计算前临时聚合的完整参数仍会占用显存，提前预取更多模块能够掩盖通信耗时，也会增加同时驻留的参数量。模型状态分片还不能直接消除激活值开销，长序列训练仍需结合重计算或激活卸载等手段。

对于FSDPTraining，分片方案还需要与模块冻结、混合精度、专家并行和分布式检查点组合使用。因此，除了减少模型状态的冗余存储，还需要保留清晰的参数语义，并简化分片参数的操作、初始化与保存恢复流程。相关设计背景可参考 [PyTorch FSDP2官方教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)。

## 解决方案

基于上述局限性，FSDP2移除了`FlatParameter`，使用`DTensor`分别表示各个原始参数，默认沿参数的0维分片，保留原始参数的名称和形状信息。通信仍按模块分组执行，但不再用一个展平参数替代组内所有参数，从而便于操作单个参数，并可直接构建分片状态字典，无需先聚合完整参数。

FSDPTraining在模型构建阶段按 `model.freeze` 冻结匹配模块的参数，在FSDP分片时通过 `MixedPrecisionPolicy` 设置参数计算、梯度规约和前向输出精度，使参数冻结和混合精度配置可以与模块级分片组合使用。

本仓通过检查点状态封装对接PyTorch分布式检查点接口，使用DCP保存并恢复分片状态。开启 `training.init_model_with_meta_device` 时，模型先在meta device上构建，框架在完成分片后物化参数并初始化或加载权重，降低初始化阶段的设备内存占用。

## 使用方法

训练入口为 `fsdp_training/train/trainer.py`，由一份YAML配置文件驱动。启动脚本通过torchrun拉起训练进程，并传入配置文件路径：

```shell
torchrun $DISTRIBUTED_ARGS fsdp_training/train/trainer.py \
    ${config_path}
```

其中，`DISTRIBUTED_ARGS` 为启动脚本中的分布式参数，`config_path` 为模型YAML配置文件路径。可参考 [Toy启动脚本](../../../../examples/toy/finetune_toy.sh) 与 [Toy配置文件](../../../../examples/toy/toy_config.yaml)。

配置文件采用六段式结构，各段职责如下：

| 配置段 | 作用 |
| :--- | :--- |
| `parallel` | FSDP分片、上下文并行和专家并行 |
| `model` | 模型来源、注意力实现、参数冻结和精度 |
| `data` | 数据集、预处理与DataLoader |
| `features` | loss、重计算、激活卸载和分块执行等优化特性 |
| `training` | 优化器、学习率、迭代步数与权重加载/保存 |
| `tools` | 性能采集、内存快照和训练指标 |

各配置段的字段含义见 [训练参数](../_arguments.md)。

### 配置实例

以下使用Toy模型的模块路径，将配置合并到 [Toy配置文件](../../../../examples/toy/toy_config.yaml) 的对应段中，其余配置沿用示例：

```yaml
parallel:
  fully_shard_parallel_size: auto
  fsdp_plan:
    apply_modules:
      - model.layers.{*}
      - model
      - lm_head
    param_dtype: bf16
    reduce_dtype: fp32
    cast_forward_inputs: true
    reshard_after_forward: true
    num_to_forward_prefetch: 1
    num_to_backward_prefetch: 1
    cpu_offload: false

training:
  init_model_with_meta_device: true
```

完成示例要求的环境准备后，从仓库根目录启动：

```shell
bash examples/toy/finetune_toy.sh
```

### 权重转换

FSDPTraining训练入口支持通过 `training.load` 加载HF或DCP权重，格式由 `training.load_format` 指定，或使用 `auto` 根据加载路径识别。保存格式由 `training.save_format` 指定，DCP可保存模型、优化器和随机数等训练状态。

本仓提供HF safetensors与DCP的离线双向转换。以已注册的 `qwen3_5_moe` 转换器为例，将HF权重转换为DCP：

```shell
python -m fsdp_training.checkpoint.offline_converter hf_to_dcp \
    --model_id qwen3_5_moe \
    --hf_dir /path/to/hf_model \
    --dcp_dir /path/to/dcp_model
```

转换后，将 `training.load` 指向DCP输出根目录，并设置 `training.load_format: dcp`。训练后导出HF权重的 `dcp_to_hf` 命令、转换参数和目录要求见 [权重转换](../../tools/checkpoint_converter.md)。

### 注意事项

1. `apply_modules` 和 `hook_modules` 应与模型实际模块路径匹配。非空列表未匹配到任何模块时，常规分片路径会报错。
2. 开启参数预取时，应按模型实际执行顺序组织 `fsdp_plan.apply_modules`，以便建立前向与反向预取关系。
3. 当 `fully_shard_parallel_size: 1` 且 `training.init_model_with_meta_device: false` 时，训练入口使用DDP。
4. 使用meta初始化时，框架在分片后物化参数。若同时设置 `training.load_rank0_and_broadcast: true`，必须提供 `training.load`。
5. 加载HF权重时，`training.no_load_optim` 和 `training.no_load_rng` 均需设为 `true`。保存HF权重时，`training.no_save_optim` 和 `training.no_save_rng` 均需设为 `true`；保存优化器或随机数状态时，框架使用DCP。
6. 专家参数的分片配置与普通FSDP分片计划分别设置，配置方法见 [专家并行](./expert_parallel.md)。
