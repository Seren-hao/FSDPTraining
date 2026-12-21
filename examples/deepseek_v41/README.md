# DeepSeek-V4.1-Flash 训练指南

## 环境安装

### CANN

参照 [CANN 安装指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/softwareinst/instg/instg_0000.html) 安装配套驱动、固件和 CANN 9.3.0（Toolkit、ops、NNAL），加载环境变量。

DeepSeek-V4.1-Flash模型所需的融合算子依赖于较新版本的CANN包，建议使用昇腾社区发布的[Weekly版本](https://www.hiascend.com/cann/download?versionId=841&ids=d806%2Ch0501%2Ch0601%2Ch0703&currentTab=1)

```bash
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

### Python 环境

```bash
conda create -n fsdptrain python=3.12 setuptools wheel cmake pybind11 -y
conda activate fsdptrain
pip install torch==2.10.0 torch-npu==2.10.0.post7 torchvision==0.25.0 torchao==0.18.0
# 低精训练依赖torchao_ascend
pip install --no-deps https://ascend.devcloud.huaweicloud.com/pypi/nightly/torchao-ascend/torchao_ascend-0.18.0.dev20261129160855-py3-none-any.whl
```

### Triton-Ascend

```bash
pip install triton-ascend --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
```

### FSDPTraining

```bash
git clone https://gitcode.com/Ascend/FSDPTraining.git ./FSDPTraining
pip install -e ./FSDPTraining
```

### FSDPTurbo

```bash
git clone https://gitcode.com/Ascend/FSDPTurbo.git ./FSDPTurbo
pip install -e ./FSDPTurbo
```

### MindSpeed-Ops

```bash
git clone --recursive https://gitcode.com/Ascend/MindSpeed-Ops.git ./MindSpeed-Ops
pip install -e ./MindSpeed-Ops --no-build-isolation --no-deps
```

### DeepGEMM

```bash
git clone --recursive https://github.com/deepseek-ai/DeepGEMM-Ascend.git ./DeepGEMM-Ascend
pip install tree-sitter tree-sitter-cpp
pip install ./DeepGEMM-Ascend --no-build-isolation
```

## 4K预训练

训练配置文件参考[config_4k_A5_fp8.yaml](./config_4k_A5_fp8.yaml) ，使用 [40 层全参模型](./model_config/config.json)，每个 MoE 层有 384 个路由专家。

默认使用 16 机 128 卡（A5，每机 8 卡），采用 MXFP8 量化，序列长度为 4096，权重采用随机初始化。拉起训练前，需要按照实际情况修改以下路径。

| 字段 | 用途 | 默认路径 |
| --- | --- | --- |
| `model.model_name_or_path` | 包含分词器的模型目录 | `./DSV41/models/DeepSeek-V4.1-Flash` |
| `data.dataset_param.basic_parameters.dataset` | 包含 `messages` 和 `images` 的图文数据集 | `./DSV41/datasets/mock/mock_data_pic_num_2_textlen_4096.jsonl` |

拉起命令可以参考以下示例，需要将ip列表替换为实际使用的机器ip，第一个ip自动识别为主节点。在 16 台机器的源码存放目录执行相同命令，保持 IP 顺序一致。

```bash
cd ./FSDPTraining
ips=(
  192.168.0.1  192.168.0.2  192.168.0.3  192.168.0.4
  192.168.0.5  192.168.0.6  192.168.0.7  192.168.0.8
  192.168.0.9  192.168.0.10 192.168.0.11 192.168.0.12
  192.168.0.13 192.168.0.14 192.168.0.15 192.168.0.16
)
bash examples/deepseek_v41/run.sh "${ips[*]}"
```

## 性能验证

以下两个用例测试 **MoE 专家负载强制均衡** 时的训练性能。两份配置均设置 `parallel.ep_plan.fixed_router: true`，按轮询方式将 token 均匀分配给各专家。


### 4K减参预训练

训练配置文件参考[config_4k_16p_A5_fp8.yaml](../../tests/poc/deepseek_v41/config_4k_16p_A5_fp8.yaml) 使用 40 层减参模型，每个 MoE 层有 48 个路由专家。默认使用 2 机 16 卡进行训练。拉起训练前，需要修改配置文件中的`model_name_or_path` 和 `dataset` 路径

拉起命令可以参考以下示例，将主节点 IP 放在首位，在两台机器的源码存放目录执行相同命令。

```bash
cd ./FSDPTraining
bash tests/poc/deepseek_v41/run.sh "192.168.0.1 192.168.0.2"
```

### 4K全参预训练

训练配置文件参考[config_4k_128p_A5_fp8.yaml](../../tests/poc/deepseek_v41/config_4k_128p_A5_fp8.yaml) 使用 40 层全参模型，每个 MoE 层有 384 个路由专家。默认使用 16 机 128 卡进行训练。拉起训练前，需要修改配置文件中的`model_name_or_path` 和 `dataset` 路径

拉起命令可以参考以下示例，通过 `CONFIG_FILE` 指定 128 卡性能验证配置，并按主节点在前的顺序替换示例 IP，在 16 台机器上执行相同命令。

```bash
cd ./FSDPTraining
ips=(
  192.168.0.1  192.168.0.2  192.168.0.3  192.168.0.4
  192.168.0.5  192.168.0.6  192.168.0.7  192.168.0.8
  192.168.0.9  192.168.0.10 192.168.0.11 192.168.0.12
  192.168.0.13 192.168.0.14 192.168.0.15 192.168.0.16
)
CONFIG_FILE=tests/poc/deepseek_v41/config_4k_128p_A5_fp8.yaml \
bash tests/poc/deepseek_v41/run.sh "${ips[*]}"
```
