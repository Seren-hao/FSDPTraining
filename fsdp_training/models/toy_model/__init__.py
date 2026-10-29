from transformers import AutoConfig

from .configuration_toy import ToyConfig

AutoConfig.register("toy", ToyConfig)
