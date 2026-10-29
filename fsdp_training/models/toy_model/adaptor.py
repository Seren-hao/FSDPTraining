from fsdp_training.models.base_model import WeightInitMixin, BaseModel
from fsdp_training.utils.register import model_register

from .modeling_toy import ToyForConditionalGeneration


@model_register.register("toy_model")
class TrainingToyForForConditionalGeneration(
    ToyForConditionalGeneration, BaseModel, WeightInitMixin
):
    """
    Training version of the ToyForConditionalGeneration model with weight initialization support.
    `WeightInitMixin` provides methods for initializing model weights if required. This class can be used for training the toy model with custom weight initialization.
    `BaseModel` provides an abstract base class for model loading and configuration handling if original model is not available. This class can be used to load the model from a configuration file or a pre-trained checkpoint.
    """

    @classmethod
    def from_pretrained(cls, config, **kwargs):
        return cls._from_config(config, **kwargs)

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)
