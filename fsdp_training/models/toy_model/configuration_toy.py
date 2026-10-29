from transformers.configuration_utils import PretrainedConfig


class ToyConfig(PretrainedConfig):
    """Configuration for the toy MoE causal LM in ``modeling_toy.py``."""

    model_type = "toy"

    def __init__(
        self,
        vocab_size: int = 1024,
        hidden_size: int = 256,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        attention_dropout: float = 0.0,
        rms_norm_eps: float = 1e-6,
        num_experts: int = 16,
        num_experts_per_tok: int = 2,
        moe_intermediate_size: int = 512,
        hidden_act: str = "silu",
        pad_token_id: int = 0,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.attention_dropout = attention_dropout
        self.rms_norm_eps = rms_norm_eps
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.hidden_act = hidden_act
