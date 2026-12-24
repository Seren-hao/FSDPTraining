from dataclasses import dataclass, field
from typing import List, Literal, Optional, Union, Callable
from pydantic import Field
import logging
import torch

from fsdp_training import envs
from fsdp_training.utils.device import IS_NPU_AVAILABLE
from fsdp_training.config.arguments.base_args import BaseArguments

logger = logging.getLogger(__name__)


class FSDPPlanConfig(BaseArguments):
    """Configuration for Fully Sharded Data Parallelism (FSDP) plan."""
    ignored_modules: List[str] = field(default_factory=list)
    apply_modules: List[str] = field(default_factory=list)

    # mp_policy settings
    param_dtype: Optional[str] = None
    reduce_dtype: Optional[str] = None
    output_dtype: Optional[str] = None
    cast_forward_inputs: bool = True
    reshard_after_forward: bool = True

    # prefetch settings
    num_to_forward_prefetch: Optional[int] = 0
    num_to_backward_prefetch: Optional[int] = 0
    # Turbo reads this field for expert prefetch. Training does not install
    # the MoE-input gradient hooks, so only the standard scheduling is supported.
    backward_prefetch_on_moe_input: Literal[False] = False

    # pregather settings
    pregather: bool = False

    # fsdp2 hook manager
    hook_modules: Optional[List[str]] = None

    cpu_offload: bool = False

    # FSDP implementation strategy
    # 'custom': Use FSDPTurbo custom FSDP implementation
    # 'native': Use PyTorch native FSDP implementation (default)
    fsdp_implementation: Literal["custom", "native"] = "native"


class TPPlanConfig(BaseArguments):
    """Configuration for Tensor Parallelism (TP) plan."""
    colwise_parallel: List[str] = field(default_factory=list)
    rowwise_parallel: List[str] = field(default_factory=list)
    sequence_parallel: List[str] = field(default_factory=list)


class MoonEPConfig(BaseArguments):
    """MoonEP symmetric-memory EP communication, memory and static-shape options."""
    num_sms: int = Field(default=32, gt=0)
    token_padding: int = Field(default=128, gt=0)
    comm_stream_priority: int = -1
    async_finish: bool = False
    tokens_per_rank: Optional[int] = Field(default=None, gt=0)
    top_k: Optional[int] = Field(default=None, gt=0)
    recompute_dispatch: bool = False
    validate_plan_invariants: bool = False
    shmem_ip_port: Optional[str] = None
    shmem_stream_barrier: bool = True
    trace_enabled: bool = False
    trace_sync_enabled: bool = False
    vmm_probe_enabled: bool = False
    npu_async_comm: bool = False
    dispatch_use_udma: bool = False
    combine_use_udma: bool = False
    prefetch_use_udma: bool = False
    grad_reduce_use_udma: bool = False


class EPPlanConfig(BaseArguments):
    """Configuration for Expert Parallelism (EP) plan for MoE models."""
    apply_modules: List[str] = field(default_factory=list)
    dispatcher: Union[Literal["all2all", "allgather", "mc2", "domino", "chunkmoe", "moonep"], Callable, str] = None
    fixed_router: bool = False
    apply_efsdp_modules: List[str] = field(default_factory=list)
    moonep_config: MoonEPConfig = field(default_factory=MoonEPConfig)
    use_npu_fused_ops: bool = True
    # Gradient divide factor for expert HSDP. When unset (None) it is
    # computed in the config validation as ep * edp * efsdp.
    gradient_divide_factor: Optional[float] = None
    enable_efsdp_prefetch: bool = True
    use_fused_ops: bool = True
    use_swiglu: bool = True
    reuse_dispatch_splits: bool = field(
        default=False,
        metadata={"help": "Reuse forward routing metadata during Turbo MoE checkpoint replay."},
    )

    # Fixed chunk count takes precedence over token-based chunk size. Zero
    # disables that mode; with both zero, execute one chunk.
    moe_chunk_size: int = field(
        default=0,
        metadata={"help": "Chunk size for chunked MoE dispatch; 0 means no chunking (the whole token sequence is one chunk)."}
    )
    moe_num_chunks: int = field(
        default=0,
        metadata={"help": "Fixed number of chunks for chunked MoE dispatch; chunk length is derived as ceil(num_tokens / moe_num_chunks) and tail chunks are padded empty so every EP rank has the same chunk count. 0 means disabled; mutually exclusive with moe_chunk_size."}
    )
    chunk_moe_recompute: bool = field(
        default=False,
        metadata={"help": "Whether to enable Gradient Checkpointing (Activation Recomputation)."}
    )
    enable_ep_balance: bool = field(
        default=False,
        metadata={"help": "Whether apply ep balance strategy"}
    )
    max_dup_experts_num: int = field(
        default=2,
        metadata={"help": "max dup experts num"},
    )

    def model_post_init(self, __context):
        if self.moe_chunk_size > 0 and self.moe_num_chunks > 0:
            logger.warning(
                "moe_chunk_size (%s) and moe_num_chunks (%s) are both set; "
                "moe_num_chunks takes precedence and moe_chunk_size is ignored.",
                self.moe_chunk_size, self.moe_num_chunks,
            )
        if self.max_dup_experts_num < 0:
            raise ValueError("max_dup_experts_num must be non-negative.")
        if self.enable_ep_balance and self.dispatcher not in ("all2all", "allgather"):
            raise ValueError("EP balance only supports all2all, allgather dispatchers.")


class VPPlanConfig(BaseArguments):
    """Embedding modules managed by vocabulary parallelism."""
    apply_modules: List[str] = field(default_factory=list)
    host_by_cpu: bool = False
    dedup: bool = True
    prefetch: bool = False
    prefetch_split: bool = False
    async_offload: bool = True
    device_merge: bool = True
    device_sort: bool = False


def validate_host_vocab_load_broadcast(
    vp_plan: Optional[VPPlanConfig],
    *,
    load_rank0_and_broadcast: bool,
    section: Literal["training", "inference"],
) -> None:
    """Reject rank 0 broadcast loading when host vocabulary parallelism is enabled."""
    if load_rank0_and_broadcast and vp_plan is not None and getattr(vp_plan, "host_by_cpu", False):
        raise ValueError(
            "Host vocabulary parallelism does not support loading with rank-0 broadcast. "
            f"Set {section}.load_rank0_and_broadcast to false."
        )


class ParallelArguments(BaseArguments):
    split_comm_groups: bool = field(
        default=False,
        metadata={"help": "Create independent process groups for all parallel mesh dimensions and flattened domains, preserving rank layout."},
    )
    data_parallel_size: Optional[int] = field(
        default=None,
        metadata={"help": "Size of data parallelism. If None, calculated automatically."}
    )

    fully_shard_parallel_size: Union[str, int] = field(
        default="auto",
        metadata={"help": "Fully Sharded Data Parallel size. (Sharding parameters)"}
    )

    vocab_parallel_embeddings: List[str] = field(default_factory=list)
    fsdp_plan: FSDPPlanConfig = field(default_factory=FSDPPlanConfig)

    tensor_parallel_size: int = field(
        default=1,
        metadata={"help": "Tensor Parallel size. (Cols/Rows splitting)"}
    )
    tp_plan: TPPlanConfig = field(default_factory=TPPlanConfig)

    ring_attention_size: int = 1 # Size for Ring Attention
    ulysses_parallel_size: int = 1 # Size for Ulysses parallelism
    # Size of the orthogonal CP group used to all-gather K/V after Ulysses.
    # Total context parallel size is ulysses_parallel_size * kvallgather_parallel_size.
    # Ring attention is intentionally not combined with kvallgather (mutually exclusive).
    kvallgather_parallel_size: int = 1
    expert_parallel_size: int = field(
        default=1,
        metadata={"help": "Expert Parallel size for MoE models."}
    )
    expert_fully_shard_parallel_size: int = field(
        default=None,
        metadata={"help": "FSDP size inside Expert Parallel groups."}
    )
    expert_data_parallel_size: int = field(
        default=1,
        metadata={"help": "Expert Data Parallel size for MoE models."}
    )
    ep_plan: EPPlanConfig = field(default_factory=EPPlanConfig)

    vocab_parallel_size: int = 1
    vp_plan: Optional[VPPlanConfig] = None

    def model_post_init(self, __context):
        self.local_rank = envs.get("LOCAL_RANK", required=True)
        self.global_rank = envs.get("RANK", required=True)
        self.world_size = envs.get("WORLD_SIZE", required=True)

        if self.fully_shard_parallel_size == "auto":
            # If -1, use all remaining processes after tensor parallelism for FSDP
            self.fully_shard_parallel_size = self.world_size // self.tensor_parallel_size
        else:
            self.fully_shard_parallel_size = int(self.fully_shard_parallel_size)

        if self.expert_fully_shard_parallel_size is None:
            self.expert_fully_shard_parallel_size = self.world_size // (self.expert_parallel_size * self.expert_data_parallel_size)

        if (
            self.world_size
            % (
                self.tensor_parallel_size
                * self.ring_attention_size
                * self.ulysses_parallel_size
                * self.kvallgather_parallel_size
            )
            != 0
        ):
            raise ValueError(
                f"World size should be a multiple of tensor_parallel_size: {self.tensor_parallel_size}, "
                f"ulysses_parallel_size: {self.ulysses_parallel_size}, "
                f"kvallgather_parallel_size: {self.kvallgather_parallel_size}, "
                f"ring_attention_size: {self.ring_attention_size}."
            )
        if (
            self.world_size
            % (
                self.tensor_parallel_size
                * self.fully_shard_parallel_size
            )
            != 0
        ):
            raise ValueError(
                f"World size should be a multiple of tensor_parallel_size: {self.tensor_parallel_size}, fully_shard_parallel_size: {self.fully_shard_parallel_size}."
            )

        dp_size = self.world_size // (
            self.tensor_parallel_size
            * self.ring_attention_size
            * self.ulysses_parallel_size
            * self.kvallgather_parallel_size
        )
        if self.data_parallel_size is None:
            self.data_parallel_size = dp_size

        if self.data_parallel_size != dp_size:
            raise ValueError(
                f"data_parallel_size should match world_size / (tp * ulysses * kvallgather * ring): "
                f"tp={self.tensor_parallel_size}, ulysses={self.ulysses_parallel_size}, "
                f"kvallgather={self.kvallgather_parallel_size}, ring={self.ring_attention_size}."
            )

        cp_size = self.ring_attention_size * self.ulysses_parallel_size * self.kvallgather_parallel_size
        if self.fully_shard_parallel_size < cp_size:
            raise ValueError("fully_shard_parallel_size should be >= ring_attention_size * ulysses_parallel_size * kvallgather_parallel_size.")

        # Treat the legacy embedding list as a device VP plan, defaulting to full-world VP.
        if self.vp_plan is None and self.vocab_parallel_embeddings:
            self.vp_plan = VPPlanConfig(apply_modules=self.vocab_parallel_embeddings)
            if "vocab_parallel_size" not in self.model_fields_set:
                self.vocab_parallel_size = self.world_size

        if self.vocab_parallel_size < 1 or self.world_size % self.vocab_parallel_size:
            raise ValueError(
                f"vocab_parallel_size ({self.vocab_parallel_size}) must be a positive divisor "
                f"of world_size ({self.world_size})."
            )
        vp_targets = self.vp_plan.apply_modules if self.vp_plan else []
        if self.vocab_parallel_size == 1 or not vp_targets:
            if self.global_rank == 0 and (self.vocab_parallel_size > 1 or vp_targets):
                logger.warning(
                    "Skipping the embedding VP plan: vocab_parallel_size=%d, apply_modules=%s. "
                    "The embedding plan requires a size greater than one and at least one target module.",
                    self.vocab_parallel_size, vp_targets,
                )
            self.vp_plan = None
        elif self.fully_shard_parallel_size == 1:
            raise ValueError("VP requires fully_shard_parallel_size > 1.")
        elif not self.vp_plan.host_by_cpu and (self.vp_plan.prefetch or self.vp_plan.prefetch_split):
            raise ValueError("VP prefetch and prefetch_split require host_by_cpu.")

        if self.fully_shard_parallel_size % cp_size != 0:
            raise ValueError("fully_shard_parallel_size should be divisible by ring_attention_size * ulysses_parallel_size * kvallgather_parallel_size.")
        if self.tensor_parallel_size != 1:
            raise ValueError("Tensor parallel size not supported yet.")
        if self.ring_attention_size != 1 and not IS_NPU_AVAILABLE:
            raise ValueError("Ring Attention only support on NPU.")
        if self.kvallgather_parallel_size != 1 and self.ring_attention_size != 1:
            raise ValueError("KV AllGather does not support Ring Attention; should set ring_attention_size=1.")

        # edp=1 → FSDP；edp>1 → HSDP
        if self.world_size % (self.expert_fully_shard_parallel_size * self.expert_parallel_size * self.expert_data_parallel_size) != 0:
            raise ValueError(
                f"world_size({self.world_size}) must be divisible by "
                f"expert_fully_shard_parallel_size({self.expert_fully_shard_parallel_size}) * "
                f"expert_parallel_size({self.expert_parallel_size}). "
                f"expert_data_parallel_size({self.expert_data_parallel_size}). "
                f"This is required for constructing the EP mesh ('edp', 'efsdp', 'ep')."
            )
        if self.expert_data_parallel_size > 1 and self.expert_fully_shard_parallel_size > 1:
            if self.expert_parallel_size == 1:
                raise ValueError(
                    f"HSDP mode requires expert_parallel_size > 1, "
                    f"got {self.expert_parallel_size}"
                )
        if self.ep_plan is not None and self.ep_plan.dispatcher == "moonep":
            if self.expert_parallel_size <= 1:
                raise ValueError("MoonEP requires expert_parallel_size > 1.")
            if self.expert_fully_shard_parallel_size == 1 and self.ep_plan.apply_efsdp_modules:
                raise ValueError(
                    "MoonEP with expert_fully_shard_parallel_size=1 owns expert weights directly; "
                    f"leave ep_plan.apply_efsdp_modules empty (got {self.ep_plan.apply_efsdp_modules})."
                )
