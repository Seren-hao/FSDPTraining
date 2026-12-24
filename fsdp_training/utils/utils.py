import logging
from typing import Dict, Any, Optional
import time

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard

from fsdp_training.distributed.parallel_state import get_parallel_state
from fsdp_training.utils.device import (
    get_memory_reserved,
    get_max_memory_reserved,
    get_memory_allocated,
    get_max_memory_allocated,
)
from fsdp_training.log import print_rank

from .constants import AVG_PER_STEP_TOKEN_NUM, GLOBAL_STEP_TOKEN_NUM
from .device import get_device_type, get_torch_device, is_cpu_dtensor


logger = logging.getLogger(__name__)


def _collect_preserved_param_ids(model: torch.nn.Module) -> set[int]:
    """Collect parameter ids owned by external device allocators (e.g., MoonEP VMM)."""
    preserved: set[int] = set()
    hooks = getattr(model, "_preserve_on_to_empty", None)
    if hooks is not None:
        items = hooks() if callable(hooks) else hooks
        for item in items:
            params = item() if callable(item) else (item,)
            for param in params:
                if param is not None:
                    preserved.add(id(param))
    runtime = getattr(model, "_moonep_runtime", None)
    if runtime is not None and not getattr(runtime, "fsdp_owned_weights", False):
        projections = getattr(runtime, "projections", None)
        if callable(projections):
            for proj in projections():
                param = getattr(proj, "parameter", None)
                if param is not None:
                    preserved.add(id(param))
    return preserved


def to_empty_if_needed(
    model,
    device: torch.device | str | int | None,
    recurse: bool = True,
    only_meta: bool = False,
    buffer_device: torch.device | str | int | None = None,
):
    """Move parameters/buffers toward ``device`` without copying storage when already there.

    Args:
        device: Target device for parameters.
        recurse: Whether to descend into submodules.
        only_meta: True handles only meta tensors (build-time weight-loading
            flow); False handles every wrong-device parameter (pre-training
            FSDP2 materialization flow).
        buffer_device: Buffer placement policy. ``None`` (default) is the
            legacy policy: CPU buffers move to ``get_device_type()`` regardless
            of ``device`` (FSDP2 CPU-offload keeps buffers such as RoPE
            ``inv_freq`` on the compute device); other buffers stay. A concrete
            device materializes/moves meta or wrong-device buffers to it.

    Behavior Scenarios (ACC = accelerator returned by ``get_device_type()``):
        Scenario 1: Meta initialization + CPU offload (e.g., FSDP2 with offload_to_cpu=True)
            defaults: only_meta=False, buffer_device=None
        -------------------------------------------------------------------------
          - Parameters:               Meta => CPU
          - Buffers:                  ACC => ACC (meta buffers stay meta)
          - Tensors(eg. inv_freq):    CPU => ACC

        Scenario 2: Meta initialization only (no CPU offload)
            defaults: only_meta=False, buffer_device=None
        -------------------------------------------------------------------------
          - Parameters:               Meta => ACC
          - Buffers:                  ACC => ACC (meta buffers stay meta)
          - Tensors(eg. inv_freq):    CPU => ACC

        Scenario 3: Build-time weight loading (e.g., ``setup_module_weights``)
            only_meta=True, buffer_device=device
        -------------------------------------------------------------------------
          - Meta Parameters:          Meta => device (default CPU)
          - Meta Buffers:             Meta => device
          - Non-meta tensors:         untouched (same object, no copy)
    """
    device = torch.empty((), device=device).device
    preserved_param_ids = _collect_preserved_param_ids(model)

    def _replace_tensor(t):
        if id(t) in preserved_param_ids:
            return t
        if is_cpu_dtensor(t):
            return torch.empty_like(t, device="cpu") if t.is_meta else t
        # Case 1: This is a trainable parameter (subclass of torch.Tensor with requires_grad)
        if isinstance(t, torch.nn.Parameter):
            if only_meta and not t.is_meta:
                return t
            return torch.empty_like(t, device=device) if t.device != device else t
        # Case 2: This is a buffer or regular tensor (non-parameter)
        if buffer_device is None:
            # Legacy policy: we do not offload buffer to cpu when enable FSDP2 offload_to_cpu function.
            return t.to(device=get_device_type()) if t.device == torch.device('cpu') else t
        if only_meta and not t.is_meta:
            return t
        buffer_target = torch.empty((), device=buffer_device).device
        return torch.empty_like(t, device=buffer_target) if t.device != buffer_target else t

    return model._apply(_replace_tensor, recurse=recurse)


def tensor_to_dtensor(t: torch.Tensor, device_mesh, placements):
    """Convert a full tensor replicated on each mesh rank to the target DTensor layout."""
    replicate = [Replicate() for _ in range(device_mesh.ndim)]
    # Wrap each rank's full local tensor as a replicated DTensor without changing its data layout.
    ori_dtensor = DTensor.from_local(local_tensor=t, device_mesh=device_mesh, placements=replicate)
    # Convert the replicated DTensor to the requested placements.
    new_dtensor = ori_dtensor.redistribute(device_mesh=device_mesh, placements=placements)
    return new_dtensor


def tensor_to_dtensor_local(t: torch.Tensor, device_mesh, placements):
    """Extract the current rank's local shard from a full tensor."""
    coordinate = device_mesh.get_coordinate()
    for mesh_dim, placement in enumerate(placements):
        if isinstance(placement, Shard):
            # Split the full tensor and select the current rank's shard.
            t = placement._replicate_to_shard(t, device_mesh, mesh_dim, coordinate[mesh_dim])
    return t


def _precreate_dtensor_rng_tracker(model, seed: Optional[int] = None):
    """Pre-create the DTensor RNG tracker so that DTensor random ops never
    trigger a world-group collective during weight initialization.

    Background: after ``fully_shard``, parameters are ``DTensor``s. In-place
    random init ops such as ``module.weight.data.normal_()`` go through
    DTensor dispatch (``torch.distributed.tensor._dispatch.OpDispatcher``).
    On the first DTensor random op, torch lazily constructs the global
    ``OffsetBasedRNGTracker`` with ``run_state_sync=True`` (default), whose
    constructor executes ``dist.broadcast(rng_state, 0)`` on the *default*
    (world) process group (see ``torch/distributed/tensor/_random.py``).
    That broadcast blocks until every world rank reaches its first DTensor
    random op, so any straggler or interleaving with other world-group
    collectives (checkpoint broadcast, barriers, ...) deadlocks the cluster;
    large clusters make this window likely to be hit.

    Constructing the tracker here with ``manual_seed`` uses
    ``run_state_sync=False`` (no broadcast) and seeds it with a rank-agreed
    value, keeping torch's per-shard RNG offset semantics (replicas of the
    same shard stay identical, distinct shards get distinct random streams).

    Args:
        model: Model whose DTensor params provide the device mesh.
        seed: Rank-agreed base seed. Must be identical on all ranks
            (e.g. the training ``seed`` config). Defaults to
            ``torch.initial_seed()`` (only valid if all ranks seeded
            identically, e.g. via ``seed_all``).
    """
    try:
        from torch.distributed.tensor import _random as dtensor_random
    except ImportError:
        try:
            from torch.distributed._tensor import _random as dtensor_random  # torch < 2.7
        except ImportError:
            return
    if dtensor_random._rng_tracker is not None:
        # Already created elsewhere (possibly by another sub-model); reuse it.
        return
    dtensor_param = next(
        (p for p in model.parameters() if isinstance(p, DTensor)), None
    )
    if dtensor_param is None:
        return
    if not dtensor_random.is_rng_supported_mesh(dtensor_param.device_mesh):
        return
    if seed is None:
        seed = torch.initial_seed()
    # manual_seed creates OffsetBasedRNGTracker(mesh, run_state_sync=False)
    # and sets the parallel seed: no broadcast, deterministic shard offsets.
    dtensor_random.manual_seed(seed, dtensor_param.device_mesh)
    print_rank(
        logger.info,
        f"[DTensorRNG] Pre-created DTensor RNG tracker before weight init "
        f"(seed={seed}, no world-group broadcast).",
    )


def init_model_weights(model, seed: Optional[int] = None):
    post_init_parameters = []

    def _pre_init_weights():
        # Find the parameters that cannot be initialized with Dtensor type, restore full_tensor, and then shard after initialization is complete
        for name, module in model.named_modules():
            setattr(module, "_is_initialized", False)
            if getattr(module, "_is_hf_initialized", False):
                module._is_hf_initialized = False
            parameter_name = None
            if isinstance(module, torch.nn.Embedding) and module.padding_idx is not None:
                parameter_name = "weight"
            elif isinstance(getattr(module, "A_log", None), DTensor):
                parameter_name = "A_log"
            if parameter_name is not None:
                parameter = getattr(module, parameter_name)
                post_init_parameters.append([name, parameter_name, parameter.data.device_mesh, parameter.data.placements])
                full_weight = torch.empty(parameter.data.shape, device=parameter.device, dtype=parameter.data.dtype)
                setattr(module, parameter_name, torch.nn.Parameter(full_weight, requires_grad=parameter.requires_grad))

    def _post_init_weights():
        if not post_init_parameters:
            return

        for post_init_name, parameter_name, device_mesh, placements in post_init_parameters:
            for name, module in model.named_modules():
                if name != post_init_name:
                    continue
                parameter = getattr(module, parameter_name)
                dtensor = tensor_to_dtensor(parameter.data, device_mesh, placements)
                setattr(module, parameter_name, torch.nn.Parameter(dtensor, requires_grad=parameter.requires_grad))

    _precreate_dtensor_rng_tracker(model, seed)
    _pre_init_weights()
    model.init_weights()
    _post_init_weights()


def move_to_device(batch: Dict[str, Any], float_dtype: str = None, non_blocking=False):
    new_batch = dict()
    device = torch.device(get_device_type(), torch.accelerator.current_device())
    for k, v in batch.items():
        if k in [AVG_PER_STEP_TOKEN_NUM, GLOBAL_STEP_TOKEN_NUM]:
            new_batch[k] = v.to(device=device, non_blocking=non_blocking)
        elif isinstance(v, torch.Tensor):
            dtype = float_dtype if torch.is_floating_point(v) else None
            new_batch[k] = v.to(device=device, dtype=dtype, non_blocking=non_blocking)
        elif isinstance(v, list) and all(isinstance(t, torch.Tensor) for t in v):
            new_batch[k] = [t.to(device=device,
                            dtype=float_dtype if torch.is_floating_point(t) else None, non_blocking=non_blocking)
                        for t in v]
        elif isinstance(v, list):
            # Preserve structured inputs such as ImageInput lists; the model moves their tensors.
            new_batch[k] = v
        elif isinstance(v, dict):
            new_batch[k] = move_to_device(v, float_dtype=float_dtype, non_blocking=non_blocking)
        elif isinstance(v, (bool, int, float, str)) or v is None:
            new_batch[k] = v
    return new_batch


def get_time(barrier=False):
    if barrier:
        torch.distributed.barrier()
    get_torch_device().synchronize()
    return time.time()


def is_npu_available():
    try:
        import torch_npu
        return torch_npu.npu.is_available()
    except ImportError:
        return False


def configure_hsdp_gradient_sync(model, is_last_step: bool):
    """
    Configure gradient synchronization strategy for HSDP (Hierarchical Sharded Data Parallel).

    In HSDP sharding, by default, gradients are AllReduced across different FSDP domains
    during every backward pass. However, this is redundant as synchronization is only
    required once before `optimizer.step`.

    This function optimizes communication overhead by controlling:
    1. set_requires_all_reduce: Sets if the module should all-reduce gradients.
        This can be used to implement gradient accumulation with only reduce-scatter but not all-reduce for HSDP.
    2. set_is_last_backward: Sets whether the next backward is the last one. On the last backward,
        FSDP waits on pending gradient reduction and clears internal data data structures for backward prefetching.
        This can be useful for microbatching.

    Args:
        model: The model wrapped with fully_shard (FSDP2).
        is_last_step (bool): Whether the current step is the last in the gradient accumulation cycle.
    """
    model.set_is_last_backward(is_last_step)
    model.set_requires_all_reduce(is_last_step)


def report_memory(name):
    """Simple memory report."""
    mega_bytes = 1024.0 * 1024.0
    string = name + ' memory (MB)'
    string += ' | allocated: {}'.format(
        get_memory_allocated() / mega_bytes)
    string += ' | max allocated: {}'.format(
        get_max_memory_allocated() / mega_bytes)
    string += ' | reserved: {}'.format(
        get_memory_reserved() / mega_bytes)
    string += ' | max reserved: {}'.format(
        get_max_memory_reserved() / mega_bytes)
    if get_parallel_state().get_dp_rank() == 0:
        print("[Rank {}] {}".format(torch.distributed.get_rank(), string),
            flush=True)
