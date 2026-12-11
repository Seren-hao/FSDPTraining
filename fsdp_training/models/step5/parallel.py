# Copyright 2026 Huawei Technologies Co., Ltd.
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Step5 mixed-precision FSDP and prefetch on Training-owned meshes."""

from dataclasses import replace

from fsdp_turbo.distributed.fine_grained_fully_shard import get_fsdp_strategy
from fsdp_turbo.distributed.fully_shard_parallel import fully_shard_parallel as turbo_fsdp
from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig as TurboFSDPPlan
from fsdp_turbo.models.step.step5 import configure_step5_fsdp_plan
from fsdp_turbo.utils.str_match import module_name_match
from fsdp_training.distributed.parallel_state import get_parallel_state


def _step5_fsdp_plan(model, fsdp):
    """Keep decoder FP32 children out of the dense FSDP and prefetch groups."""
    if fsdp.ignored_modules:
        raise ValueError("Step5 manages FP32 module ownership; leave parallel.fsdp_plan.ignored_modules empty")

    plan = TurboFSDPPlan(
        apply_modules={name: {"reshard_after_forward": fsdp.reshard_after_forward} for name in fsdp.apply_modules},
        param_dtype=fsdp.param_dtype, reduce_dtype=fsdp.reduce_dtype, output_dtype=fsdp.output_dtype,
        cast_forward_inputs=fsdp.cast_forward_inputs, cpu_offload=fsdp.cpu_offload,
        fsdp_implementation=fsdp.fsdp_implementation, hook_modules=fsdp.hook_modules,
        num_to_forward_prefetch=fsdp.num_to_forward_prefetch,
        num_to_backward_prefetch=fsdp.num_to_backward_prefetch,
    )
    configure_step5_fsdp_plan(plan)
    children = {}
    for name, settings in list(plan.apply_modules.items()):
        if "mp_policy" in settings:
            settings["reshard_after_forward"] = fsdp.reshard_after_forward
            if name.startswith("model.layers.{*}."):
                children[name] = plan.apply_modules.pop(name)

    order = (fsdp.model_extra or {}).get("prefetch_modules")
    if order is not None:
        if not isinstance(order, list) or any(not isinstance(pattern, str) for pattern in order):
            raise ValueError("Step5 prefetch_modules must be a list of apply_modules patterns")
        # The shared EP applier removes EFSDP targets from dense apply_modules.
        expert_names = [name for name, module in model.named_modules() if hasattr(module, "local_expert_indices")]
        dense_order = [
            pattern for pattern in order
            if pattern in plan.apply_modules or not any(module_name_match(pattern, name) for name in expert_names)
        ]
        dense_order.extend(name for name in plan.apply_modules if name not in fsdp.apply_modules and name not in order)
        if sorted(dense_order) != sorted(plan.apply_modules):
            raise ValueError("Step5 prefetch_modules must cover each dense apply_modules pattern once")
        plan.prefetch_modules = dense_order
    return plan, children


def _validate_mxfp8_experts(model, fsdp):
    if not getattr(model.config, "_step5_training_mxfp8", False):
        return
    if fsdp.param_dtype != "bf16":
        raise ValueError("Step5 MXFP8 requires parallel.fsdp_plan.param_dtype=bf16")
    experts = [(name, module) for name, module in model.named_modules() if getattr(module, "_quant_config", None) is not None]
    if not experts:
        raise ValueError("Step5 MXFP8 matched no experts; check quant_apply_modules and quant_ignored_modules")
    for name, module in experts:
        if not hasattr(module, "local_expert_indices") or getattr(module, "ep_balance_strategy", None) is not None:
            raise ValueError(f"Step5 quantized expert {name} requires expert parallelism with EP balance disabled")
        if module.hidden_dim in (module.intermediate_size, 2 * module.intermediate_size):
            raise ValueError(f"Step5 quantized expert {name} has an ambiguous square NK weight layout")


def shard_step5(model, fsdp):
    """Shard FP32 children before their BF16 parent layers claim parameters."""
    _validate_mxfp8_experts(model, fsdp)
    plan, children = _step5_fsdp_plan(model, fsdp)
    mesh = get_parallel_state().get_hsdp_device_mesh()
    shard = get_fsdp_strategy(plan.fsdp_implementation).get_unified_fully_shard_fn()
    hook_modules = turbo_fsdp.get_fsdp_hook_modules(model, plan)
    offload_policy = turbo_fsdp.get_offload_policy(plan)
    for name, module in model.named_modules():
        for pattern, settings in children.items():
            if module_name_match(pattern, name):
                shard(
                    module, mesh=mesh, offload_policy=offload_policy,
                    hook_module=turbo_fsdp.find_hook_module(module, hook_modules), **settings,
                )

    # The shared Training prefetch hook supplies the EP plan after dense sharding.
    turbo_fsdp.fully_shard_parallel_modules(model, mesh, replace(plan, num_to_forward_prefetch=0))


def set_step5_forward_prefetch(model, fsdp, ep_plan):
    if not fsdp.num_to_forward_prefetch:
        return
    plan, _ = _step5_fsdp_plan(model, fsdp)
    dense_modules = turbo_fsdp.get_fsdp_modules(model, plan, set())
    expert_units, moe_blocks = ({}, {}) if ep_plan is None else turbo_fsdp.get_layer_expert_units(
        model, ep_plan, dense_modules,
    )
    turbo_fsdp.set_modules_to_prefetch(
        model, dense_modules, replace(plan, num_to_backward_prefetch=0), expert_units, moe_blocks,
    )
