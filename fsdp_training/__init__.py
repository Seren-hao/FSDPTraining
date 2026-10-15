"""FSDP-only training package."""

from . import envs as envs
from .ops import apply_ops_patch

# This repository has no Megatron backend. The original MindSpeed-MM package
# guarded these patches with NON_MEGATRON; after flattening into an FSDP-only
# package they are always part of package initialization.
apply_ops_patch()
