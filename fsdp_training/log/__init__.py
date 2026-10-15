"""
Unified logging utilities for the MindSpeed-MM FSDP backend.

This package hosts parallel, independent modules:
- ``logging`` (planned by RFC #664): unified text logging.
- ``tensorboard``: TensorBoard scalar recording backend.
- ``metrics``: unified metrics entry point with pluggable handler backends.

The modules are independent of each other and can be enabled separately.
"""

from fsdp_training.log.tensorboard import tb_writer
from fsdp_training.log.metrics import metrics, TensorBoardHandler
from fsdp_training.log.logging import init_logger, get_logger
from fsdp_training.log.utils import print_rank


__all__ = [
    "tb_writer",
    "metrics",
    "TensorBoardHandler",
    "init_logger",
    "get_logger",
    "print_rank",
]
