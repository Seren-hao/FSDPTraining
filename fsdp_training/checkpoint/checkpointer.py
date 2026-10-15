from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union

# TODO(FSDPTurbo): Keep this abstract interface stable. A future Turbo-backed
# implementation must preserve HF/DCP model, optimizer, RNG and dataloader states.


class CheckpointerBase(ABC):
    """Base class for checkpointer"""

    @classmethod
    @abstractmethod
    def save(
        cls,
        path: str,
        state: Dict[str, Any],
        save_async: Optional[bool],
        iteration: Optional[int],
    ):
        return

    @classmethod
    @abstractmethod
    def load(
        cls,
        path: str,
        state: Dict[str, Any],
    ):
        return
