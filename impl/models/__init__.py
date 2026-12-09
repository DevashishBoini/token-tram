"""Architecture registry: maps a config's `architectures[0]` to a model class.

To add a model family: write a module with a CausalLM subclass, then add one
line to REGISTRY. Shared blocks come from impl.layers.
"""

from __future__ import annotations

from impl.config import ModelConfig

from .base import CausalLM
from .qwen3 import Qwen3ForCausalLM

REGISTRY: dict[str, type[CausalLM]] = {
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
}


def build_model(config: ModelConfig) -> CausalLM:
    try:
        cls = REGISTRY[config.architecture]
    except KeyError:
        raise NotImplementedError(
            f"architecture {config.architecture!r} is not supported; "
            f"supported: {sorted(REGISTRY)}"
        ) from None
    return cls(config)


__all__ = ["CausalLM", "REGISTRY", "build_model"]
