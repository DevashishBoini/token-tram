"""Build a model from a local Hugging Face folder and load its safetensors weights."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from impl.config import ModelConfig
from impl.models import build_model


def load_model(
    path: str | Path,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,  # the checkpoint's native dtype
) -> torch.nn.Module:
    path = Path(path)
    config = ModelConfig.from_pretrained(path)
    model = build_model(config)

    state: dict[str, torch.Tensor] = {}
    shards = sorted(path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    for shard in shards:
        state.update(load_file(shard))

    # load_state_dict copies into our parameters, so bf16 checkpoints load into fp32 fine.
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"checkpoint has keys the model does not use: {unexpected[:5]}")
    # With tied embeddings the checkpoint has no lm_head.weight, and that is expected.
    expected_missing = {"lm_head.weight"} if config.tie_word_embeddings else set()
    if set(missing) - expected_missing:
        raise ValueError(f"checkpoint is missing keys: {sorted(set(missing) - expected_missing)[:5]}")

    return model.to(device=device, dtype=dtype).eval()
