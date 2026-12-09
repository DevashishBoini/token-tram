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
    shards = sorted(path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    # On the meta device the model gets shapes but no memory: random initial weights would only be
    # overwritten, after costing time and a float32 copy of the whole model.
    with torch.device("meta"):
        model = build_model(config)

    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        state.update(load_file(shard, device=str(device)))

    # assign=True makes the loaded tensors the parameters, instead of copying into them
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if unexpected:
        raise ValueError(f"checkpoint has keys the model does not use: {unexpected[:5]}")
    # With tied embeddings lm_head.weight may be absent, or (as in Qwen3-0.6B) repeat the embedding.
    expected_missing = {"lm_head.weight"} if config.tie_word_embeddings else set()
    if set(missing) - expected_missing:
        raise ValueError(f"checkpoint is missing keys: {sorted(set(missing) - expected_missing)[:5]}")
    if config.tie_word_embeddings:  # assigning replaced the embedding's tensor: tie them again
        model.lm_head.weight = model.model.embed_tokens.weight

    return model.to(device=device, dtype=dtype).eval()
