"""Greedy outputs must match Hugging Face run on this machine, token for token. Needs the weights.

The reference is computed here, not stored: in bfloat16 two GPUs can pick different tokens where
the best two scores are nearly tied. use_cache=False reruns the whole sequence at every step
(stage 00 path); use_cache=True keeps the keys and values (stage 01 path).
"""

from pathlib import Path

import pytest
import torch

from impl.config import ModelConfig
from impl.generate import greedy_generate
from impl.loader import load_model
from reference import hf_reference

MODEL_DIR = Path("weights/Qwen3-0.6B")
MAX_NEW_TOKENS = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded"
)


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL_DIR, device=DEVICE)


@pytest.fixture(scope="module")
def expected():
    return {use_cache: hf_reference.greedy_outputs(DEVICE, MAX_NEW_TOKENS, use_cache)
            for use_cache in (False, True)}


@pytest.mark.parametrize("use_cache", [False, True], ids=["nocache", "cache"])
@pytest.mark.parametrize("prompt", hf_reference.PROMPTS, ids=[p[:30] for p in hf_reference.PROMPTS])
def test_greedy_matches_hugging_face(model, expected, use_cache, prompt):
    config = ModelConfig.from_pretrained(MODEL_DIR)
    ids = torch.tensor([hf_reference.prompt_ids(prompt)], device=DEVICE)
    out = greedy_generate(
        model, ids, MAX_NEW_TOKENS,
        eos_token_ids=config.eos_token_ids, use_cache=use_cache,
    )
    assert out == expected[use_cache][prompt]
