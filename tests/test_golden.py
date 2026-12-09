"""Greedy outputs of the engine must match Hugging Face run on this machine, token for token.
Needs the weights."""

from pathlib import Path

import pytest
import torch

from impl.engine import Engine, Request
from impl.loader import load_model
from reference import hf_reference

MODEL_DIR = Path("weights/Qwen3-0.6B")
MAX_NEW_TOKENS = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded")


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL_DIR, device=DEVICE)


@pytest.fixture(scope="module")
def expected():
    return hf_reference.greedy_outputs(DEVICE, MAX_NEW_TOKENS, use_cache=False)


@pytest.mark.parametrize("prompt", hf_reference.PROMPTS, ids=[p[:30] for p in hf_reference.PROMPTS])
def test_greedy_matches_hugging_face(model, expected, prompt):
    engine = Engine(model, DEVICE, model.config.eos_token_ids)
    engine.add_request(Request("g", hf_reference.prompt_ids(prompt), MAX_NEW_TOKENS))
    out = []
    while engine.has_unfinished():
        out += [e.token for e in engine.step() if e.kind == "token"]
    assert out == expected[prompt]
