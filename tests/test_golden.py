"""Greedy outputs must match reference/golden.json token for token."""

import json
from pathlib import Path

import pytest
import torch

from impl.config import ModelConfig
from impl.generate import greedy_generate
from impl.loader import load_model

MODEL_DIR = Path("weights/Qwen3-0.6B")
GOLDEN = json.loads(Path("reference/golden.json").read_text())
MAX_NEW_TOKENS = 128  # same limit as reference/make_golden.py
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded"
)


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL_DIR, device=DEVICE)


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: c["prompt"][:40])
def test_greedy_matches_golden(model, case):
    config = ModelConfig.from_pretrained(MODEL_DIR)
    ids = torch.tensor([case["input_ids"]], device=DEVICE)

    out = greedy_generate(model, ids, MAX_NEW_TOKENS, eos_token_ids=config.eos_token_ids)

    assert out == case["output_ids"]
