"""Greedy outputs must match the reference file for their setting, token for token.

reference/golden_nocache.json is compared with use_cache=False (stage 1 path).
reference/golden_cache.json is compared with use_cache=True (stage 4 path).
"""

import json
from pathlib import Path

import pytest
import torch

from impl.config import ModelConfig
from impl.generate import greedy_generate
from impl.loader import load_model

MODEL_DIR = Path("weights/Qwen3-0.6B")
MAX_NEW_TOKENS = 128  # same limit as reference/make_golden.py
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GOLDEN_FILES = {
    False: Path("reference/golden_nocache.json"),
    True: Path("reference/golden_cache.json"),
}

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded"
)


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL_DIR, device=DEVICE)


CASES = [
    pytest.param(use_cache, case, id=f"{'cache' if use_cache else 'nocache'}-{case['prompt'][:30]}")
    for use_cache, path in GOLDEN_FILES.items()
    for case in json.loads(path.read_text())
]


@pytest.mark.parametrize("use_cache, case", CASES)
def test_greedy_matches_golden(model, use_cache, case):
    config = ModelConfig.from_pretrained(MODEL_DIR)
    ids = torch.tensor([case["input_ids"]], device=DEVICE)
    out = greedy_generate(
        model, ids, MAX_NEW_TOKENS,
        eos_token_ids=config.eos_token_ids, use_cache=use_cache,
    )
    assert out == case["output_ids"]
