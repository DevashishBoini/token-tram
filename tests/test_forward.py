"""Our forward pass must match the Hugging Face implementation on real weights."""

from pathlib import Path

import pytest
import torch

from impl.loader import load_model

MODEL_DIR = Path("weights/Qwen3-0.6B")
GOLDEN = Path("reference/golden.json")
# CPU on purpose: both fp32 models (about 2.4 GB each) would not fit on a 4 GB GPU together.
DEVICE = "cpu"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded"
)


def test_logits_match_hugging_face():
    import json

    from transformers import AutoModelForCausalLM

    prompt_ids = json.loads(GOLDEN.read_text())[0]["input_ids"]
    ids = torch.tensor([prompt_ids], device=DEVICE)

    ours = load_model(MODEL_DIR, device=DEVICE)
    ref = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).to(DEVICE).eval()

    with torch.inference_mode():
        torch.testing.assert_close(ours(ids), ref(ids).logits, atol=1e-3, rtol=1e-3)
