"""Our forward pass must match the Hugging Face implementation on real weights."""

from pathlib import Path

import pytest
import torch

from impl.loader import load_model

MODEL_DIR = Path("weights/Qwen3-0.6B")
GOLDEN = Path("reference/golden_nocache.json")  # same prompts as the cache reference
# CPU on purpose: keeps the GPU free and runs one model at a time on small cards.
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
    ref = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(DEVICE).eval()

    # bf16 has ~3 significant digits, so the tolerance is much looser than for fp32.
    # 5e-2 is a starting point; tune it from the first run's actual max difference.
    with torch.inference_mode():
        torch.testing.assert_close(ours(ids), ref(ids).logits, atol=5e-2, rtol=5e-2)
