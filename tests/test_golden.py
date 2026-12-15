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
NEAR_TIE = 0.25  # logit gap: two steps of bfloat16 at these magnitudes
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded")


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL_DIR, device=DEVICE)


@pytest.fixture(scope="module")
def expected():
    return hf_reference.greedy_outputs(DEVICE, MAX_NEW_TOKENS, use_cache=True)


def assert_same_or_near_tie(model, prompt_ids, got, want):
    """Equal token for token, or the first difference is a near-tie that a different bfloat16 kernel
    can break the other way; anything else is a bug."""
    at = next((j for j, (a, b) in enumerate(zip(got, want)) if a != b), None)
    if at is None:
        assert len(got) == len(want)
        return
    ids = torch.tensor([prompt_ids + want[:at]], device=DEVICE)
    with torch.inference_mode():
        logits = model(ids, logits_to_keep=1)[0, -1].float()
    assert logits.max() - logits[got[at]] <= NEAR_TIE and logits.max() - logits[want[at]] <= NEAR_TIE


@pytest.mark.parametrize("prompt", hf_reference.PROMPTS, ids=[p[:30] for p in hf_reference.PROMPTS])
def test_greedy_matches_hugging_face(model, expected, prompt):
    engine = Engine(model, DEVICE, model.config.eos_token_ids)
    engine.add_request(Request("g", hf_reference.prompt_ids(prompt), MAX_NEW_TOKENS))
    out = []
    while engine.has_unfinished():
        out += [e.token for e in engine.step() if e.kind == "token"]
    assert_same_or_near_tie(model, hf_reference.prompt_ids(prompt), out, expected[prompt])


@pytest.mark.parametrize("schedule", ["prefill-first", "alternate", "mixed"])
@pytest.mark.parametrize("budget", [7, 512])  # prompts in pieces, and in one
@pytest.mark.parametrize("overlap", [False, True])
def test_a_batch_of_different_lengths_matches_hugging_face(model, expected, schedule, budget, overlap):
    engine = Engine(model, DEVICE, model.config.eos_token_ids, max_batch=len(hf_reference.PROMPTS),
                    prefill_budget=budget, schedule=schedule, overlap=overlap)
    for i, prompt in enumerate(hf_reference.PROMPTS):
        engine.add_request(Request(str(i), hf_reference.prompt_ids(prompt), MAX_NEW_TOKENS))
    out = {str(i): [] for i in range(len(hf_reference.PROMPTS))}
    while engine.has_unfinished():
        for e in engine.step():
            if e.kind == "token":
                out[e.uid].append(e.token)
    for i, prompt in enumerate(hf_reference.PROMPTS):
        assert_same_or_near_tie(model, hf_reference.prompt_ids(prompt), out[str(i)], expected[prompt])


@pytest.mark.parametrize("schedule", ["prefill-first", "mixed"])
def test_a_batch_replayed_from_cuda_graphs_matches_hugging_face(model, expected, schedule):
    engine = Engine(model, DEVICE, model.config.eos_token_ids, max_batch=len(hf_reference.PROMPTS),
                    prefill_budget=7, schedule=schedule, graphs=True)
    for i, prompt in enumerate(hf_reference.PROMPTS):
        engine.add_request(Request(str(i), hf_reference.prompt_ids(prompt), MAX_NEW_TOKENS))
    out = {str(i): [] for i in range(len(hf_reference.PROMPTS))}
    while engine.has_unfinished():
        for event in engine.step():
            if event.kind == "token":
                out[event.uid].append(event.token)
    for i, prompt in enumerate(hf_reference.PROMPTS):
        assert_same_or_near_tie(model, hf_reference.prompt_ids(prompt), out[str(i)], expected[prompt])
