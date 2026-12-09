"""Hugging Face's greedy answers: what the engine's tests compare with.

They are computed on the machine running the tests and never stored: in bfloat16 two GPUs can
pick different tokens where the best two scores are nearly tied.
"""

import functools
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path("weights/Qwen3-0.6B")
PROMPTS = json.loads(Path("reference/prompts.json").read_text())


@functools.cache
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_DIR)


def prompt_ids(prompt: str) -> list[int]:
    """The prompt inside the chat template with thinking off, as token ids."""
    text = tokenizer().apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    return tokenizer()(text).input_ids


def greedy_outputs(device: str, max_new_tokens: int, use_cache: bool) -> dict[str, list[int]]:
    """Each prompt's greedy continuation by the Hugging Face model."""
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(device).eval()
    outputs = {}
    for prompt in PROMPTS:
        ids = torch.tensor([prompt_ids(prompt)], device=device)
        with torch.inference_mode():
            new = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 max_new_tokens=max_new_tokens, do_sample=False, use_cache=use_cache)
        outputs[prompt] = new[0, ids.shape[1]:].tolist()
    return outputs
