"""Generate greedy reference outputs with Hugging Face, once without and once with the KV cache.

Writes two files, so each test compares against the file for the setting it runs:
  reference/golden_nocache.json  use_cache=False: each step reruns the full sequence (stage 1)
  reference/golden_cache.json    use_cache=True: HF's default, keys and values kept (stage 4)
"""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REPO = "Qwen/Qwen3-0.6B"  # Hugging Face repo to download from
MODEL = Path("weights/Qwen3-0.6B")  # local folder, git-ignored
device = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUTS = {False: Path("reference/golden_nocache.json"), True: Path("reference/golden_cache.json")}


def ensure_model(path: Path = MODEL, repo_id: str = MODEL_REPO) -> Path:
    """Download the model into `path` if it isn't already there."""
    if (path / "config.json").exists():
        return path
    print(f"{path} not found, downloading {repo_id}...")
    snapshot_download(repo_id=repo_id, local_dir=path)
    return path


def generate_cases(prompts, tokenizer, model, use_cache: bool) -> list[dict]:
    results = []
    for prompt in prompts:
        # inputs["input_ids"]:      (batch_size, prompt_len)  token IDs of the prompt
        # inputs["attention_mask"]: (batch_size, prompt_len)  1 for real tokens, 0 for padded ones
        # Wrap the prompt in the chat template with thinking disabled: the template
        # inserts an empty <think></think> block so the model answers directly.
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.inference_mode():
            # output: (batch_size, prompt_len + new_len), where new_len <= max_new_tokens
            # (prompt tokens followed by generated tokens; stops early at EOS)
            output = model.generate(
                input_ids=inputs.input_ids,           # (batch_size, prompt_len) int64
                attention_mask=inputs.attention_mask, # (batch_size, prompt_len) int64, same shape
                max_new_tokens=128,
                do_sample=False,  # greedy decoding
                use_cache=use_cache,
            )

        prompt_len = inputs["input_ids"].shape[1]  # number of prompt tokens
        # output[0, prompt_len:] -> (new_len,) -> plain list of new_len ints
        new_ids = output[0, prompt_len:].tolist()
        results.append({
            "prompt": prompt,
            # inputs[...][0] drops the batch dim -> (prompt_len,) -> list of prompt_len ints
            "input_ids": inputs["input_ids"][0].tolist(),
            "attention_mask": inputs["attention_mask"][0].tolist(),
            "output_ids": new_ids,  # list of new_len ints
            "text": tokenizer.decode(new_ids, skip_special_tokens=True),
        })
    return results


def main() -> None:
    prompts = json.loads(Path("reference/prompts.json").read_text())
    model_path = ensure_model()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(device)
    model.eval()

    print(f"Model {MODEL_REPO} loaded on {device}.")
    for use_cache, path in OUTPUTS.items():
        print(f"Generating {len(prompts)} reference outputs, use_cache={use_cache}...")
        results = generate_cases(prompts, tokenizer, model, use_cache)
        path.write_text(json.dumps(results, indent=2))
        print(f"wrote {len(results)} cases to {path}")


if __name__ == "__main__":
    main()
