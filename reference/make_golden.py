"""Generate greedy reference outputs with Hugging Face and save them to golden.json."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"


def main() -> None:
    prompts = json.loads(Path("reference/prompts.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()

    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=128,
            do_sample=False ## greedy decoding
        )
            
        new_ids = out[0, inputs["input_ids"].shape[1]:].tolist()
        results.append({
            "prompt": prompt,
            "input_ids": inputs["input_ids"][0].tolist(),
            "attention_mask": inputs["attention_mask"][0].tolist(),
            "output_ids": new_ids,
            "text": tokenizer.decode(new_ids),
        })

    Path("reference/golden.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {len(results)} cases to golden.json")


if __name__ == "__main__":
    main()
