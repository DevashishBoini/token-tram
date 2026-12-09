"""Loading a checkpoint: every parameter real, on the device and in the dtype asked for, and tied
weights still tied. A tiny random checkpoint written to a temporary folder."""

import json

import torch
from safetensors.torch import save_file

from impl.config import ModelConfig
from impl.loader import load_model
from impl.models import build_model

RAW = {"architectures": ["Qwen3ForCausalLM"], "vocab_size": 50, "hidden_size": 32,
       "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
       "num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 64,
       "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": True}


def test_loaded_model_matches_the_one_saved(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(RAW))
    torch.manual_seed(0)
    saved = build_model(ModelConfig.from_pretrained(tmp_path)).to(torch.bfloat16).eval()
    save_file({k: v.contiguous() for k, v in saved.state_dict().items() if k != "lm_head.weight"},
              tmp_path / "model.safetensors")

    loaded = load_model(tmp_path)

    assert all(not t.is_meta and t.dtype == torch.bfloat16 for t in [*loaded.parameters(), *loaded.buffers()])
    assert loaded.lm_head.weight is loaded.model.embed_tokens.weight
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids), saved(ids))
