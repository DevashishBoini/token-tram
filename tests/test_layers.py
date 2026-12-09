"""The shared layers. CPU, no model files."""

import torch

from impl.layers import Attention, RMSNorm, RotaryEmbedding, apply_rope


def test_rmsnorm_matches_formula():
    torch.manual_seed(0)
    norm = RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(16) + 0.5)
    x = torch.randn(2, 5, 16)
    expected = norm.weight * (x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))
    torch.testing.assert_close(norm(x), expected)


def test_rope_at_position_zero_is_identity():
    cos, sin = RotaryEmbedding(head_dim=8, theta=10000.0, max_positions=4)(torch.tensor([0]))
    x = torch.randn(1, 2, 1, 8)
    torch.testing.assert_close(apply_rope(x, cos, sin), x)


def test_attention_is_causal():
    """Changing the last token must not change any earlier output."""
    torch.manual_seed(0)
    attn = Attention(32, 4, 2, 8, rms_norm_eps=1e-6, qk_norm=True)
    cos, sin = RotaryEmbedding(8, theta=10000.0, max_positions=16)(torch.arange(6))
    x = torch.randn(1, 6, 32)
    y = x.clone()
    y[:, 5] += 1.0
    with torch.no_grad():
        torch.testing.assert_close(attn(x, cos, sin)[:, :5], attn(y, cos, sin)[:, :5])
