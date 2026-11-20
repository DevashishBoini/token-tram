"""Unit tests for the shared layers. These run on CPU and need no model files."""

import torch

from impl.layers import Attention, RMSNorm, RotaryEmbedding, apply_rope, naive_causal_attention


def test_rmsnorm_matches_formula():
    torch.manual_seed(0)
    norm = RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(16) + 0.5)
    x = torch.randn(2, 5, 16)

    expected = norm.weight * (x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))
    torch.testing.assert_close(norm(x), expected)


def test_rope_at_position_zero_is_identity():
    rope = RotaryEmbedding(head_dim=8, theta=10000.0, max_positions=4)
    cos, sin = rope(torch.tensor([0]))  # position 0: cos=1, sin=0
    x = torch.randn(1, 2, 1, 8)
    torch.testing.assert_close(apply_rope(x, cos, sin), x)


def test_naive_attention_matches_sdpa():
    """The step-by-step version must agree with PyTorch's fused kernel."""
    torch.manual_seed(0)
    q = torch.randn(2, 4, 6, 8)
    k = torch.randn(2, 4, 6, 8)
    v = torch.randn(2, 4, 6, 8)

    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(naive_causal_attention(q, k, v), expected, atol=1e-5, rtol=1e-5)


def test_attention_is_causal():
    """Changing a later token must not change outputs at earlier positions."""
    torch.manual_seed(0)
    hidden, heads, kv_heads, head_dim = 32, 4, 2, 8
    attn = Attention(hidden, heads, kv_heads, head_dim, rms_norm_eps=1e-6, qk_norm=True)
    rope = RotaryEmbedding(head_dim, theta=10000.0, max_positions=16)
    cos, sin = rope(torch.arange(6))

    x = torch.randn(1, 6, hidden)
    y = x.clone()
    y[:, 5] += 1.0  # perturb only the last token

    with torch.no_grad():
        out_x = attn(x, cos, sin)
        out_y = attn(y, cos, sin)
    assert out_x.shape == (1, 6, hidden)
    torch.testing.assert_close(out_x[:, :5], out_y[:, :5])
