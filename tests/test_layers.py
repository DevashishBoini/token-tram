"""The shared layers. CPU, no model files."""

import pytest
import torch

from impl import kernels
from impl.kernels import rotate
from impl.layers import Attention, RMSNorm, RotaryEmbedding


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
    torch.testing.assert_close(rotate(x, cos, sin), x)


def test_attention_is_causal():
    """Changing the last token must not change any earlier output."""
    torch.manual_seed(0)
    attn = Attention(32, 4, 2, 8, rms_norm_eps=1e-6, qk_norm=True)
    rotary = RotaryEmbedding(8, theta=10000.0, max_positions=16)
    x = torch.randn(6, 32)
    y = x.clone()
    y[5] += 1.0

    def run(tokens):
        return attn(tokens, rotary.cos, rotary.sin, torch.arange(6), shape=(1, 6))

    with torch.no_grad():
        torch.testing.assert_close(run(x)[:5], run(y)[:5])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")
def test_the_small_kernels_match_their_plain_form():
    torch.manual_seed(1)
    x, residual = (torch.randn(7, 1024, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    weight = torch.rand(1024, device="cuda", dtype=torch.bfloat16) + 0.5
    total = x.clone()
    out = kernels.add_norm(total, residual, weight, 1e-6)
    torch.testing.assert_close(total, x + residual, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out, kernels.rms_norm(x + residual, weight, 1e-6), atol=2e-2, rtol=1e-2)
    wide = torch.randn(7, 6144, device="cuda", dtype=torch.bfloat16)
    gate, up = wide.float().chunk(2, dim=-1)
    torch.testing.assert_close(kernels.silu_mul(wide).float(), torch.nn.functional.silu(gate) * up,
                               atol=2e-2, rtol=1e-2)
