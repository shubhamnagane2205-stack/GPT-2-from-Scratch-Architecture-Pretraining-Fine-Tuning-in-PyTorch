import torch

from gpt.attention import MultiHeadAttention


def make_attention():
    torch.manual_seed(0)
    return MultiHeadAttention(8, 8, n_heads=2, dropout=0.0, context_len=6, qkv_bias=False).eval()


def test_output_shape():
    assert make_attention()(torch.randn(2, 6, 8)).shape == (2, 6, 8)


def test_causal_mask():
    """Changing later tokens must not change earlier outputs."""
    attention = make_attention()
    x = torch.randn(1, 6, 8)
    changed = x.clone()
    changed[:, 3:] = torch.randn(1, 3, 8)
    assert torch.allclose(attention(x)[:, :3], attention(changed)[:, :3])
