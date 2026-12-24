import torch

from gpt.config import Config
from gpt.model import GPTModel


def test_forward_shape():
    config = Config(d_in=16, n_heads=2, n_layers=2, context_len=8, vocab_size=100)
    assert GPTModel(config)(torch.randint(0, 100, (2, 8))).shape == (2, 8, 100)


def test_parameter_count():
    model = GPTModel(Config())
    assert sum(p.numel() for p in model.parameters()) == 163_009_536
