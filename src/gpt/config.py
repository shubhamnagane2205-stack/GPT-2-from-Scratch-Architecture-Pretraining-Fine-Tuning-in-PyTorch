"""Model configuration and project folders."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"


# GPT model architecture settings. The defaults match GPT-2 small (124M).
class Config():
    def __init__(self,d_in=768,n_heads=12,dropout_atten_weights=0,
                        context_len=1024,dropout_context_embeddings=0,
                        qkv_bias=False,vocab_size=50257,n_layers=12):
        self.d_in=d_in
        self.n_heads=n_heads
        self.dropout_atten_weights=dropout_atten_weights
        self.context_len=context_len
        self.qkv_bias=qkv_bias
        self.dropout_context_embeddings=dropout_context_embeddings
        self.vocab_size=vocab_size
        self.n_layers=n_layers
