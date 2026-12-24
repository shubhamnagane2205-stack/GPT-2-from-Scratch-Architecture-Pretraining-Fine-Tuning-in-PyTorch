"""GPT model and its building blocks."""

import torch
import torch.nn as nn

from .attention import MultiHeadAttention


class LayNorm(torch.nn.Module):
    def __init__(self,d_in):
        super().__init__()
        self.scale=nn.Parameter(torch.ones(d_in))
        self.shift=nn.Parameter(torch.zeros(d_in))

    def forward(self,embeddings):
        mean=embeddings.mean(dim=-1,keepdims=True)
        var=embeddings.var(dim=-1,keepdims=True,correction=0)

        normalized_embeddings=(embeddings-mean)/torch.sqrt(var+1e-5)
        return (self.scale*normalized_embeddings)+self.shift


class FeedForward(torch.nn.Module):
    def __init__(self,d_in):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(d_in,4*d_in),nn.GELU(approximate='tanh'),nn.Linear(4*d_in,d_in))

    def forward(self,embeddings):
        return self.layers(embeddings)


class TransformerBlock(torch.nn.Module):
    def __init__(self,config):
        super().__init__()
        self.lay_norm1=LayNorm(config.d_in)
        self.multi_head_atten=MultiHeadAttention(config.d_in,config.d_in,
                                                config.n_heads,config.dropout_atten_weights,
                                                 config.context_len,config.qkv_bias)
        self.lay_norm2=LayNorm(config.d_in)
        self.feed_forward=FeedForward(config.d_in)
        self.dropout_shortcut=nn.Dropout(config.dropout_context_embeddings)

    def forward(self, embeddings):
        x = embeddings + self.dropout_shortcut(
            self.multi_head_atten(self.lay_norm1(embeddings)))
        return x + self.dropout_shortcut(
            self.feed_forward(self.lay_norm2(x)))


# Build a GPT-style language model from transformer blocks.
class GPTModel(torch.nn.Module):
    def __init__(self,config):
        super().__init__()
        self.token_embedding_lay=torch.nn.Embedding(config.vocab_size,config.d_in)
        self.positional_embedding_lay=torch.nn.Embedding(config.context_len,config.d_in)
        self.dropout=torch.nn.Dropout(config.dropout_context_embeddings)
        self.final_lay_norm=LayNorm(config.d_in)
        self.final_linear=nn.Linear(config.d_in,config.vocab_size,bias=False)
        self.n_transformers=nn.Sequential(*[TransformerBlock(config) for _ in range(config.n_layers)])

    def forward(self,token_ids):
        batch_size,seq_len=token_ids.shape
        token_embeddings=self.token_embedding_lay(token_ids)
        positional_embeddings=self.positional_embedding_lay(torch.arange(seq_len,device=token_ids.device))
        x=token_embeddings+positional_embeddings

        x=self.dropout(x)
        x=self.n_transformers(x)
        x=self.final_lay_norm(x)
        logits=self.final_linear(x)
        return logits
