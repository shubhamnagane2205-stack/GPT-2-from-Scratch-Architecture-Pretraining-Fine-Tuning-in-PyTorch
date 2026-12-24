"""Causal multi-head self-attention."""

import torch


class MultiHeadAttention(torch.nn.Module):
    def __init__(self,d_in,d_out,n_heads,dropout,context_len,qkv_bias):
        super().__init__()
        self.head_dim=d_out//n_heads
        self.n_heads=n_heads
        d_out_temp=(d_out//n_heads)*n_heads
        self.d_out_temp=(d_out//n_heads)*n_heads
        self.q=torch.nn.Linear(d_in,d_out_temp,bias=qkv_bias)
        self.k=torch.nn.Linear(d_in,d_out_temp,bias=qkv_bias)
        self.v=torch.nn.Linear(d_in,d_out_temp,bias=qkv_bias)
        self.linear=torch.nn.Linear(d_out_temp,d_out)
        self.dropout=torch.nn.Dropout(dropout)
        self.register_buffer('mask',torch.triu(torch.ones(context_len,context_len),diagonal=1))

    def forward(self,embeddings):
        batch_size,num_tokens,d_in=embeddings.shape
        queries=self.q(embeddings)
        keys=self.k(embeddings)
        values=self.v(embeddings)
        
        queries=queries.view(batch_size,num_tokens,self.n_heads,self.head_dim)
        keys=keys.view(batch_size,num_tokens,self.n_heads,self.head_dim)
        values=values.view(batch_size,num_tokens,self.n_heads,self.head_dim)

        queries=queries.transpose(1,2)
        keys=keys.transpose(1,2)
        values=values.transpose(1,2)

        attention_scores=queries@keys.transpose(2,3)
        mask_bool=self.mask.bool()[:num_tokens,:num_tokens]
        attention_scores.masked_fill_(mask_bool,-torch.inf)
        attention_weights=torch.softmax(attention_scores/keys.shape[-1]**0.5,dim=-1)
        attention_weights=self.dropout(attention_weights)
        context_vectors=(attention_weights@values).transpose(1,2)

        context_vectors=context_vectors.contiguous().view(batch_size,num_tokens,self.d_out_temp)
        return self.linear(context_vectors)
