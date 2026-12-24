"""Load OpenAI GPT-2 weights into GPTModel."""

import numpy as np
import torch


def assign(left, right):
    # Ensure that the source and destination tensors have matching shapes
    if left.shape != right.shape:
     raise ValueError(
         f"Shape mismatch. Left: {left.shape}, Right: {right.shape}"
     )
    return torch.nn.Parameter(torch.tensor(right))


# Mapping Pretrained Parameters
def load_weights_into_gpt(gpt, params):
     gpt.positional_embedding_lay.weight = assign(gpt.positional_embedding_lay.weight, params['wpe'])
     gpt.token_embedding_lay.weight = assign(gpt.token_embedding_lay.weight, params['wte'])

     for b in range(len(params["blocks"])):
         q_w, k_w, v_w = np.split(
         (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
         gpt.n_transformers[b].multi_head_atten.q.weight = assign(
         gpt.n_transformers[b].multi_head_atten.q.weight, q_w.T)
         gpt.n_transformers[b].multi_head_atten.k.weight = assign(
         gpt.n_transformers[b].multi_head_atten.k.weight, k_w.T)
         gpt.n_transformers[b].multi_head_atten.v.weight = assign(
         gpt.n_transformers[b].multi_head_atten.v.weight, v_w.T)
         q_b, k_b, v_b = np.split(
         (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
         gpt.n_transformers[b].multi_head_atten.q.bias = assign(
         gpt.n_transformers[b].multi_head_atten.q.bias, q_b)
         gpt.n_transformers[b].multi_head_atten.k.bias = assign(
         gpt.n_transformers[b].multi_head_atten.k.bias, k_b)
         gpt.n_transformers[b].multi_head_atten.v.bias = assign(
         gpt.n_transformers[b].multi_head_atten.v.bias, v_b)
         gpt.n_transformers[b].multi_head_atten.linear.weight = assign(
         gpt.n_transformers[b].multi_head_atten.linear.weight,
         params["blocks"][b]["attn"]["c_proj"]["w"].T)

         gpt.n_transformers[b].multi_head_atten.linear.bias = assign(
         gpt.n_transformers[b].multi_head_atten.linear.bias,
         params["blocks"][b]["attn"]["c_proj"]["b"])
         gpt.n_transformers[b].feed_forward.layers[0].weight = assign(
         gpt.n_transformers[b].feed_forward.layers[0].weight,
         params["blocks"][b]["mlp"]["c_fc"]["w"].T)
         gpt.n_transformers[b].feed_forward.layers[0].bias = assign(
         gpt.n_transformers[b].feed_forward.layers[0].bias,
         params["blocks"][b]["mlp"]["c_fc"]["b"])
         gpt.n_transformers[b].feed_forward.layers[2].weight = assign(
         gpt.n_transformers[b].feed_forward.layers[2].weight,
         params["blocks"][b]["mlp"]["c_proj"]["w"].T)
         gpt.n_transformers[b].feed_forward.layers[2].bias  = assign(
         gpt.n_transformers[b].feed_forward.layers[2].bias ,
         params["blocks"][b]["mlp"]["c_proj"]["b"])
         gpt.n_transformers[b].lay_norm1.scale = assign(
         gpt.n_transformers[b].lay_norm1.scale,
         params["blocks"][b]["ln_1"]["g"])
         gpt.n_transformers[b].lay_norm1.shift = assign(
         gpt.n_transformers[b].lay_norm1.shift,
         params["blocks"][b]["ln_1"]["b"])
         gpt.n_transformers[b].lay_norm2.scale = assign(
         gpt.n_transformers[b].lay_norm2.scale,
         params["blocks"][b]["ln_2"]["g"])
         gpt.n_transformers[b].lay_norm2.shift = assign(
         gpt.n_transformers[b].lay_norm2.shift,
         params["blocks"][b]["ln_2"]["b"])
        


    
     gpt.final_lay_norm.scale = assign(gpt.final_lay_norm.scale, params["g"])
     gpt.final_lay_norm.shift = assign(gpt.final_lay_norm.shift, params["b"])
     gpt.final_linear.weight = assign(gpt.final_linear.weight, params["wte"]) 
