"""Text generation and token conversion."""

import torch


def text_to_token_ids(text,tokenizer):
    encoded=tokenizer.encode(text,allowed_special={'<|endoftext|>'})
    # Add a batch dimension so the output can be passed directly to the GPT model.
    encoded_tensor=torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids,tokenizer):
    # Remove the batch dimension before decoding.
    flat=token_ids.squeeze(0)
    text=tokenizer.decode(flat.tolist())
    return text


def generate_text_simple(model,idx,max_new_tokens,context_len):
    for _ in range(max_new_tokens):
        croped_sequences=idx[:,-context_len:]
        with torch.no_grad():
            logits=model(croped_sequences)
        logits=logits[:,-1,:]
        probas=torch.softmax(logits,dim=-1)
        new_token_ids=torch.argmax(probas,dim=-1,keepdims=True)
        idx=torch.cat([idx,new_token_ids],dim=-1)
    return idx


def generate(model,idx,max_new_tokens,context_size,temperature=0,top_k=None,eos_id=None):
    for _ in range(max_new_tokens):
        croped_sequences=idx[:,-context_size:]
        with torch.no_grad():
            logits=model(croped_sequences)
        logits=logits[:,-1,:]

        if top_k is not None:
            top_logits,_=torch.topk(logits,top_k)
            min_val=top_logits[:,-1]
            logits=torch.where(
                condition=min_val>logits,
                input=torch.tensor(-float('inf')),
                other=logits
            )
        if temperature>0:
            logits=logits/temperature
            probs=torch.softmax(logits,dim=-1)
            next_ids=torch.multinomial(probs,num_samples=1)
        else:
            next_ids=torch.argmax(logits,keepdims=True,dim=-1)
        if next_ids == eos_id:
            break
        idx=torch.cat((idx,next_ids),dim=-1)
    return idx
