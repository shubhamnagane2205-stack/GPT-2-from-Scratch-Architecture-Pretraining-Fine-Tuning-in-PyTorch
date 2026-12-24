"""Datasets, collate function and prompt formatting."""

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


# Creates sliding input-target sequences for autoregressive GPT training.
class GptDataset(Dataset):
    def __init__(self,text,tokenizer,max_len,stride):
        self.input_ids=[]
        self.target_ids=[]

        token_ids=tokenizer.encode(text)
        for i in range(0,len(token_ids)-max_len,stride):
            input_chunk=token_ids[i:i+max_len]
            output_chunk=token_ids[i+1:i+max_len+1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(output_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self,idx):
        return self.input_ids[idx],self.target_ids[idx]


# Creates a DataLoader to batch and shuffle the training/validation sequences.
def create_dataloader(text,max_len=256,batch_size=32,stride=128,shuffle=True,drop_last=True,num_workers=0):
    tokenizer=tiktoken.get_encoding('gpt2')
    dataset=GptDataset(text,tokenizer,max_len,stride)
    dataloader=DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    return dataloader


def format_input(entry):
    instruction_text=(f"Below is an instruction that describes a task. "
     f"Write a response that appropriately completes the request."
     f"\n\n### Instruction:\n{entry['instruction']}"
        )


    input_text = (
     f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
     )
    return instruction_text+input_text


def format_example(entry):
    response_text = f"\n\n### Response:\n{entry['output']}"
    return format_input(entry) + response_text


# Dataset for tokenized SMS messages and their binary labels.
class SpamDataset(Dataset):
    def __init__(self,x,y,tokenizer,max_len=None,padding_token_id=50256):
        self.encoded_text=[tokenizer.encode(text) for text in x]
        self.labels=[label for label in y]


        if max_len==None:
            self.max_len=self._longest_encoded_len()
        else:
            self.max_len=max_len


            self.encoded_text=[encoded_text[:self.max_len] for encoded_text in self.encoded_text]

        self.encoded_text=[encoded_text+[padding_token_id]*(self.max_len-len(encoded_text))
            for encoded_text in self.encoded_text]

    def __getitem__(self,index):
        encoded_text=self.encoded_text[index]
        label=self.labels[index]
        return(torch.tensor(encoded_text,dtype=torch.long),torch.tensor(label,dtype=torch.long))


    def __len__(self):
        return len(self.encoded_text)

    def _longest_encoded_len(self):
        max_len=0
        for encoded_text in self.encoded_text:
            curr_len=len(encoded_text)
            if curr_len>max_len:
                max_len=curr_len
        return max_len


# Pad a batch and create next-token input/target sequences.
def custom_collate_fn(batch,
                     pad_token_id=50256,ignore_index=-100,allowed_max_len=None,device='cpu'):
    batch_max_len=max(len(item) for item in batch)+1
    inputs_lst,targets_lst=[],[]

    for item in batch:
        new_item=item.copy()
        padded=(
            new_item+[pad_token_id]*(batch_max_len-len(new_item))
        )
        inputs=torch.tensor(padded[:-1])
        targets=torch.tensor(padded[1:])
        mask=targets==pad_token_id
        indices=torch.nonzero(mask).squeeze()
        if indices.numel()>1:
            targets[indices[1:]]=ignore_index
        if allowed_max_len is not None:
            targets=targets[:allowed_max_len]
            inputs=inputs[:allowed_max_len]
        inputs_lst.append(inputs)
        targets_lst.append(targets)
    inputs_tensor=torch.stack(inputs_lst).to(device)
    targets_tensor=torch.stack(targets_lst).to(device)
    return inputs_tensor,targets_tensor


# Tokenize formatted instruction–response examples for GPT-2

class InstructionDataset(Dataset):
    def __init__(self,data,tokenizer):
        self.data=data
        self.encoded_texts=[]
        for entry in data:
             instruction_plus_input = format_input(entry)
             response_text = f"\n\n### Response:\n{entry['output']}"
             full_text = instruction_plus_input + response_text
             self.encoded_texts.append(
             tokenizer.encode(full_text)
             )

    def __getitem__(self,index):
        return self.encoded_texts[index]
    def __len__(self):
        return len(self.data)
