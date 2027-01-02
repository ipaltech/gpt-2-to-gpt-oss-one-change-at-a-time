"""
GPT-2 to gpt-oss, One Change at a Time

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - fetch_stories
import os
import tempfile
import urllib.request

STORIES_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"


def fetch_stories(max_chars):
    
    path = os.path.join(tempfile.gettempdir(), "gptoss_tinystories_valid.txt")
    
    if not os.path.exists(path):
        urllib.request.urlretrieve(STORIES_URL, path)
    
    with open(path, mode="r", encoding="utf-8", errors="ignore") as file:
        result = file.read(max_chars)
    
    return result

# Step 2 - CharTokenizer
import torch


class CharTokenizer:
    def __init__(self, text):
        self.itos = sorted(list(set(text)))
        self.stoi = {symbol:i for i,symbol in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, s):
        return torch.tensor([index for char in s if (index := self.stoi.get(char, None)) != None],
                             dtype=torch.long)

    def decode(self, ids):
        return "".join(map(lambda idx: self.itos[idx], ids))

# Step 3 - get_batch
import torch


def get_batch(data, block_size, batch_size, generator=None):
    starts = torch.randint(0,len(data) - block_size - 1,(batch_size,), generator=generator)
    x = [data[s:s + block_size] for s in starts]
    y = [data[s+1:s + block_size + 1] for s in starts]

    x = torch.stack(x, dim=0)
    y = torch.stack(y, dim=0)

    return (x,y)

# Step 4 - CausalSelfAttention
import math
import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3*d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        qkv = self.qkv(x)
        q,k,v = qkv.chunk(3, dim=-1)

        q = q.reshape(q.shape[0],q.shape[1],self.n_heads, self.head_dim).transpose(1,2)
        k = k.reshape(k.shape[0],k.shape[1],self.n_heads, self.head_dim).transpose(1,2)
        v = v.reshape(v.shape[0],v.shape[1],self.n_heads, self.head_dim).transpose(1,2)

        mask = torch.triu(torch.ones(q.shape[-2], q.shape[-2], dtype=bool), diagonal=1)
        attn_scores = torch.softmax(((q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])).masked_fill(mask, 
                                                                                        float("-inf")), dim=-1)
        v = self.attn_drop(attn_scores) @ v
        z = self.resid_drop(self.proj(v.transpose(2,1).flatten(start_dim=-2,end_dim=-1)))

        return z

# Step 5 - GPT2MLP
import torch
import torch.nn as nn
import torch.nn.functional as F


class GPT2MLP(nn.Module):
    def __init__(self, d_model, dropout=0.0):
        super().__init__()

        self.fc = nn.Linear(d_model, 4 * d_model)
        self.proj = nn.Linear(4*d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x), approximate="tanh")))

# Step 6 - GPT2
import torch
import torch.nn as nn


class GPT2Block(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)     
        self.attn = CausalSelfAttention(d_model, n_heads, dropout) 
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = GPT2MLP(d_model, dropout)
        
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x)) 

        return x

class GPT2(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, block_size, dropout=0.1):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([GPT2Block(d_model,n_heads,dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.block_size = block_size
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.wte.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear):
                if module.bias is not None:
                    nn.init.zeros_(module.bias)


    def forward(self, idx):
        embs = self.drop(self.wte(idx) + self.wpe(torch.arange(idx.shape[1], device=idx.device)))

        for block in self.blocks:
            embs = block(embs)

        embs = self.ln_f(embs)
        logits = self.head(embs)

        return logits

