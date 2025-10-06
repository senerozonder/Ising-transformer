import os
import csv
import time
from tqdm import tqdm
import h5py
import math
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader

# Hyperparameters
SEQ_LEN = 6400
VOCAB = {-1:0, 1:1, 0:2}
VOCAB_SIZE = len(VOCAB)
MASK_TOKEN = VOCAB[0]
D_MODEL = 128
N_HEADS = 4
NUM_LAYERS = 1
FF_DIM = 512
BATCH_SIZE = 4
MASK_PROB = 0.06
EPOCHS = 10
TEMPERATURES = [1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,
                2.6,2.7,2.8,2.9,3.0,3.1,3.2,3.3,3.4,3.5,
                4.0,4.5,5.0,5.5,6.0,8.0,10,15,20]

class IsingDataset(Dataset):
    def __init__(self, data_rows):
        self.data = np.array(data_rows, dtype=int)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        row = self.data[i]
        tokens = [VOCAB[x] for x in row]
        labels = tokens.copy()
        mask = np.random.rand(SEQ_LEN) < MASK_PROB
        for idx, m in enumerate(mask):
            if m:
                tokens[idx] = MASK_TOKEN
            else:
                labels[idx] = -100
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=SEQ_LEN):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    def forward(self, x):
        return x + self.pe.unsqueeze(0)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_head = d_model // n_heads
        self.n_heads = n_heads
        self.scale = self.d_head ** -0.5
        self.q_lin = nn.Linear(d_model, d_model)
        self.k_lin = nn.Linear(d_model, d_model)
        self.v_lin = nn.Linear(d_model, d_model)
        self.out_lin = nn.Linear(d_model, d_model)
    def forward(self, x):
        B, S, _ = x.size()
        Q = self.q_lin(x).view(B, S, self.n_heads, self.d_head).transpose(1,2)
        K = self.k_lin(x).view(B, S, self.n_heads, self.d_head).transpose(1,2)
        V = self.v_lin(x).view(B, S, self.n_heads, self.d_head).transpose(1,2)
        scores = torch.matmul(Q, K.transpose(-2,-1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, V).transpose(1,2).contiguous().view(B, S, -1)
        return self.out_lin(out), attn

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, ff_dim, dropout=0.2):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, d_model),
        )
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        attn_out, attn_w = self.self_attn(x)
        x = self.norm1(x + self.drop(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.drop(ff_out))
        return x, attn_w

class TransformerMLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embed = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos_enc = PositionalEncoding(D_MODEL)
        self.layers = nn.ModuleList([
            EncoderLayer(D_MODEL, N_HEADS, FF_DIM) for _ in range(NUM_LAYERS)
        ])
        self.head = nn.Linear(D_MODEL, VOCAB_SIZE)
    def forward(self, x):
        x = self.token_embed(x) * math.sqrt(D_MODEL)
        x = self.pos_enc(x)
        all_attn = []
        for layer in self.layers:
            x, attn_w = layer(x)
            all_attn.append(attn_w)
        logits = self.head(x)
        return logits, all_attn

def main():
    # use all available GPUs
    device = torch.device('cuda')
    print(f'Using device(s): {torch.cuda.device_count()} GPUs')
    data = np.loadtxt('data-combined-2900x6400-lowT-to-highT.csv', delimiter=',', dtype=int)
    os.makedirs('attention-h5', exist_ok=True)

    history = []
    for i, T in enumerate(TEMPERATURES):
        start_time = time.time()
        print(f'Training {i+1}/{len(TEMPERATURES)} at T={T}')
        subset = data[i*100:(i+1)*100]
        ds = IsingDataset(subset)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

        model = TransformerMLM()
        # wrap for data-parallel across 4 GPUs
        model = nn.DataParallel(model, device_ids=list(range(torch.cuda.device_count())))
        model.to(device)

        optimizer = optim.Adam(model.parameters(), lr=2e-5)
        criterion = nn.CrossEntropyLoss(ignore_index=-100)

        for epoch in range(EPOCHS):
            model.train()
            for tokens, labels in tqdm(loader, desc=f"T={T} Epoch {epoch+1}/{EPOCHS}", leave=False):
                tokens, labels = tokens.to(device), labels.to(device)
                logits, _ = model(tokens)
                loss = criterion(logits.view(-1, VOCAB_SIZE), labels.view(-1))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(loss.item())

        # get attention from last layer (averaged over batch)
        model.eval()
        tokens, _ = next(iter(loader))
        tokens = tokens.to(device)
        with torch.no_grad():
            _, attn_list = model(tokens)
        last_attn = attn_list[-1].mean(dim=0)  # (heads, S, S)

        path = f'attention-h5/attention_weights_{i}.h5'
        with h5py.File(path, 'w') as hf:
            hf.create_dataset('attn', data=last_attn.cpu().numpy().astype(np.float32))

        elapsed = time.time() - start_time
        print(f"Saved attention to {path}")
        print(f"Finished T={T} in {elapsed:.1f}s\n")

    np.savetxt('attention-h5/loss_history_all.csv', np.array(history), delimiter=',')
    print('Saved loss history to attention-h5/loss_history_all.csv')

if __name__ == '__main__':
    main()

