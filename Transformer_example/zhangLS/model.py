import os
import requests
import math
import tiktoken
import torch
import torch.nn as nn
import json
from torch.nn import functional as F


# Hyperparameters
batch_size = 4
context_length = 16
d_model = 64
num_blocks = 8
num_heads = 4
learning_rate = 0.001
dropout = 0.1
max_iters = 500
eval_interval = 50
eval_iters = 20
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TORCH_SEED = 42
torch.manual_seed(TORCH_SEED)


# 确保数据文件夹存在
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True) # 提前建好模型保存文件夹

# Load the training data
if not os.path.exists('data/sales_textbook.txt'):
    with open('data/sales_textbook.txt', 'w') as f:
        f.write(requests.get('https://huggingface.co/datasets/goendalf666/sales-textbook_for_convincing_and_selling/raw/main/sales_textbook.txt').text)

with open('data/sales_textbook.txt', 'r') as f:
    text = f.read()

# Tokenize the text
encoding =tiktoken.get_encoding("cl100k_base")
tokenized_text = encoding.encode(text)
vocab_size = encoding.n_vocab

# 划分数据
train_size = int(len(tokenized_text) * 0.9)
train_data = torch.tensor(tokenized_text[:train_size], dtype=torch.long)
val_data = torch.tensor(tokenized_text[train_size:], dtype=torch.long)


class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(d_model * 4, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, context_length, dropout):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)

        self.Wo = nn.Linear(d_model, d_model)

        self.register_buffer(
            'mask',
            torch.tril(torch.ones(context_length, context_length)).view(1, 1, context_length, context_length)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: [4, 16, 64]
        B, T, C = x.shape

        # 1. 线性映射
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        # 2. 拆多头
        # [B, T, d_model] -> [B, T, num_heads, head_dim] -> [B, num_heads, T, head_dim]
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. 计算缩放点积注意力
        # Q,K,V[4, 8, 16, 8]
        # Q 乘 K 的转置: [B, num_heads, T, T]
        # 注意缩放因子是 sqrt(head_dim)，不是 sqrt(d_model)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 4. 应用因果掩码 (切片操作防止 T != context_length 时报错)
        scores = scores.masked_fill(self.mask[:,:,:T,:T] == 0, float('-inf'))

        # 5. Softmax 归一化得到注意力权重
        attn_weight = F.softmax(scores, dim=-1)
        attn_weight = self.dropout(attn_weight)

        # 6. 权重乘以 V
        out = torch.matmul(attn_weight, V)

        # 7. 拼接多头
        # 注意：view 之前必须用 contiguous() 确保内存连续
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # out = out.transpose(1, 2).reshape(B, T, C)

        # 8. 最后的线性映射
        out = self.Wo(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, context_length, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mha = MultiHeadAttention(d_model, num_heads, context_length, dropout)
        self.ffn = FeedForwardNetwork(d_model)

    def forward(self, x):
        # Pre-LN 结构：先 LayerNorm，再过 Attention，最后加残差连接
        x = x + self.mha(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_blocks, num_heads, context_length, dropout):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # 位置编码 (优化：用 register_buffer 只算一次)
        position = torch.arange(context_length).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(context_length, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pos_embedding', pe.unsqueeze(0))
        # pos[1,context_length, d_model]

        # 堆叠 TransformerBlock
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, context_length, dropout)
            for _ in range(num_blocks)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets = None):
        # [B,T]
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        # [B,T,C]

        # 加位置编码
        x = tok_emb + self.pos_embedding[:,:T,:]
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        # [B,T,V] V:(Vocab Size)：词表大小

        loss = None
        if targets is not None:
            B,T,C = logits.shape
            logits_reshaped = logits.view(B*T,C)
            targets_reshaped = targets.view(B*T)
            loss = F.cross_entropy(logits_reshaped, targets_reshaped)

        return logits, loss

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - context_length, (batch_size, 1))
    offsets = torch.arange(context_length)
    x_indices = ix + offsets    # [B,T]
    x = data[x_indices]
    y = data[x_indices+1]
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

if __name__ == '__main__':
    model = MiniGPT(vocab_size, d_model, num_blocks, num_heads, context_length, dropout)
    model = model.to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    print("开始训练...")
    history = {'iter': [], 'train_loss': [], 'val_loss': []}
    for iter in range(max_iters):
        # 评估
        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss(model)
            print(f"Step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            history['iter'].append(iter)
            history['train_loss'].append(losses['train'])
            history['val_loss'].append(losses['val'])

            # 保存模型权重 (Checkpoint)
            checkpoint = {
                'model_state_dict': model.state_dict(),  # 模型参数
                'optimizer_state_dict': optimizer.state_dict(),  # 优化器状态 (用于断点续训)
                'iter': iter,  # 记录训练步数
                'loss': losses['val']  # 记录当前loss
            }
            save_path = f'models/gpt_ckpt_step_{iter}.pth'
            torch.save(checkpoint, save_path)
            # 同时也保存一个最新的，方便调用
            torch.save(checkpoint, 'models/gpt_latest.pth')

        # 获取数据
        x_b, y_b = get_batch('train')

        # 前向传播
        logits, loss = model(x_b, y_b)

        # 清空梯度
        optimizer.zero_grad(set_to_none=True)

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

    with open('loss_history.json', 'w') as f:
        json.dump(history, f)
    print("Loss 数据已保存至 loss_history.json")
    print("训练完成！最终模型已保存至 models/gpt_latest.pth")