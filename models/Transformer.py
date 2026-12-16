import torch
from torch import nn
from models.SequentialNetwork import FeedForward
import torch.nn.functional as F 

class Transformer(nn.Module):
    def __init__(self, vocab_size: int, num_embed: int, block_size: int, num_heads: int, num_layers: int):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, num_embed)
        self.pos_embedding = nn.Embedding(block_size, num_embed)
        self.lm_head = nn.Linear(num_embed, vocab_size)
        self.blocks = nn.Sequential(
            *[Block(num_embed, num_heads, block_size) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(num_embed)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, X):
        # Gets the batch size and sequence length (num tokens in each sequence)
        # During training that is block size, during gneeration it can be shorter
        B, T = X.shape
        tokens = self.token_embedding(X)
        positions = self.pos_embedding(torch.arange(T, device=X.device))
        hidden = tokens + positions
        hidden = self.blocks(hidden)
        hidden = self.ln_f(hidden)
        return self.lm_head(hidden)

class Head(nn.Module):
    # From the hidden state, compute three vectors
    # Query q_t, h_t · w_q, what is being looked for (search query)
    # Key k_j, h_j · w_k, what is contaied as matched against queries (ks) (document title/tags)
    # Value v_j, h_j · w_v, what is given if selected, (document contents)
    # Weight from position t to position j depends on how well q_t matches k_j
    # With dot product q_t · k_j

    def __init__(self, num_embed: int, head_size: int, block_size: int):
        super().__init__()
        # B is batch size
        # T is sequence length
        # C is embedding size
        # V is vocabulary size
        self.head_size = head_size
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.query = nn.Linear(num_embed, head_size, bias=False)
        self.key = nn.Linear(num_embed, head_size, bias=False)
        self.value = nn.Linear(num_embed, head_size, bias=False)
        self.dropout = nn.Dropout(0.1)

    def forward(self, X):
        B, T, C = X.shape
        Q = self.query(X)
        K = self.key(X)
        V = self.value(X)
        S = Q @ K.transpose(-2, -1) * self.head_size**-0.5
        S = S.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        weights = F.softmax(S, dim=-1)
        weights = self.dropout(weights)
        return weights @ V


class MultiHead(nn.Module):
    def __init__(self, num_embed, num_heads, block_size):
        super().__init__()
        self.head_size = num_embed // num_heads
        assert num_embed % num_heads == 0
        self.heads = nn.ModuleList([
            Head(num_embed, self.head_size, block_size) for _ in range(num_heads)
        ])
        self.proj = nn.Linear(num_embed, num_embed)
        self.dropout = nn.Dropout(0.1)

    def forward(self, X):
        concat_out = torch.cat([h(X) for h in self.heads], dim=-1)
        return self.dropout(self.proj(concat_out))


class Block(nn.Module):
    def __init__(self, num_embed, num_heads, block_size):
        super().__init__()
        self.sa = MultiHead(num_embed, num_heads, block_size)
        self.ffwd = FeedForward(num_embed)
        self.ln1 = nn.LayerNorm(num_embed)
        self.ln2 = nn.LayerNorm(num_embed)

    def forward(self, X):
        X = X + self.sa(self.ln1(X))
        X = X + self.ffwd(self.ln2(X))
        return X
