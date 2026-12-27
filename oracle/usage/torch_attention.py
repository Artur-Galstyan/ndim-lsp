import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, block_size: int):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * self.head_dim**-0.5
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, dim, num_heads, block_size):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, num_heads, block_size)
        self.ln_2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size=65, block_size=32, dim=48, depth=2, num_heads=4):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, dim)
        self.wpe = nn.Embedding(block_size, dim)
        self.blocks = nn.ModuleList([Block(dim, num_heads, block_size) for _ in range(depth)])
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, idx: Int[Tensor, "batch time"], targets=None):
        B, T = idx.shape
        tok_emb = self.wte(idx)
        pos_emb = self.wpe(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))  # no shape: an annotated function with an array for a default of None
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]  # no shape: an axis that grows in a loop
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)  # no shape: an axis that grows in a loop
        return idx


def token_entropy(logits: Float[Tensor, "batch time vocab"]) -> Float[Tensor, "batch time"]:
    log_p = logits.log_softmax(dim=-1)
    entropy = -(log_p.exp() * log_p).sum(-1)
    return entropy


if __name__ == "__main__":
    torch.manual_seed(1337)
    data = torch.randint(0, 65, (1000,))
    starts = torch.randint(len(data) - 16, (4,))
    x = torch.stack([data[i : i + 16] for i in starts])  # no shape: depends on the data
    y = torch.stack([data[i + 1 : i + 17] for i in starts])  # no shape: depends on the data
    model = GPT()
    logits, loss = model(x, y)  # no shape: depends on the data, and two returns that differ
    entropy = token_entropy(logits)  # no shape: depends on the data
    context = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(context, max_new_tokens=5)[0]  # no shape: an axis that grows in a loop
    print(loss.item(), entropy.mean(), out.tolist())
