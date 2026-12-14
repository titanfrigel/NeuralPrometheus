import torch
import math
from torch import nn, Tensor
from prometheus.model_config import ModelConfig
from prometheus.linear import Linear
from prometheus.rotary_embedding import apply_rope

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.kv_group_size = config.kv_group_size

        self.q_proj = Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        B, S, _ = x.shape

        query = self.q_proj(x) # (batch, seq_len, head_dim * num_heads)
        key = self.k_proj(x) # (batch, seq_len, head_dim * num_kv_heads)
        value = self.v_proj(x) # //

        query = query.reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2) # (batch, num_heads, seq_len, head_dim)
        key = key.reshape(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2) # (batch, num_kv_heads, seq_len, head_dim)
        value = value.reshape(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2) # //

        query = apply_rope(query, cos, sin) # Positional embedding equivalent (RoPE)
        key = apply_rope(key, cos, sin) # //

        key = key.repeat_interleave(self.kv_group_size, dim=1) # (batch, num_heads, seq_len, head_dim)
        value = value.repeat_interleave(self.kv_group_size, dim=1) # //

        scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)

        mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))  # To not look into future

        weight = torch.softmax(scores, dim=-1)

        output = weight @ value # (batch, num_heads, seq_len, head_dim)

        output = output.transpose(1, 2) # (batch, seq_len, num_heads, head_dim)
        output = output.reshape(*output.shape[:-2], self.hidden_size) # (batch, seq_len, num_heads * head_dim)

        output = self.o_proj(output) # (batch, seq_len, hidden_size/embedding_size)

        return output