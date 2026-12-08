import torch
from torch import nn, Tensor
from prometheus.linear import Linear

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_attention_heads: int, num_key_value_heads: int) -> None:
        super().__init__()

        self.k_proj = Linear(hidden_size // (num_attention_heads // num_key_value_heads), hidden_size)
        self.o_proj = Linear(hidden_size, hidden_size)
        self.q_proj = Linear(hidden_size, hidden_size)
        self.v_proj = Linear(hidden_size // (num_attention_heads // num_key_value_heads), hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)

        return x