import torch
from torch import nn, Tensor


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float, max_seq_len: int) -> None:
        super().__init__()

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(max_seq_len).float()
        angles = torch.outer(positions, inv_freq)
        angles = torch.cat((angles, angles), dim=-1)

        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        return self.get_buffer("cos")[positions], self.get_buffer("sin")[positions]

def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2

    rotated_half = torch.cat((-x[..., half:], x[..., :half]), dim=-1) # half pairs of (-i + half, i)

    return x * cos + rotated_half * sin # (a (i+half), b(i)) -> (a cos - b sin, a sin + b cos)