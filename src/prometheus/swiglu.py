import torch
from torch import nn, Tensor
from prometheus.linear import Linear

class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()

        self.down_proj = Linear(intermediate_size, hidden_size, bias=False)
        self.gate_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        xgate = self.gate_proj(x)
        xup = self.up_proj(x)

        silu = xgate / (1 + torch.exp(-xgate))

        siluup = silu * xup

        return self.down_proj(siluup)