import torch
from torch import nn, Tensor

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size))

    def forward(self, x: Tensor) -> Tensor:
        u = (x ** 2).mean(dim=-1, keepdim=True) # Last dim x² mean

        xc = x * torch.rsqrt(u + self.eps) # x / sqrt(u + eps) -> x * rsqrt(u + eps)

        y = xc * self.weight # xc * W

        return y