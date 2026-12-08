import torch
from torch import nn, Tensor

# x @ W + b
class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()

        self.weight = nn.Parameter(torch.empty((out_features, in_features)))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        if (self.bias is not None):
            return x @ self.weight.T + self.bias
        else:
            return x @ self.weight.T