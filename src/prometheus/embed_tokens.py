import torch
from torch import nn, Tensor

class EmbedTokens(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()

        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))

    def forward(self, x: Tensor) -> Tensor:
        return self.weight[x]

    def logits(self, x: Tensor) -> Tensor:
        return x @ self.weight.T