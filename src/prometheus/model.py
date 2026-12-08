from prometheus.config import ModelConfig
from torch import Tensor, nn
from prometheus.layer import Layer
from prometheus.rms_norm import RMSNorm
from prometheus.embed_tokens import EmbedTokens

class Model(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.embed_tokens = EmbedTokens(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Layer(config.hidden_size, config.intermediate_size, config.rms_norm_eps, config.num_heads, config.num_kv_heads)
            for _ in range(config.num_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x: Tensor) -> Tensor:
        x = self.embed_tokens(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)

        logits = self.embed_tokens.logits(x)

        return logits