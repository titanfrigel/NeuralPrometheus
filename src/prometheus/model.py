import torch
from prometheus.model_config import ModelConfig
from torch import Tensor, nn
from prometheus.layer import Layer
from prometheus.rms_norm import RMSNorm
from prometheus.embed_tokens import EmbedTokens
from prometheus.rotary_embedding import RotaryEmbedding

class Model(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.embed_tokens = EmbedTokens(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Layer(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        self.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta, config.max_seq_len)

    def forward(self, x: Tensor) -> Tensor:
        # x : (batch, number of tokens (token id))

        positions = torch.arange(x.shape[1], device=x.device)  # later, with a KV cache: start at the cache length
        cos, sin = self.rotary_emb(positions)

        x = self.embed_tokens(x) # (batch, number of tokens, embedding_dim/hidden_size)

        for layer in self.layers:
            x = layer(x, cos, sin)

        x = self.norm(x)

        logits = self.embed_tokens.logits(x) # (batch, number of tokens, vocab_size)

        return logits