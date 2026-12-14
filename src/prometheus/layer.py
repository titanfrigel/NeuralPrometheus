from torch import nn, Tensor
from prometheus.model_config import ModelConfig
from prometheus.rms_norm import RMSNorm
from prometheus.swiglu import SwiGLU
from prometheus.multi_head_self_attention import MultiHeadSelfAttention

class Layer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = MultiHeadSelfAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        a = self.input_layernorm(x)
        h = x + self.self_attn(a, cos, sin)
        m = self.post_attention_layernorm(h)
        y = h + self.mlp(m)

        return y