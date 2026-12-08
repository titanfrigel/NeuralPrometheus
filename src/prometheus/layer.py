from torch import nn, Tensor
from prometheus.rms_norm import RMSNorm
from prometheus.swiglu import SwiGLU
from prometheus.multi_head_self_attention import MultiHeadSelfAttention

class Layer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, rms_norm_eps: float, num_attention_heads: int, num_key_value_heads: int) -> None:
        super().__init__()

        self.input_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.self_attn = MultiHeadSelfAttention(hidden_size, num_attention_heads, num_key_value_heads)
        self.post_attention_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.mlp = SwiGLU(hidden_size, intermediate_size)

    def forward(self, x: Tensor) -> Tensor:
        a = self.input_layernorm(x)
        h = x + self.self_attn(a)
        m = self.post_attention_layernorm(h)
        y = h + self.mlp(m)

        return y