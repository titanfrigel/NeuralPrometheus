"""Model configuration: parse a Hugging Face Llama `config.json` into a `ModelConfig`."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ModelConfigError(ValueError):
    """A `config.json` that is malformed or describes a model this project does not implement."""


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_seq_len: int
    tie_embeddings: bool

    @property
    def kv_group_size(self) -> int:
        """Number of query heads that share one key/value head (1 means plain multi-head attention)."""
        return self.num_heads // self.num_kv_heads


# Fields that select a model variant this project does not implement. Each maps to the only
# accepted value; a missing field counts as that value, since older configs omit some of them.
_REQUIRED_VALUES: dict[str, Any] = {
    "model_type": "llama",
    "hidden_act": "silu",
    "attention_bias": False,
    "mlp_bias": False,
    "rope_scaling": None,
    "rope_interleaved": False,
    "pretraining_tp": 1,
}


def load_model_config(path: str | Path) -> ModelConfig:
    """Read and parse a `config.json` file."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ModelConfigError(f"{path}: cannot read: {error}") from error
    except json.JSONDecodeError as error:
        raise ModelConfigError(f"{path}: invalid JSON: {error}") from error
    try:
        return parse_config(raw)
    except ModelConfigError as error:
        raise ModelConfigError(f"{path}: {error}") from error


def parse_config(raw: Any) -> ModelConfig:
    """Validate a parsed `config.json` object and build a `ModelConfig` from it."""
    if not isinstance(raw, dict):
        raise ModelConfigError(f"expected a JSON object, got {type(raw).__name__}")

    for key, expected in _REQUIRED_VALUES.items():
        value = raw.get(key, expected)
        if value != expected or type(value) is not type(expected):
            raise ModelConfigError(f"{key} must be {expected!r}, got {value!r}")
    architectures = raw.get("architectures", ["LlamaForCausalLM"])
    if architectures != ["LlamaForCausalLM"]:
        raise ModelConfigError(f"architectures must be ['LlamaForCausalLM'], got {architectures!r}")

    hidden_size = _positive_int(raw, "hidden_size")
    num_heads = _positive_int(raw, "num_attention_heads")
    num_kv_heads = _positive_int(raw, "num_key_value_heads", default=num_heads)

    if "head_dim" in raw and raw["head_dim"] is not None:
        head_dim = _positive_int(raw, "head_dim")
    elif hidden_size % num_heads != 0:
        raise ModelConfigError(
            f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_heads})"
        )
    else:
        head_dim = hidden_size // num_heads

    if num_heads % num_kv_heads != 0:
        raise ModelConfigError(
            f"num_attention_heads ({num_heads}) must be divisible by "
            f"num_key_value_heads ({num_kv_heads})"
        )
    if head_dim % 2 != 0:
        raise ModelConfigError(f"head_dim must be even for rotary embeddings, got {head_dim}")

    tie_embeddings = raw.get("tie_word_embeddings", False)
    if not isinstance(tie_embeddings, bool):
        raise ModelConfigError(f"tie_word_embeddings must be a boolean, got {tie_embeddings!r}")

    return ModelConfig(
        vocab_size=_positive_int(raw, "vocab_size"),
        hidden_size=hidden_size,
        intermediate_size=_positive_int(raw, "intermediate_size"),
        num_layers=_positive_int(raw, "num_hidden_layers"),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=_positive_float(raw, "rms_norm_eps"),
        rope_theta=_positive_float(raw, "rope_theta"),
        max_seq_len=_positive_int(raw, "max_position_embeddings"),
        tie_embeddings=tie_embeddings,
    )


def _positive_int(raw: dict[str, Any], key: str, default: int | None = None) -> int:
    value = raw.get(key, default)
    if value is None:
        raise ModelConfigError(f"missing required field {key}")
    # bool is a subclass of int in Python, so True would otherwise pass as 1.
    if type(value) is not int or value <= 0:
        raise ModelConfigError(f"{key} must be a positive integer, got {value!r}")
    return value


def _positive_float(raw: dict[str, Any], key: str) -> float:
    if key not in raw:
        raise ModelConfigError(f"missing required field {key}")
    value = raw[key]
    if type(value) not in (int, float) or not value > 0:
        raise ModelConfigError(f"{key} must be a positive number, got {value!r}")
    return float(value)
