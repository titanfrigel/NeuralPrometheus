import json
from typing import Any

import pytest
from transformers import LlamaConfig

from prometheus.model_config import ModelConfigError, ModelConfig, load_model_config, parse_config

# The fields of SmolLM2's config.json files that differ between sizes; see _smollm2().
_SIZES = {
    "135M": dict(hidden_size=576, intermediate_size=1536, num_attention_heads=9,
                 num_hidden_layers=30, num_key_value_heads=3, rope_theta=100000),
    "360M": dict(hidden_size=960, intermediate_size=2560, num_attention_heads=15,
                 num_hidden_layers=32, num_key_value_heads=5, rope_theta=100000),
    "1.7B": dict(hidden_size=2048, intermediate_size=8192, num_attention_heads=32,
                 num_hidden_layers=24, num_key_value_heads=32, rope_theta=130000),
}


def _smollm2(size: str = "135M") -> dict[str, Any]:
    """A SmolLM2 base-model config.json, as published on the Hugging Face Hub."""
    return {
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "hidden_act": "silu",
        "initializer_range": 0.02,
        "max_position_embeddings": 8192,
        "model_type": "llama",
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-05,
        "rope_interleaved": False,
        "rope_scaling": None,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.40.1",
        "use_cache": True,
        "vocab_size": 49152,
        **_SIZES[size],
    }


@pytest.mark.parametrize("size", _SIZES)
def test_smollm2_matches_transformers(size: str) -> None:
    raw = _smollm2(size)
    ours = parse_config(raw)
    ref = LlamaConfig(**raw)

    assert ours.vocab_size == ref.vocab_size
    assert ours.hidden_size == ref.hidden_size
    assert ours.intermediate_size == ref.intermediate_size
    assert ours.num_layers == ref.num_hidden_layers
    assert ours.num_heads == ref.num_attention_heads
    assert ours.num_kv_heads == ref.num_key_value_heads
    assert ours.head_dim == ref.head_dim
    assert ours.rms_norm_eps == ref.rms_norm_eps
    assert ours.max_seq_len == ref.max_position_embeddings
    assert ours.tie_embeddings == ref.tie_word_embeddings
    assert ours.kv_group_size == ref.num_attention_heads // ref.num_key_value_heads


def test_smollm2_135m_values() -> None:
    assert parse_config(_smollm2("135M")) == ModelConfig(
        vocab_size=49152, hidden_size=576, intermediate_size=1536, num_layers=30,
        num_heads=9, num_kv_heads=3, head_dim=64, rms_norm_eps=1e-5,
        rope_theta=100000.0, max_seq_len=8192, tie_embeddings=True,
    )


def test_1_7b_is_plain_multi_head_attention() -> None:
    config = parse_config(_smollm2("1.7B"))
    assert config.kv_group_size == 1
    assert config.rope_theta == 130000.0


def test_optional_fields_take_defaults() -> None:
    raw = _smollm2()
    for key in ("rope_interleaved", "architectures", "num_key_value_heads",
                "tie_word_embeddings"):
        del raw[key]
    config = parse_config(raw)
    assert config.num_kv_heads == config.num_heads
    assert config.tie_embeddings is False


def test_explicit_head_dim_wins() -> None:
    raw = _smollm2() | {"head_dim": 128}
    assert parse_config(raw).head_dim == 128


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("model_type", "qwen2"),
        ("hidden_act", "gelu"),
        ("attention_bias", True),
        ("mlp_bias", True),
        ("rope_scaling", {"rope_type": "llama3", "factor": 8.0}),
        ("rope_interleaved", True),
        ("pretraining_tp", 2),
        ("architectures", ["MistralForCausalLM"]),
    ],
)
def test_unsupported_variant_is_rejected(key: str, value: Any) -> None:
    with pytest.raises(ModelConfigError, match=key):
        parse_config(_smollm2() | {key: value})


@pytest.mark.parametrize(
    "key",
    ["vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
     "num_attention_heads", "rms_norm_eps", "rope_theta", "max_position_embeddings"],
)
def test_missing_required_field_is_rejected(key: str) -> None:
    raw = _smollm2()
    del raw[key]
    with pytest.raises(ModelConfigError, match=f"missing required field {key}"):
        parse_config(raw)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hidden_size", 0),
        ("hidden_size", -576),
        ("hidden_size", 576.0),
        ("hidden_size", "576"),
        ("num_hidden_layers", True),
        ("vocab_size", None),
        ("rms_norm_eps", 0),
        ("rms_norm_eps", "1e-5"),
        ("rope_theta", -1.0),
        ("rope_theta", float("nan")),
        ("rms_norm_eps", False),
        ("tie_word_embeddings", "true"),
    ],
)
def test_bad_value_is_rejected(key: str, value: Any) -> None:
    with pytest.raises(ModelConfigError, match=key):
        parse_config(_smollm2() | {key: value})


def test_heads_must_divide_hidden_size() -> None:
    with pytest.raises(ModelConfigError, match="divisible by num_attention_heads"):
        parse_config(_smollm2() | {"num_attention_heads": 7})


def test_kv_heads_must_divide_heads() -> None:
    with pytest.raises(ModelConfigError, match="divisible by num_key_value_heads"):
        parse_config(_smollm2() | {"num_key_value_heads": 2})


def test_head_dim_must_be_even() -> None:
    with pytest.raises(ModelConfigError, match="head_dim must be even"):
        parse_config(_smollm2() | {"head_dim": 63})


def test_non_object_is_rejected() -> None:
    with pytest.raises(ModelConfigError, match="expected a JSON object"):
        parse_config([1, 2, 3])


def test_load_config_reads_a_file(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_smollm2()), encoding="utf-8")
    assert load_model_config(path) == parse_config(_smollm2())


def test_load_config_reports_invalid_json_with_the_path(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelConfigError, match="invalid JSON") as info:
        load_model_config(path)
    assert str(path) in str(info.value)


def test_load_config_reports_a_missing_file(tmp_path) -> None:
    with pytest.raises(ModelConfigError, match="cannot read"):
        load_model_config(tmp_path / "missing.json")


def test_load_config_prefixes_validation_errors_with_the_path(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_smollm2() | {"rope_scaling": {"factor": 2}}), encoding="utf-8")
    with pytest.raises(ModelConfigError, match="rope_scaling") as info:
        load_model_config(path)
    assert str(info.value).startswith(str(path))
