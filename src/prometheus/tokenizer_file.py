"""Tokenizer data: parse a Hugging Face byte-level BPE `tokenizer.json` into a `TokenizerData`."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class TokenizerFileError(ValueError):
    """A `tokenizer.json` that is malformed or describes a tokenizer this project does not implement."""


@dataclass(frozen=True)
class TokenizerData:
    vocab: dict[str, int]
    """Token string to id, special tokens included. Strings use the byte-level alphabet."""
    merges: list[tuple[str, str]]
    """Pairs to merge, in the file's order: the earlier the pair, the higher its priority."""
    special_tokens: dict[str, int]
    """Special token text to id, e.g. `<|im_start|>`. Plain text, not the byte-level alphabet."""


# Settings that change the token ids. Each maps to the only accepted value.
_REQUIRED_VALUES: dict[str, Any] = {
    "normalizer": None,
    "post_processor": None,
    "truncation": None,
    "padding": None,
}
_REQUIRED_MODEL_VALUES: dict[str, Any] = {
    "type": "BPE",
    "dropout": None,
    "unk_token": None,
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
    "byte_fallback": False,
    "ignore_merges": False,
}
_REQUIRED_TOKEN_VALUES: dict[str, Any] = {
    "special": True,
    "normalized": False,
    "lstrip": False,
    "rstrip": False,
    "single_word": False,
}
# `trim_offsets` is left out: it only affects character offsets, never ids.
_REQUIRED_PRE_TOKENIZERS: list[dict[str, Any]] = [
    {"type": "Digits", "individual_digits": True},
    {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
]


def load_tokenizer_file(path: str | Path) -> TokenizerData:
    """Read and parse a `tokenizer.json` file."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise TokenizerFileError(f"{path}: cannot read: {error}") from error
    except ValueError as error:  # invalid JSON or invalid UTF-8
        raise TokenizerFileError(f"{path}: invalid JSON: {error}") from error
    try:
        return parse_tokenizer_file(raw)
    except TokenizerFileError as error:
        raise TokenizerFileError(f"{path}: {error}") from error


def parse_tokenizer_file(raw: Any) -> TokenizerData:
    """Validate a parsed `tokenizer.json` object and build a `TokenizerData` from it."""
    raw = _typed(raw, dict, "tokenizer.json")
    _check_values(raw, _REQUIRED_VALUES, "")
    _check_pre_tokenizer(raw.get("pre_tokenizer"))
    decoder = _typed(raw.get("decoder"), dict, "decoder")
    _check_values(decoder, {"type": "ByteLevel"}, "decoder.")

    model = _typed(raw.get("model"), dict, "model")
    _check_values(model, _REQUIRED_MODEL_VALUES, "model.")
    vocab = _parse_vocab(model.get("vocab"))
    return TokenizerData(
        vocab=vocab,
        merges=_parse_merges(model.get("merges"), vocab),
        special_tokens=_parse_special_tokens(raw.get("added_tokens"), vocab),
    )


def _check_pre_tokenizer(value: Any) -> None:
    pre_tokenizer = _typed(value, dict, "pre_tokenizer")
    _check_values(pre_tokenizer, {"type": "Sequence"}, "pre_tokenizer.")
    steps = _typed(pre_tokenizer.get("pretokenizers"), list, "pre_tokenizer.pretokenizers")
    if len(steps) != len(_REQUIRED_PRE_TOKENIZERS):
        raise TokenizerFileError(
            f"pre_tokenizer must have {len(_REQUIRED_PRE_TOKENIZERS)} steps, got {len(steps)}"
        )
    for i, (step, required) in enumerate(zip(steps, _REQUIRED_PRE_TOKENIZERS)):
        name = f"pre_tokenizer.pretokenizers[{i}]"
        _check_values(_typed(step, dict, name), required, f"{name}.")


def _parse_vocab(value: Any) -> dict[str, int]:
    vocab = _typed(value, dict, "model.vocab")
    if not vocab:
        raise TokenizerFileError("model.vocab is empty")
    for token, token_id in vocab.items():
        _typed(token_id, int, f"model.vocab[{token!r}]")
    # Ids index the rows of the embedding matrix, so they must be exactly 0 .. len(vocab) - 1.
    if set(vocab.values()) != set(range(len(vocab))):
        raise TokenizerFileError(f"model.vocab ids must be unique and cover 0 to {len(vocab) - 1}")
    return vocab


def _parse_merges(value: Any, vocab: dict[str, int]) -> list[tuple[str, str]]:
    merges: list[tuple[str, str]] = []
    for i, entry in enumerate(_typed(value, list, "model.merges")):
        # Older files write a merge as "a b", newer ones as ["a", "b"].
        pair = entry.split(" ") if isinstance(entry, str) else entry
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(part, str) and part for part in pair)
        ):
            raise TokenizerFileError(f"model.merges[{i}] must be a pair of tokens, got {entry!r}")
        left, right = pair
        for token in (left, right, left + right):
            if token not in vocab:
                raise TokenizerFileError(f"model.merges[{i}]: {token!r} is not in the vocabulary")
        merges.append((left, right))
    if len(set(merges)) != len(merges):
        raise TokenizerFileError("model.merges contains duplicate pairs")
    return merges


def _parse_special_tokens(value: Any, vocab: dict[str, int]) -> dict[str, int]:
    special_tokens: dict[str, int] = {}
    for i, entry in enumerate(_typed(value, list, "added_tokens")):
        name = f"added_tokens[{i}]"
        token = _typed(entry, dict, name)
        _check_values(token, _REQUIRED_TOKEN_VALUES, f"{name}.")
        content = _typed(token.get("content"), str, f"{name}.content")
        token_id = _typed(token.get("id"), int, f"{name}.id")
        if not content:
            raise TokenizerFileError(f"{name}.content is empty")
        if vocab.get(content) != token_id:
            raise TokenizerFileError(
                f"{name}: {content!r} has id {token_id}, but {vocab.get(content)} in model.vocab"
            )
        special_tokens[content] = token_id
    return special_tokens


def _check_values(raw: dict[str, Any], required: dict[str, Any], prefix: str) -> None:
    """Check the settings present in `raw`; a missing one counts as the required value, except `type`."""
    for key, expected in required.items():
        value = raw.get(key) if key == "type" else raw.get(key, expected)
        if value != expected or type(value) is not type(expected):
            raise TokenizerFileError(f"{prefix}{key} must be {expected!r}, got {value!r}")


def _typed[T](value: Any, expected: type[T], name: str) -> T:
    # An exact type check, because bool is a subclass of int in Python.
    if type(value) is not expected:
        raise TokenizerFileError(f"{name} must be a {expected.__name__}, got {type(value).__name__}")
    return value
