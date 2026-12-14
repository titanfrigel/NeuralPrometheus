import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer

from prometheus.tokenizer_file import (
    TokenizerFileError,
    load_tokenizer_file,
    parse_tokenizer_file,
)


def _special(token_id: int, content: str) -> dict[str, Any]:
    return {"id": token_id, "content": content, "single_word": False, "lstrip": False,
            "rstrip": False, "normalized": False, "special": True}


def _smollm2() -> dict[str, Any]:
    """SmolLM2's tokenizer.json structure, with a tiny vocabulary."""
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [_special(0, "<|endoftext|>"), _special(1, "<|im_start|>")],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Digits", "individual_digits": True},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                 "use_regex": True},
            ],
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                    "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": {"<|endoftext|>": 0, "<|im_start|>": 1, "Ġ": 2, "t": 3, "h": 4, "e": 5,
                      "Ġt": 6, "he": 7, "Ġthe": 8},
            "merges": ["Ġ t", "h e", "Ġt he"],
        },
    }


def test_parses_smollm2_structure() -> None:
    raw = _smollm2()
    data = parse_tokenizer_file(raw)

    assert data.vocab == raw["model"]["vocab"]
    assert data.merges == [("Ġ", "t"), ("h", "e"), ("Ġt", "he")]
    assert data.special_tokens == {"<|endoftext|>": 0, "<|im_start|>": 1}


def test_vocab_matches_tokenizers() -> None:
    raw = _smollm2()
    reference = Tokenizer.from_str(json.dumps(raw))
    assert parse_tokenizer_file(raw).vocab == reference.get_vocab(with_added_tokens=True)


def test_accepts_merges_written_as_lists() -> None:
    raw = _smollm2()
    expected = parse_tokenizer_file(raw).merges
    raw["model"]["merges"] = [["Ġ", "t"], ["h", "e"], ["Ġt", "he"]]
    assert parse_tokenizer_file(raw).merges == expected


def _set(*path: Any) -> Callable[[dict[str, Any]], None]:
    """An edit that sets the value at `path[:-1]` to `path[-1]`."""
    *parents, key, value = path

    def edit(raw: Any) -> None:
        for parent in parents:
            raw = raw[parent]
        raw[key] = value

    return edit


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_set("normalizer", {"type": "NFC"}), "normalizer must be None"),
        (_set("post_processor", {"type": "ByteLevel"}), "post_processor must be None"),
        (_set("pre_tokenizer", None), "pre_tokenizer must be a dict"),
        (_set("pre_tokenizer", "pretokenizers", []), "must have 2 steps"),
        (_set("pre_tokenizer", "pretokenizers", 0, "individual_digits", False), "individual_digits"),
        (_set("pre_tokenizer", "pretokenizers", 1, "add_prefix_space", True), "add_prefix_space"),
        (_set("decoder", "type", "WordPiece"), "decoder.type"),
        (_set("model", None), "model must be a dict"),
        (_set("model", "type", "Unigram"), "model.type must be 'BPE'"),
        (_set("model", "type", None), "model.type must be 'BPE'"),
        (_set("model", "ignore_merges", True), "model.ignore_merges"),
        (_set("model", "vocab", {}), "model.vocab is empty"),
        (_set("model", "vocab", "t", "3"), "must be a int"),
        (_set("model", "vocab", "t", True), "must be a int"),
        (_set("model", "vocab", "t", 4), "unique and cover 0 to 8"),
        (_set("model", "vocab", "t", 99), "unique and cover 0 to 8"),
        (_set("model", "merges", None), "model.merges must be a list"),
        (_set("model", "merges", 0, "Ġ t h"), "must be a pair"),
        (_set("model", "merges", 0, "Ġt"), "must be a pair"),
        (_set("model", "merges", 0, ["Ġ", 3]), "must be a pair"),
        (_set("model", "merges", 0, "Ġ z"), "'z' is not in the vocabulary"),
        (_set("model", "merges", 0, "t h"), "'th' is not in the vocabulary"),
        (_set("model", "merges", 1, "Ġ t"), "duplicate pairs"),
        (_set("added_tokens", None), "added_tokens must be a list"),
        (_set("added_tokens", 0, "lstrip", True), r"added_tokens\[0\].lstrip"),
        (_set("added_tokens", 0, "id", 5), "has id 5, but 0"),
        (_set("added_tokens", 0, "content", "<new>"), "has id 0, but None"),
    ],
)
def test_rejects(edit: Callable[[dict[str, Any]], None], message: str) -> None:
    raw = _smollm2()
    edit(raw)
    with pytest.raises(TokenizerFileError, match=message):
        parse_tokenizer_file(raw)


def test_rejects_non_object() -> None:
    with pytest.raises(TokenizerFileError, match="must be a dict"):
        parse_tokenizer_file([])


def test_load_reads_utf8(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(_smollm2(), ensure_ascii=False), encoding="utf-8")
    assert load_tokenizer_file(path) == parse_tokenizer_file(_smollm2())


@pytest.mark.parametrize(
    ("content", "message"),
    [(b"{", "invalid JSON"), (b"\xff", "invalid JSON"), (b"[]", "must be a dict")],
)
def test_load_errors_name_the_file(tmp_path: Path, content: bytes, message: str) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_bytes(content)
    with pytest.raises(TokenizerFileError, match=message) as error:
        load_tokenizer_file(path)
    assert str(path) in str(error.value)


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(TokenizerFileError, match="cannot read"):
        load_tokenizer_file(tmp_path / "missing.json")
