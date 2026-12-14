import re
import unicodedata

from prometheus.tokenizer_data import TokenizerData

# Unicode whitespace. Python's \s also matches \x1c-\x1f, which the reference pattern does not.
_SPACE = r"\t-\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"

# GPT-2's pattern without its number branch: numbers are split off before it runs.
# [^\W_] is therefore "any letter", and (?:[^\w<space>]|_) "neither a letter nor a space".
_CHUNK = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?[^\W_]+"
    rf"| ?(?:[^\w{_SPACE}]|_)+"
    rf"|[{_SPACE}]+(?![^{_SPACE}])"  # leaves the last space to the word that follows
    rf"|[{_SPACE}]+"
)


def _byte_to_char() -> dict[int, str]:
    """GPT-2's byte alphabet: printable bytes keep their character, the others move to U+0100 and up."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    others = [byte for byte in range(256) if byte not in printable]

    return {byte: chr(byte) for byte in printable} | {byte: chr(256 + i) for i, byte in enumerate(others)}


_BYTE_TO_CHAR = _byte_to_char()
_CHAR_TO_BYTE = {char: byte for byte, char in _BYTE_TO_CHAR.items()}


def _split_chunks(text: str) -> list[str]:
    """Cut text into the chunks that merges never cross: each number alone, then GPT-2's pattern."""
    chunks = []
    start = 0

    for i, char in enumerate(text):
        if unicodedata.category(char).startswith("N"):
            chunks += _CHUNK.findall(text, start, i)
            chunks.append(char)
            start = i + 1

    return chunks + _CHUNK.findall(text, start)


class Tokenizer:
    def __init__(self, tokenizer_data: TokenizerData) -> None:
        self.vocab = tokenizer_data.vocab
        self.special_tokens = tokenizer_data.special_tokens
        self.ranks = {pair: rank for rank, pair in enumerate(tokenizer_data.merges)}

        special_ids = set(self.special_tokens.values())
        self.id_to_bytes = {
            id: token.encode("utf-8") if id in special_ids else bytes(_CHAR_TO_BYTE[char] for char in token)
            for token, id in self.vocab.items()
        }

        # Longest first, so a special token wins over another one that is its prefix
        specials = sorted(self.special_tokens, key=len, reverse=True)
        self.special_pattern = re.compile("(" + "|".join(map(re.escape, specials)) + ")") if specials else None

        self.cache: dict[str, list[int]] = {}

    def encode(self, text: str) -> list[int]:
        # The capturing group makes split() keep the special tokens, in place
        parts = self.special_pattern.split(text) if self.special_pattern else [text]
        ids = []

        for part in parts:
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
                continue

            for chunk in _split_chunks(part):
                if chunk not in self.cache:
                    self.cache[chunk] = self._encode_chunk(chunk)
                ids += self.cache[chunk]

        return ids

    def decode(self, ids: list[int]) -> str:
        # Join the bytes first: one character can be spread over several tokens
        return b"".join(self.id_to_bytes[id] for id in ids).decode("utf-8", errors="replace")

    def _encode_chunk(self, chunk: str) -> list[int]:
        chars = [_BYTE_TO_CHAR[byte] for byte in chunk.encode("utf-8")]
        # SmolLM2's vocabulary lacks a few rare bytes; like the reference, drop them
        tokens = [char for char in chars if char in self.vocab]

        while len(tokens) > 1:
            best = min(zip(tokens, tokens[1:]), key=lambda pair: self.ranks.get(pair, len(self.ranks)))
            if best not in self.ranks:
                break
            tokens = self._merge(tokens, best)

        return [self.vocab[token] for token in tokens]

    @staticmethod
    def _merge(tokens: list[str], pair: tuple[str, str]) -> list[str]:
        """Join every occurrence of pair, from left to right."""
        merged = []
        i = 0

        while i < len(tokens):
            if tuple(tokens[i : i + 2]) == pair:
                merged.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                merged.append(tokens[i])
                i += 1

        return merged
