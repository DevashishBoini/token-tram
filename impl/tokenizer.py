"""Text to token ids and back, with the tokenizer file of the model folder."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer as _Tokenizer
from tokenizers.decoders import DecodeStream


class Tokenizer:
    def __init__(self, model_path: str | Path):
        self._tok = _Tokenizer.from_file(str(Path(model_path) / "tokenizer.json"))

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=True)

    def stream(self) -> "TextStream":
        return TextStream(self._tok)


class TextStream:
    """The text of one request's tokens, piece by piece. A character can span several tokens, so a
    token may add no text yet; finish() returns what is still held back."""

    def __init__(self, tokenizer: _Tokenizer):
        self._tok = tokenizer
        self._stream = DecodeStream(skip_special_tokens=True)
        self._ids: list[int] = []
        self._sent = 0  # characters returned so far

    def push(self, ids: Sequence[int]) -> str:
        self._ids.extend(ids)
        text = "".join(self._stream.step(self._tok, token) or "" for token in ids)
        self._sent += len(text)
        return text

    def finish(self) -> str:
        return self._tok.decode(self._ids, skip_special_tokens=True)[self._sent:]
