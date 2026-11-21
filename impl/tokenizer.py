"""Text <-> token ids, using the model's own tokenizer files from the local model folder.

Two pieces:
  Tokenizer           encode (text -> ids), encode_chat (messages -> ids), decode (ids -> text)
  StreamDetokenizer   turns ids into text deltas one token at a time, for streaming
"""

from __future__ import annotations

from collections.abc import Sequence

REPLACEMENT = "�"  # what the decoder prints for an incomplete UTF-8 byte sequence


class Tokenizer:
    # TODO: handle thinking mode. encode_chat currently turns thinking off (enable_thinking=False),
    # so the model answers directly. Support for the thinking block (requests, parsing, and output) is not done.

    def __init__(self, path: str):
        from transformers import AutoTokenizer  # imported here so the rest of impl stays light

        self._tok = AutoTokenizer.from_pretrained(path)

    def encode(self, text: str) -> list[int]:
        # The Qwen tokenizer adds no special tokens to plain text; be explicit anyway.
        return self._tok.encode(text, add_special_tokens=False)

    def encode_chat(self, messages: Sequence[dict]) -> list[int]:
        # enable_thinking=False: the template adds an empty think block, so the model answers directly.
        text = self._tok.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.encode(text)

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)


class StreamDetokenizer:
    """Turns a growing list of token ids into text deltas.

    One token is not always one character: a multi-byte character can be split across
    tokens. So each step decodes all ids so far and returns only the new suffix. If the
    text ends in a replacement character, the bytes are incomplete, so nothing is
    returned until a later token completes them.

    Cost: each push decodes the whole sequence, so a request costs O(n^2) in output
    length. The benchmark measures this (see tokenizer_overhead in the result file).
    """

    def __init__(self, tokenizer: Tokenizer):
        self._tokenizer = tokenizer
        self._ids: list[int] = []
        self._sent = ""  # all text decoded so far that has already been returned to the caller

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        text = self._tokenizer.decode(self._ids)
        if text.endswith(REPLACEMENT):
            return ""  # incomplete character; wait for the next token
        return self._advance(text)

    def finish(self) -> str:
        """Call once generation is over. Returns whatever is still unsent."""
        return self._advance(self._tokenizer.decode(self._ids))

    def _advance(self, text: str) -> str:
        if not text.startswith(self._sent):
            # The decoder rewrote text it had already produced. Nothing safe to send; keep the new text.
            self._sent = text
            return ""
        delta = text[len(self._sent):]  # the new text since the last return: what to send now
        self._sent = text
        return delta
