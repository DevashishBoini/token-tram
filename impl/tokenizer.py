"""Text <-> token ids, using the model's own tokenizer files from the local model folder.

Two pieces:
  Tokenizer           encode (text -> ids), encode_chat (messages -> ids), decode (ids -> text)
  StreamDetokenizer   turns ids into text deltas one token at a time, for streaming
"""

from __future__ import annotations

from collections.abc import Sequence

REPLACEMENT = "�"  # what the decoder prints for an incomplete UTF-8 byte sequence


class Tokenizer:
    # Thinking mode is not supported, on purpose: encode_chat turns it off, so the model answers directly.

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

    One token is not always one character: a multi-byte character can be split across tokens. So a
    step decodes a window of recent ids twice, without and with the unsent ones, and returns the
    difference. The earlier ids give the decoder the context it needs to join them correctly. If the
    text ends in a replacement character, the bytes are incomplete, so nothing is returned until a
    later token completes them. The window moves forward each time text is sent, so a request costs
    O(n) in output length, not O(n^2).
    """

    def __init__(self, tokenizer: Tokenizer):
        self._tokenizer = tokenizer
        self._ids: list[int] = []
        self._context = 0  # the window starts here
        self._sent = 0  # ids up to here have had their text returned

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        before, after = self._window()
        if len(after) <= len(before) or after.endswith(REPLACEMENT):
            return ""  # nothing new yet, or an incomplete character: wait for the next token
        self._context, self._sent = self._sent, len(self._ids)
        return after[len(before):]

    def finish(self) -> str:
        """Call once generation is over. Returns whatever is still unsent."""
        if self._sent == len(self._ids):
            return ""
        before, after = self._window()
        self._context = self._sent = len(self._ids)
        return after[len(before):]

    def _window(self) -> tuple[str, str]:
        return (self._tokenizer.decode(self._ids[self._context:self._sent]),
                self._tokenizer.decode(self._ids[self._context:]))
