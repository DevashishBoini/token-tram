"""The model's own tokenizer, from the local weights folder (nothing is downloaded)."""

from pathlib import Path

import pytest

from impl.tokenizer import StreamDetokenizer, Tokenizer

MODEL_DIR = Path("weights/Qwen3-0.6B")

pytestmark = pytest.mark.skipif(not (MODEL_DIR / "tokenizer.json").exists(), reason="model not downloaded")


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer(MODEL_DIR)


def test_encode_decode_round_trip(tokenizer):
    text = "The capital of France is Paris."
    assert tokenizer.decode(tokenizer.encode(text)) == text


@pytest.mark.parametrize("text", ["Hello, world! It's 3.14.", "naïve café 東京 🚋 done", "a\n\n  b\tc"])
def test_streamed_text_equals_the_full_decode(tokenizer, text):
    ids = tokenizer.encode(text)
    detok = StreamDetokenizer(tokenizer)
    assert "".join(detok.push(t) for t in ids) + detok.finish() == tokenizer.decode(ids)
