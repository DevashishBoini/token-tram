from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"


def test_encode_decode_round_trip():
    tok = AutoTokenizer.from_pretrained(MODEL)
    text = "The capital of France is Paris."
    assert tok.decode(tok.encode(text)) == text
