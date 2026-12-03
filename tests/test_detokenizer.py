"""StreamDetokenizer: text deltas must add up to the full decode, with no partial characters."""

from impl.tokenizer import REPLACEMENT, StreamDetokenizer


class SplitCharTokenizer:
    """Id 2 followed by id 3 is one character 'é' (two tokens, like a multi-byte UTF-8 char).
    Id 2 alone decodes to the replacement character. Other ids: 1 -> 'a', 3 -> 'b'."""

    def decode(self, ids):
        out, i = [], 0
        while i < len(ids):
            if ids[i] == 2 and i + 1 < len(ids) and ids[i + 1] == 3:
                out.append("é")
                i += 2
            elif ids[i] == 2:
                out.append(REPLACEMENT)
                i += 1
            else:
                out.append({1: "a", 3: "b"}[ids[i]])
                i += 1
        return "".join(out)


def test_partial_character_is_held_back_until_complete():
    detok = StreamDetokenizer(SplitCharTokenizer())
    assert detok.push(1) == "a"
    assert detok.push(2) == ""  # would be a replacement character; wait for the next token
    assert detok.push(3) == "é"  # completed: the held-back token now yields the whole character


def test_deltas_add_up_to_full_decode():
    tok = SplitCharTokenizer()
    ids = [1, 2, 3, 1]  # ends on a complete character, so no replacement character is expected
    detok = StreamDetokenizer(tok)
    deltas = [detok.push(t) for t in ids] + [detok.finish()]
    text = "".join(deltas)
    assert text == tok.decode(ids)
    assert REPLACEMENT not in text


def test_work_per_token_does_not_grow_with_the_output():
    class Counting:
        longest = 0

        def decode(self, ids):
            self.longest = max(self.longest, len(ids))
            return "a" * len(ids)

    tok = Counting()
    detok = StreamDetokenizer(tok)
    text = "".join(detok.push(1) for _ in range(200)) + detok.finish()
    assert text == "a" * 200 and tok.longest <= 2
