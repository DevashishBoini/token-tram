"""generate() stops when the cancel event is set. Stand-in model, no weights."""

import threading

import torch
import torch.nn.functional as F
from torch import nn

from impl.generate import generate

VOCAB = 16


class NextTokenModel(nn.Module):
    def forward(self, input_ids, logits_to_keep=0, cache=None):
        last = input_ids[:, -logits_to_keep:] if logits_to_keep else input_ids
        return F.one_hot((last + 1) % VOCAB, VOCAB).float()

    def new_cache(self, max_len):
        return None  # stand-in has no real cache: generate() runs the no-cache path


def test_cancel_stops_before_next_step():
    cancel = threading.Event()
    seen = []

    def on_token(token):
        seen.append(token)
        if len(seen) == 2:
            cancel.set()  # the client leaves after two tokens

    tokens = generate(NextTokenModel(), torch.tensor([[1]]), 10, eos_token_ids=(),
                      on_token=on_token, cancel=cancel)
    assert tokens == seen == [2, 3]


def test_cancel_set_before_start_generates_nothing():
    cancel = threading.Event()
    cancel.set()
    assert generate(NextTokenModel(), torch.tensor([[1]]), 5, cancel=cancel) == []
