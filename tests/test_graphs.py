"""Steps padded to the sizes of the CUDA graphs give the same tokens. Without a GPU the padded step runs
as it is, so this covers the padding and the buffers; test_server and test_golden cover the replay."""

import pytest
import torch

from impl.engine import Engine, Request
from impl.graphs import batch_sizes
from impl.models.qwen3 import Qwen3ForCausalLM
from tests.test_engine import CFG, model, prompts, reference, run, tokens  # noqa: F401  (model is a fixture)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_batch_sizes():
    assert batch_sizes(1) == [1]
    assert batch_sizes(6) == [1, 2, 4, 6]
    assert batch_sizes(256) == [1, 2, 4, 8, 16, 32, 64, 128, 256]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("schedule", ["prefill-first", "mixed"])
@pytest.mark.parametrize("budget", [4, 1000])
def test_padded_steps_give_the_right_tokens(model, device, schedule, budget):  # noqa: F811
    # a copy for the device: the fused weights of a model that has run do not move with it
    copy = Qwen3ForCausalLM(CFG).eval()
    copy.load_state_dict(model.state_dict())
    requests = [Request(f"r{i}", p, 7, ignore_eos=True) for i, p in enumerate(prompts())]
    engine = Engine(copy.to(device), device, max_batch=6, max_seq_len=64, schedule=schedule, prefill_budget=budget,
                    page_size=4, graphs=True)
    events = run(engine, requests, every=2)
    for r in requests:
        assert tokens(events, r.uid) == reference(model, r)
