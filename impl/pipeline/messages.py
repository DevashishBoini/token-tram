"""Messages between the processes. Sent as pickled Python objects over ZMQ (send_pyobj).

  frontend  --Tokenize-->  tokenizer  --Request-->  engine  --Event-->  detokenizer  --Event-->  frontend
  frontend  --Ack, Abort-->  engine

Every message names a request by uid. The uid is the request id the client sees.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Tokenize:
    """frontend -> tokenizer: one request as the client sent it."""

    uid: str
    prompt: str | list[int] | None  # text to encode, or ids passed through unchanged
    chat: list[dict] | None  # chat messages to encode with the chat template
    max_new_tokens: int
    sampling: dict  # temperature, top_k, top_p, seed
    ignore_eos: bool
    text_mode: bool  # True: the client wants text, so the detokenizer runs for this request


@dataclass
class Request:
    """tokenizer -> engine: token ids ready to generate."""

    uid: str
    input_ids: list[int]
    max_new_tokens: int
    sampling: dict
    ignore_eos: bool
    text_mode: bool


@dataclass
class Ack:
    """frontend -> engine: the client has read n more tokens. Returns credits to the engine."""

    uid: str
    n: int


@dataclass
class Abort:
    """frontend -> engine: the client went away. Stop this request if it is queued or running."""

    uid: str


@dataclass
class Event:
    """engine -> detokenizer -> frontend. kind is one of:
      started   the engine began this request (carries queue wait and text_mode)
      rejected  the engine queue was full (the frontend answers 503)
      token     one generated token (token id; text is the decoded delta in text mode). reason is set
                on the token that ends the request, and a finish event follows.
      finish    the request ended (reason: stop | length | cancelled | error | unavailable; text is the
                unsent tail)
    """

    kind: str
    uid: str
    token: int = -1
    text: str = ""
    reason: str = ""
    error: str = ""
    text_mode: bool = False
    queue_wait_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
