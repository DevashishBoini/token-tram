"""Stage 08, fused kernels: each of the model's small operations is one GPU kernel (impl/kernels.py), the
pieces of a step lie one after another with no padding, and the default schedule puts decode tokens and
prompt pieces in the same step. The kernels are compiled when the engine starts, not on the first request.

Overlap (stage 07): a step is launched before the tokens of the step before it have been read. The tokens
stay on the GPU, so the next step takes them as input there, and the CPU reads them, reports them and
prepares what follows while the GPU is already working. A token therefore reaches the caller one step later
than without overlap, and the steps follow each other faster. A request that ends on its length is known
to end when its last token is launched; one that ends on end-of-sequence is only found out when the token
is read, by which time one more may be running, which is dropped. Preempting a request needs its tokens, so
the engine reads them first. `overlap=False` reads every step at once.

The prefix cache (stage 06): full pages of the KV cache are kept in a radix tree over their tokens
(impl/radix_cache.py), after their request ends, until the room is needed. A request whose prompt starts with
tokens that are already cached uses those pages and prefills only the rest. A page goes into the tree as soon
as it is full, after a prefill piece or a decode step, so a request can share the pages of one that is still
running. When a request is preempted its pages usually stay cached, so it comes back cheaply.

The cache is a pool of fixed-size pages (stage 05), and a request holds only the pages
its tokens fill. There are no rows to reserve, so a request needs memory for the tokens it has, not for
the longest it might reach, and a request that ends hands its pages back with no data to move. If the
pool runs dry, the newest running request is preempted: its pages are freed, and it goes back to the front
of the queue to be prefilled again, its generated tokens included, when memory allows.

A request is admitted only if, after taking the pages its first piece needs, the pool still has a free
page for each running request: they grow by a page every `page_size` tokens, and a pool with none left
would send the newest of them back to be prefilled again.

The first two schedules make each step either a prefill step or a decode step, never both (stage 04):
  prefill step  takes up to `prefill_budget` prompt tokens: first the unfinished prompts, in the order
                they were admitted, then waiting requests while there is room. A prompt longer than
                what is left of the budget gets a piece now and the rest in later steps.
  decode step   one token for each request whose prompt is complete.
Which comes next is the schedule: `prefill-first` (a prefill step whenever there is prefill work),
`alternate` (after a prefill step, a decode step if any request can decode). The third, `mixed`, has no
separate steps: every request that can decode does, and prompt pieces fill what is left of the budget.

A caller adds requests, calls step() until nothing is left, and handles the events each step
returns. This interface stays the same at every later stage.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import nn

from impl.graphs import DecodeGraphs
from impl.kv_cache import Paged, to_device
from impl.radix_cache import Node, RadixCache
from impl.sampling import GREEDY_BELOW, sample_on_device


@dataclass(frozen=True)
class Request:
    uid: str
    input_ids: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 0
    ignore_eos: bool = False


@dataclass(frozen=True)
class Event:
    kind: str  # "token" or "finish"
    uid: str
    token: int = -1
    reason: str = ""  # of a finish: stop | length | cancelled | error
    error: str = ""
    cached: int = 0  # of a finish on stop or length: prompt tokens found in the prefix cache


SCHEDULES = ("prefill-first", "alternate", "mixed")


@dataclass
class _Running:
    request: Request
    generator: torch.Generator
    tokens: list[int]  # the prompt, then every token generated; the newest is a 0 until it is read
    generated: list[int] = field(default_factory=list)  # those that have been read
    slot: int = 0  # where its unread token is, in the step that produced it
    closed: bool = False  # its finish has been reported: a token still on the way is dropped
    pages: list[int] = field(default_factory=list)  # the pages that hold its cached tokens
    shared: int = 0  # the first `shared` of those pages belong to the prefix tree, not to this request
    node: Node | None = None  # where they end in the tree: locked while the request runs
    counted: bool = False  # its prompt is in the prefix hit statistics
    hit: int = 0  # how much of its prompt was cached when it was first admitted
    cached: int = 0  # tokens whose keys and values are in the cache
    preempted: bool = False  # sent back to the queue during this step
    done: bool = False  # finished: its pages are freed before the step returns

    @property
    def pending(self) -> int:
        """Tokens not yet fed to the model: the rest of the prompt, or the last token generated."""
        return len(self.tokens) - self.cached

    @property
    def known(self) -> int:
        """Tokens whose value the CPU has: all of them, or all but the one still on the GPU."""
        return len(self.request.input_ids) + len(self.generated)

    @property
    def decoding(self) -> bool:
        return len(self.tokens) > len(self.request.input_ids) and self.pending == 1


@dataclass
class _Flight:
    """The tokens of one step, on their way from the GPU."""

    jobs: list[_Running]  # one per token
    on_device: torch.Tensor  # (jobs,), the input of the next step
    on_host: torch.Tensor  # the same, once `ready` has happened
    ready: torch.cuda.Event | None


class Engine:
    def __init__(self, model: nn.Module, device: str, eos_token_ids: Sequence[int] = (),
                 max_batch: int = 8, max_seq_len: int = 1024, prefill_budget: int = 512,
                 schedule: str = "prefill-first", num_pages: int | None = None, page_size: int = 16,
                 prefix_cache: bool = True, overlap: bool = True, graphs: bool = False):
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
        if prefill_budget < 1:
            raise ValueError("prefill_budget must be at least 1")
        self.prefill_budget = prefill_budget
        self.schedule = schedule
        self.overlap = overlap
        self._flight: _Flight | None = None  # launched and not yet read
        self._prefilled_last = False  # the last step was a prefill step
        self.model = model
        self.device = device
        self.eos = tuple(eos_token_ids)
        self.max_batch = max_batch
        self.max_seq_len = min(max_seq_len, model.config.max_position_embeddings)
        if num_pages is None:  # as much as max_batch rows of max_seq_len tokens would take
            num_pages = max_batch * -(-self.max_seq_len // page_size) + 1
        if (num_pages - 1) * page_size < self.max_seq_len:
            raise ValueError("the pool cannot hold even one request of max_seq_len tokens")
        self.page_size = page_size
        with torch.inference_mode():  # the steps write it in inference mode
            self.cache = model.new_cache(num_pages, page_size)
        self.prefix_cache = prefix_cache
        self.tree = RadixCache(page_size)  # stays empty if the prefix cache is off
        self.preemptions = 0
        self._hit_tokens = self._prompt_tokens = 0  # prompt tokens found cached, and prompt tokens admitted
        self._waiting: deque[_Running] = deque()
        self._running: list[_Running] = []  # in the order they were admitted
        self._outbox: list[Event] = []
        if torch.device(device).type == "cuda":
            self._warm_up()
        with torch.inference_mode():
            self.graphs = DecodeGraphs(model, self.cache, max_batch, -(-self.max_seq_len // page_size),
                                       device) if graphs else None

    @torch.inference_mode()
    def _warm_up(self) -> None:
        """Run a prompt piece and a decode token once, so the kernels are compiled before the first request."""
        pages = self.cache.take(2)
        for cached, count in [(0, 2), (2, 1)]:
            view = Paged(self.cache, [pages], [cached], [count], self.device)
            self.model(to_device([0] * count, self.device), cache=view, last=to_device([count - 1], self.device))
        self.cache.give(pages)

    def add_request(self, request: Request) -> None:
        """Queue a request. One that cannot be taken is reported by the next step()."""
        try:
            generator = self._check(request)
        except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
            self._outbox.append(Event("finish", request.uid, reason="error", error=str(exc)))
            return
        self._waiting.append(_Running(request, generator, list(request.input_ids)))

    @torch.inference_mode()
    def abort(self, uid: str) -> None:
        job = next((j for j in self._running if j.request.uid == uid), None)
        if job is not None:
            job.closed = True
            self._running.remove(job)
            self._release(job)
        else:
            job = next((j for j in self._waiting if j.request.uid == uid), None)
            if job is None:
                return
            self._waiting.remove(job)
        self._outbox.append(Event("finish", uid, reason="cancelled"))

    @torch.inference_mode()
    def step(self) -> list[Event]:
        """Launch one prefill step or one decode step, as the schedule says, and report the tokens of
        the step before (without overlap: of this one)."""
        decoding = [job for job in self._running if job.decoding]
        plan = []
        if self.schedule == "mixed":
            plan = [(job, 1) for job in decoding]
            plan += self._plan_prefill(self.prefill_budget - len(plan))
        elif not (self.schedule == "alternate" and self._prefilled_last and decoding):
            plan = self._plan_prefill(self.prefill_budget)
        prefill = bool(plan) and self.schedule != "mixed"
        if not plan:
            plan = [(job, 1) for job in decoding]
        plan = self._reserve(plan)
        launched = None
        if plan:
            launched = self._forward(plan)
            self._prefilled_last = prefill
        self._collect()  # the step before, while the GPU runs the one just launched
        self._flight = launched
        if not self.overlap:
            self._collect()
        self._free_done()
        events, self._outbox = self._outbox, []
        return events

    def has_unfinished(self) -> bool:
        return bool(self._waiting or self._running or self._outbox or self._flight)

    def stats(self) -> dict:
        return {"preemptions": self.preemptions, "leaked_pages": self._leaked_pages(),
                "prefix_hit_rate": self._hit_tokens / self._prompt_tokens if self._prompt_tokens else 0.0}

    def reset_stats(self) -> None:
        self.preemptions = self._hit_tokens = self._prompt_tokens = 0

    def flush_prefix_cache(self) -> None:
        """Forget every cached prefix that no running request is using."""
        self.cache.give(self.tree.evict(self.tree.evictable_pages()))

    def _leaked_pages(self) -> int:
        """Pages out of the pool that neither the tree nor a running request holds: nonzero only after a bug."""
        held = sum(len(job.pages) - job.shared for job in self._running) + self.tree.cached_pages()
        return self.cache.num_pages - 1 - self.cache.free_count() - held

    def _available(self) -> int:
        """Pages that can be handed out: the free ones, and cached ones nobody is using."""
        return self.cache.free_count() + self.tree.evictable_pages()

    def _take(self, n: int) -> list[int]:
        """n pages, evicting cached prefixes only if the free list is short."""
        if n > self.cache.free_count():
            self.cache.give(self.tree.evict(n - self.cache.free_count()))
        return self.cache.take(n)

    def _release(self, job: _Running) -> None:
        """The job lets go of its pages: its own go back to the pool, the tree's stay cached."""
        self.cache.give(job.pages[job.shared:])
        self.tree.unlock(job.node)
        job.pages, job.shared, job.node, job.cached = [], 0, None, 0

    def _free_done(self) -> None:
        for job in [job for job in self._running if job.done]:
            self._running.remove(job)
            self._release(job)

    def _pages_for(self, job: _Running, count: int) -> int:
        """Pages job still needs to hold `count` more tokens."""
        return -(-(job.cached + count) // self.page_size) - len(job.pages)

    def _check(self, request: Request) -> torch.Generator:
        """Raises ValueError for a request the engine cannot serve."""
        vocab = self.model.config.vocab_size
        if not request.input_ids or not all(0 <= t < vocab for t in request.input_ids):
            raise ValueError(f"the prompt needs token ids within the vocabulary of {vocab}")
        if request.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if len(request.input_ids) + request.max_new_tokens > self.max_seq_len:
            raise ValueError(f"prompt plus output exceed the {self.max_seq_len} positions of a request")
        if request.temperature < 0 or request.top_k < 0 or not 0.0 < request.top_p <= 1.0:
            raise ValueError("temperature and top_k must be >= 0, and top_p in (0, 1]")
        return torch.Generator(device=self.device).manual_seed(request.seed)

    def _plan_prefill(self, left: int) -> list[tuple[_Running, int]]:
        """Spend the token budget: on unfinished prompts first, then on waiting requests that fit.
        A piece is cut to the pages that are free, and never takes pages from a running request:
        a prompt that does not fit waits for requests to finish."""
        promised, plan = 0, []  # promised: pages this plan will take
        size = self.page_size
        for job in self._running:
            if job.decoding or left <= 0:
                continue
            take = min(job.pending, left, len(job.pages) * size - job.cached
                       + (self._available() - promised) * size)
            if take > 0:
                plan.append((job, take))
                left -= take
                promised += max(self._pages_for(job, take), 0)
        while left > 0 and self._waiting and len(self._running) < self.max_batch:
            job = self._waiting[0]
            self._match(job)  # takes hold of the cached pages, which no longer count as spare
            # keep a page free for each running request
            take = min(job.pending, left, (self._available() - promised - len(self._running)) * size)
            if take <= 0:
                self._release(job)
                break
            self._waiting.popleft()
            job.preempted = False
            self._running.append(job)
            if not job.counted:
                job.counted = True
                job.hit = job.cached
                self._hit_tokens += job.cached
                self._prompt_tokens += len(job.request.input_ids)
            plan.append((job, take))
            left -= take
            promised += self._pages_for(job, take)
        return plan

    def _match(self, job: _Running) -> None:
        """Start the job from the longest cached prefix of its tokens, always leaving at least one
        token to compute: the last position's logits are what the step is for."""
        if not self.prefix_cache:
            return
        job.node, pages = self.tree.match(job.tokens[:-1])
        self.tree.lock(job.node)
        job.pages, job.shared = list(pages), len(pages)
        job.cached = len(pages) * self.page_size

    def _publish(self, job: _Running) -> None:
        """Put the job's pages that have become full into the tree."""
        full = min(job.cached, job.known) // self.page_size  # a token not yet read cannot be a key
        if full <= job.shared:
            return
        final, unused, node = self.tree.insert(job.tokens[:full * self.page_size], job.pages[:full])
        self.tree.lock(node)  # before unlocking the old node, which lies on the same path
        self.tree.unlock(job.node)
        self.cache.give(unused)  # another request cached the same tokens first: use its pages
        job.pages[:full] = final
        job.node, job.shared = node, full

    def _reserve(self, plan: list[tuple[_Running, int]]) -> list[tuple[_Running, int]]:
        """Give each request in the plan the pages its new tokens need. Only a decode step can find the
        pool short: the newest running request is then preempted, which may be one in this plan, and
        it is dropped from it. Tokens still on the GPU are read first, which may end requests and so
        free enough pages."""
        for job, count in plan:
            if job.preempted:
                continue
            need = self._pages_for(job, count)
            while need > self._available() and not job.closed:
                if self._flight is not None:
                    self._collect()
                    self._free_done()
                    continue
                self._preempt(self._running[-1])
                if job.preempted:
                    break
            if not job.preempted and not job.closed:
                job.pages += self._take(max(need, 0))
        return [(job, count) for job, count in plan if not job.preempted and not job.closed]

    def _preempt(self, job: _Running) -> None:
        self._collect()  # it will be prefilled again from its tokens, so they must all be known
        self._running.remove(job)
        self._release(job)
        job.preempted = True
        self._waiting.appendleft(job)
        self.preemptions += 1

    def _forward(self, plan: list[tuple[_Running, int]]) -> _Flight | None:
        """Launch one forward pass over the planned pieces. With graphs, a step in which every row takes one
        token is replayed from a graph; a step with a longer prompt piece runs as it is, all in one pass. A
        request that is now fed everything it has gets its next token."""
        graphed = self.graphs is not None and all(count == 1 for _, count in plan)
        logits = self._pass(plan, graphed)
        ready = [row for row, (job, _) in enumerate(plan) if job.pending == 0]
        if not ready:
            return None
        # indexing copies, which matters for a graph: its output is overwritten by the next replay
        return self._choose([plan[row][0] for row in ready], logits[to_device(ready, self.device)])

    def _pass(self, plan: list[tuple[_Running, int]], graphed: bool) -> torch.Tensor:
        """One forward pass over these pieces, one after another: (rows, vocab) logits of each row's last
        token."""
        ids, waiting, ends = [], [], []  # ends: where each row's last token is
        for job, count in plan:
            ids.extend(job.tokens[job.cached:job.cached + count])
            ends.append(len(ids) - 1)
            if len(job.tokens) > job.known and job.cached + count == len(job.tokens):
                waiting.append((ends[-1], job.slot))  # an input the CPU has not seen yet
        ids = to_device(ids, self.device)
        if waiting:
            at, slots = (to_device(list(x), self.device) for x in zip(*waiting))
            ids[at] = self._flight.on_device[slots]  # copied on the GPU, from the step before
        if graphed:
            logits = self.graphs.run(ids, [job.pages for job, _ in plan], [job.cached for job, _ in plan])
        else:
            view = Paged(self.cache, [job.pages for job, _ in plan], [job.cached for job, _ in plan],
                         [count for _, count in plan], self.device)
            logits = self.model(ids, cache=view, last=to_device(ends, self.device))[:, 0]
        for job, count in plan:
            job.cached += count
            if self.prefix_cache:
                self._publish(job)
        return logits

    def _choose(self, jobs: list[_Running], logits: torch.Tensor) -> _Flight:
        """Pick one token per row on the GPU, (rows, vocab) in, and start copying them to the CPU."""
        tokens = logits.argmax(dim=-1)
        for row, job in enumerate(jobs):
            request = job.request
            if request.temperature >= GREEDY_BELOW:
                tokens[row] = sample_on_device(logits[row], temperature=request.temperature, top_k=request.top_k,
                                               top_p=request.top_p, generator=job.generator)
            job.slot = row
            job.tokens.append(0)  # its value arrives later
            if len(job.tokens) - len(request.input_ids) >= request.max_new_tokens:
                job.done = True  # that was its last: no need to run it again
        if not tokens.is_cuda:
            return _Flight(jobs, tokens, tokens, None)
        on_host = torch.empty(len(jobs), dtype=tokens.dtype, pin_memory=True)
        on_host.copy_(tokens, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        return _Flight(jobs, tokens, on_host, ready)

    def _collect(self) -> None:
        """Wait for the tokens of the step in flight, if there is one, and report them."""
        flight, self._flight = self._flight, None
        if flight is None:
            return
        if flight.ready is not None:
            flight.ready.synchronize()
        for job, token in zip(flight.jobs, flight.on_host.tolist()):
            if job.closed:
                continue
            request = job.request
            job.tokens[job.known] = token
            job.generated.append(token)
            self._outbox.append(Event("token", request.uid, token=token))
            reason = None
            if not request.ignore_eos and token in self.eos:
                reason = "stop"
            elif len(job.generated) >= request.max_new_tokens:
                reason = "length"
            if reason:
                job.done = job.closed = True
                self._outbox.append(Event("finish", request.uid, reason=reason, cached=job.hit))


def engine_for_memory(model: nn.Module, device: str, *, max_batch: int, kv_gib: float, page_size: int,
                      max_seq_len: int, prefill_budget: int, schedule: str, prefix_cache: bool,
                      overlap: bool, graphs: bool = True) -> Engine:
    """An engine whose KV cache takes `kv_gib` of GPU memory, cut into pages."""
    config = model.config
    # what one token costs: K and V, for every layer and KV head
    per_token = 2 * config.num_layers * config.num_kv_heads * config.head_dim * next(model.parameters()).element_size()
    num_pages = int(kv_gib * 2**30) // (per_token * page_size)
    return Engine(model, device, config.eos_token_ids, max_batch, min(max_seq_len, (num_pages - 1) * page_size),
                  prefill_budget, schedule, num_pages, page_size, prefix_cache=prefix_cache, overlap=overlap,
                  graphs=graphs)
