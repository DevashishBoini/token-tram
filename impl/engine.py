"""The engine core: continuous batching with exclusive steps and overlapped execution.

No sockets here. A caller adds requests, calls step() until nothing is left, and handles the events
each step returns. The serving process (impl/pipeline/engine.py) and the in-process benchmark
(bench/engine.py) are two such callers.

Each step() launches at most one model step, of one kind:
  prefill step  the planned prompt pieces (a whole prompt, or a chunk of one), packed into one
                forward pass under prefill_token_budget. Requests whose prompt completes in the
                step get their first token sampled here.
  decode step   one new token for every decoding request with a free credit.
A step is never both. Which goes next is the schedule:
  prefill-first  prefill whenever it has work. Running requests wait until every prompt is in, so
                 the token budget bounds a step's size but not how long decoding waits.
  alternate      after a prefill step, a decode step if any request can decode. Running requests
                 wait for at most one prefill step between their tokens.

Overlap: a step is launched on the GPU with its sampled tokens still on the device. The engine
then reads the previous step's tokens while the GPU runs the new one. The next launch takes a
carried request's input token straight from that output, so the CPU never waits for the GPU
just to feed the next step. The window has a cost: a request that ends on EOS in that window
may get one extra token computed, and its output is dropped on read. Length limits are known
before launch, so they cost nothing. overlap=False reads each step before the next launch.
So with overlap, the tokens a step() returns are usually those the previous step() launched.

Credits: with buffer_tokens set, a request gets that many credits. Each token read costs one, and
each ack() returns some. A token in flight holds one credit, so credits never go negative. A request
with no free credit is left out of decode steps; the others keep going. A request with no ack for
stall_timeout_s ends with an error. buffer_tokens=None turns credits off, for a caller that takes
every token as it comes.

Output limits: a request's output is capped at max_seq_len minus its prompt length. A prompt
that already fills the context is rejected.

Memory: by default the KV cache is paged (impl/paged_kv.py). One pool of pages is sized from the KV
budget at start-up. Admission is optimistic: a request is admitted when its prompt's pages are free,
and it takes pages as it grows. When the pool runs out, the most recently admitted request that
holds pages is preempted: its pages are freed, and it is requeued to recompute its sequence. Its
output so far is kept, so the tokens it produces afterwards are the same. optimistic_admission=False
reserves each request's worst case at admission instead, and paged_kv=False keeps one contiguous
buffer per request, reserved the same way.

Prefix cache (prefix_cache=True, needs the paged layout and optimistic admission): full pages of
every prompt, added after each prefill piece, and of every finished request, are kept in a radix
tree (impl/radix_cache.py) keyed by their tokens. A new request whose sequence starts with cached
tokens takes those pages and prefills only the rest. Cached pages no running request holds are evicted, least recently used first, when the
pool needs room, before any request is preempted.

Tracing: every launched step is recorded (impl/stats.py), and preemptions are counted.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from impl.generate import generate
from impl.paged_kv import PagePool
from impl.pipeline.messages import Event, Request
from impl.radix_cache import RadixCache
from impl.sampling import GREEDY_BELOW, sample_token_tensor
from impl.scheduler import Job, Scheduler
from impl.stats import EngineStats, StepKind

logger = logging.getLogger("token_tram.engine")

UNLIMITED_CREDITS = 2**62
MAX_EARLY_ABORTS = 10_000  # aborts remembered for requests that have not arrived
SCHEDULES = ("prefill-first", "alternate")


def kv_bytes_per_token(model: nn.Module) -> int:
    """What one token costs in the cache: K and V, for every layer and every stored KV head."""
    cfg = model.config
    element = next(model.parameters()).element_size()
    return 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * element


@dataclass
class _Launched:
    """One step on the GPU whose tokens have not been read yet."""

    kind: StepKind
    jobs: list[Job]  # one row per request whose token this step produces, in row order
    tokens: torch.Tensor  # (len(jobs),) sampled token ids, still on the device


class Engine:
    def __init__(
        self,
        model: nn.Module,
        device: str,
        eos_token_ids: Sequence[int],
        *,
        max_batch: int,
        kv_budget_bytes: int,
        kv_bytes_per_token: int,
        max_queue: int = 256,
        buffer_tokens: int | None = None,
        stall_timeout_s: float = 30.0,
        prefill_token_budget: int = 1024,
        overlap: bool = True,
        max_seq_len: int | None = None,
        paged_kv: bool = True,
        page_size: int = 16,
        optimistic_admission: bool = True,
        prefix_cache: bool = False,
        schedule: str = "prefill-first",
    ):
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
        if prefix_cache and not (paged_kv and optimistic_admission):
            raise ValueError("the prefix cache needs the paged layout with optimistic admission")
        self.model = model
        self.device = device
        self.eos = tuple(eos_token_ids)
        self.max_queue = max_queue
        self.buffer_tokens = buffer_tokens
        self.stall_timeout_s = stall_timeout_s
        self.prefill_token_budget = prefill_token_budget
        self.overlap = overlap
        self.schedule = schedule
        self._prefilled_last = False  # the last step that ran the model was a prefill step
        self.max_seq_len = max_seq_len
        self.page_size = page_size
        self.pool: PagePool | None = None
        self.prefix: RadixCache | None = RadixCache(page_size) if prefix_cache else None
        if paged_kv:  # one pool of pages sized by the budget; requests take pages as they grow
            cfg = model.config
            num_pages = kv_budget_bytes // (page_size * kv_bytes_per_token)
            with torch.inference_mode():  # the steps write it in inference mode
                self.pool = PagePool(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, num_pages, page_size,
                                     device=device, dtype=next(model.parameters()).dtype)
            self.kv_budget_tokens = num_pages * page_size
            self.sched = Scheduler(max_batch, self.kv_budget_tokens, max_queue, page_size=page_size,
                                   optimistic=optimistic_admission, prefix=self.prefix,
                                   free_pages=self._free_pages)
        else:  # contiguous: a request reserves its whole sequence as one buffer
            self.kv_budget_tokens = kv_budget_bytes // kv_bytes_per_token  # counted in token positions
            self.sched = Scheduler(max_batch, self.kv_budget_tokens, max_queue)
        self.stats = EngineStats()
        self.progressed = False  # the last step() launched model work
        self._jobs: dict[str, Job] = {}  # live requests (waiting or running) by uid
        self._aborted: dict[str, None] = {}  # aborts that arrived before their request did, oldest first
        self._ran = False  # the current step() ran the model
        self._in_flight: _Launched | None = None  # the last launched step, not yet read
        self._outbox: list[Event] = []

    # ----- the caller's interface -----

    def add_request(self, request: Request) -> None:
        """Queue a request. A request that cannot be taken is reported by the next step()."""
        if request.uid in self._aborted:
            del self._aborted[request.uid]
            return
        # checked here, because inside a step a bad value would fail the whole batch (and on a GPU an
        # out-of-range id can leave the device unusable)
        vocab = getattr(getattr(self.model, "config", None), "vocab_size", None)
        if vocab is not None and not all(0 <= t < vocab for t in request.input_ids):
            self._refuse(request, f"prompt has token ids outside the vocabulary of {vocab}")
            return
        try:
            generator = torch.Generator(device=self.device).manual_seed(request.sampling["seed"])
        except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
            self._refuse(request, f"invalid seed: {exc}")
            return
        if self.max_seq_len is not None:
            room = self.max_seq_len - len(request.input_ids)
            if room <= 0:
                self._refuse(request, f"prompt of {len(request.input_ids)} tokens fills the model's "
                                      f"{self.max_seq_len}-token context")
                return
            if request.max_new_tokens > room:  # clamp the output to the room left
                request = dataclasses.replace(request, max_new_tokens=room)
        job = Job(
            request=request,
            enqueued_at=time.perf_counter(),
            credits=self.buffer_tokens if self.buffer_tokens is not None else UNLIMITED_CREDITS,
            cancel_event=threading.Event(),
            generator=generator,
        )
        status = self.sched.submit(job)
        if status == "queued":
            self._jobs[request.uid] = job
        elif status == "full":
            logger.warning("request %s rejected: queue is full (max_queue=%d)", request.uid, self.max_queue)
            self._outbox.append(Event("rejected", request.uid))
        else:  # too_large: even an empty batch could not hold it
            self._refuse(request, f"request needs {self.sched.tokens_needed(job)} KV token positions; "
                                  f"budget is {self.kv_budget_tokens}")

    def ack(self, uid: str, n: int) -> None:
        job = self._jobs.get(uid)
        if job is not None:
            job.credits += n

    def abort(self, uid: str) -> None:
        job = self._jobs.get(uid)
        if job is None:  # not here yet, or already finished
            self._aborted[uid] = None
            if len(self._aborted) > MAX_EARLY_ABORTS:
                del self._aborted[next(iter(self._aborted))]
            return
        job.cancel_event.set()  # a running job stops at the next step
        if job in self.sched.waiting:
            self.sched.remove_waiting(job)
            self._finish(job, "cancelled")  # the processes downstream drop their state on this

    @torch.inference_mode()  # no autograd graph: it would keep every step's activations alive
    def step(self) -> list[Event]:
        """Advance by one step. Returns the events produced, in order."""
        self._ran = False
        self._reap()
        if self.schedule == "alternate" and self._prefilled_last and self._decode_ready():
            plan = []  # decoding's turn: nothing is admitted either
        else:
            plan = self.sched.next_prefill(self.prefill_token_budget)  # also admits waiting requests
        if self.pool is not None:
            plan = self._make_pages_for(plan)
        launched = self._launch_prefill(plan) if plan else self._launch_decode(self._in_flight)
        if self._in_flight is not None:
            self._read(self._in_flight)  # the GPU is busy with `launched`: this read overlaps with it
        self._in_flight = launched
        if not self.overlap and self._in_flight is not None:
            self._read(self._in_flight)  # overlap off: read at once (the baseline)
            self._in_flight = None
        self.progressed = self._ran  # true for a step that only prefilled a chunk, too
        events, self._outbox = self._outbox, []
        return events

    def has_unfinished(self) -> bool:
        return bool(self.sched.waiting or self.sched.running or self._in_flight or self._outbox)

    @property
    def idle(self) -> bool:
        """Nothing running and nothing on the GPU: safe for control commands."""
        return self._in_flight is None and not self.sched.running

    def direct(self, input_ids: list[int], max_new_tokens: int) -> list[int]:
        """Greedy generation that bypasses the scheduler, for correctness checks."""
        ids = torch.tensor([input_ids], device=self.device)
        return generate(self.model, ids, max_new_tokens, eos_token_ids=())

    def clear_prefix(self) -> None:
        """Drop every cached page no running request holds."""
        if self.prefix is not None:
            self.pool.free(self.prefix.evict(self.prefix.cached_pages()))

    # ----- ending requests -----

    def _refuse(self, request: Request, why: str) -> None:
        logger.warning("request %s rejected: %s", request.uid, why)
        self._outbox.append(Event("finish", request.uid, reason="error",
                                  prompt_tokens=len(request.input_ids), error=why))

    def _finish(self, job: Job, reason: str) -> None:
        req = job.request
        if reason == "error":
            logger.error("request %s ended with an error after %d tokens: %s",
                         req.uid, job.count, job.error or "no message")
        elif reason == "cancelled":
            logger.info("request %s cancelled after %d tokens", req.uid, job.count)
        self._outbox.append(Event("finish", req.uid, reason=reason, error=job.error,
                                  prompt_tokens=job.prompt_len, completion_tokens=job.count))
        self._jobs.pop(req.uid, None)

    def _end(self, job: Job, reason: str) -> None:
        if reason != "error":  # a failed step leaves the cache unreliable; the others stored valid pages
            self.sched.publish(job)
        self.sched.release(job)
        self._finish(job, reason)

    def _reap(self) -> None:
        """Cancelled requests leave; decoding requests with no credits for too long are stalled out."""
        now = time.monotonic()
        for job in list(self.sched.running):
            if job.cancelled:
                self._end(job, "cancelled")
            elif job.decoding and job.credits <= 0:
                if job.blocked_since is None:
                    job.blocked_since = now
                elif now - job.blocked_since >= self.stall_timeout_s:
                    job.error = f"client read nothing for {self.stall_timeout_s:g} s"
                    self._end(job, "error")
            else:
                job.blocked_since = None

    # ----- pages: planning, trimming and preemption (paged layout only) -----

    def _free_pages(self) -> int:
        """Pages the pool can give: free ones, plus cached ones no running request holds."""
        return self.pool.free_pages + (self.prefix.evictable_pages() if self.prefix else 0)

    def _prefill_need(self, plan: list[tuple[Job, int]]) -> int:
        return sum(self.sched.plan_pages(job, n) for job, n in plan)

    def _decode_ready(self) -> list[Job]:
        """The requests the next decode step would include, in admission order."""
        ready: list[Job] = []
        for job in self.sched.running:
            if not job.decoding or job.cancelled:
                continue
            if job.credits - job.inflight <= 0:  # every credit is already spent or in flight
                continue
            if job.count + job.inflight >= job.request.max_new_tokens:  # the length limit is known now
                continue
            ready.append(job)
        return ready

    def _decode_need(self) -> int:
        return sum(j.cache.pages_needed(j.cache.length + 1) for j in self._decode_ready())

    def _settle(self) -> None:
        """Read the step in flight, so every cache is settled."""
        if self._in_flight is not None:
            self._read(self._in_flight)
            self._in_flight = None

    def _make_pages_for(self, plan: list[tuple[Job, int]]) -> list[tuple[Job, int]]:
        """Free enough pages for the planned prefill, or for the next decode step when there is none.
        Returns the plan, possibly cut to what fits."""
        if plan:
            self._reclaim(self._prefill_need(plan))  # cached pages nobody holds make room first
        if plan and self._prefill_need(plan) > self.pool.free_pages:
            self._settle()  # victims must have no step in flight
            first_need = self.sched.plan_pages(*plan[0])
            keep = {id(j) for j, _ in plan}
            self._make_room(lambda: self._prefill_need(plan), exclude=keep)
            plan = self._fit_plan(plan)
            if not plan and not any(j.decoding for j in self.sched.running):
                # nothing can decode and the first piece does not fit: free the newest holder
                # so the next plan can run (the requests here are all still prefilling)
                self._make_room(lambda: first_need, exclude=set())
                plan = []
        if not plan:
            self._reclaim(self._decode_need())
        if not plan and self._decode_need() > self.pool.free_pages:
            self._settle()
            self._make_room(self._decode_need, exclude=set())
        return plan

    def _fit_plan(self, plan: list[tuple[Job, int]]) -> list[tuple[Job, int]]:
        """Keep the longest prefix of the plan that fits the free pages, in plan order. The admissions
        that do not fit go back to the front of the queue, in their original order (FIFO holds)."""
        kept: list[tuple[Job, int]] = []
        budget = self.pool.free_pages
        for i, (job, n) in enumerate(plan):
            need = self.sched.plan_pages(job, n)
            if need <= budget:
                kept.append((job, n))
                budget -= need
                continue
            for later, _ in reversed(plan[i:]):  # give back the new admissions, last one first
                if later.cache is None:  # admitted this round, nothing launched for it yet
                    self.sched.unadmit(later)
            break
        return kept

    def _reclaim(self, need: int) -> None:
        """Evict cached pages no running request holds until `need` pages are free, or none are left."""
        if self.prefix is not None and self.pool.free_pages < need:
            self.pool.free(self.prefix.evict(need - self.pool.free_pages))

    def _make_room(self, need_now: Callable[[], int], exclude: set[int]) -> None:
        """Free pages until need_now() are free: first evict cached pages, then preempt the most
        recently admitted requests that hold pages. The need is asked again after each preemption,
        because a victim no longer needs pages of its own. Only called with no step in flight, so the
        victims' caches are settled."""
        self._reclaim(need_now())
        while self.pool.free_pages < (need := need_now()):
            victim = self.sched.victim(exclude)
            if victim is None:
                logger.warning("pool short by %d page(s) with nothing left to preempt",
                               need - self.pool.free_pages)
                return
            logger.info("preempting request %s after %d tokens: pool has %d of %d pages free",
                        victim.request.uid, victim.count, self.pool.free_pages, self.pool.num_pages)
            self.sched.preempt(victim)
            self.stats.note_preemption()
            self._reclaim(need_now())  # the victim's cached prefix can be evicted now

    # ----- steps -----

    def _sample(self, logits: torch.Tensor, jobs: list[Job]) -> torch.Tensor:
        """One token per row of logits, (len(jobs),), left on the device. Greedy rows share one
        argmax; each sampled row draws with its request's own parameters and generator."""
        tokens = logits[:len(jobs)].argmax(dim=-1)
        for row, job in enumerate(jobs):
            s = job.request.sampling
            if s["temperature"] >= GREEDY_BELOW:
                tokens[row] = sample_token_tensor(logits[row], temperature=s["temperature"], top_k=s["top_k"],
                                                  top_p=s["top_p"], generator=job.generator)
        return tokens

    def _usage(self) -> dict:
        """Memory figures for the step records: reserved and stored positions, and what is allocated."""
        # a shared page is stored once, in the tree, however many requests read it
        used = sum(j.cache.length - getattr(j.cache, "shared", 0) * self.page_size
                   for j in self.sched.running if j.cache is not None)
        if self.prefix is not None:
            used += self.prefix.cached_pages() * self.page_size
        if self.pool is not None:
            pages = self.pool.used_pages
            return {"reserved": self.sched.reserved_tokens, "used": used, "pages_used": pages,
                    "allocated": pages * self.pool.page_size}
        return {"reserved": self.sched.reserved_tokens, "used": used, "pages_used": 0,
                "allocated": self.sched.reserved_tokens}  # contiguous: each request holds its reservation

    def _launch_prefill(self, plan: list[tuple[Job, int]]) -> _Launched | None:
        """Launch the planned pieces in one packed pass. Returns the step if any request produces a
        token in it (its sequence completes and it is not recomputing after a preemption)."""
        prepared: list[tuple[Job, int]] = []
        for job, n in plan:
            req = job.request
            if not job.started:
                job.started = True
                self._outbox.append(Event("started", req.uid, text_mode=req.text_mode,
                                          queue_wait_ms=(time.perf_counter() - job.enqueued_at) * 1000))
            try:
                if job.cache is None:  # the first piece of this sequence
                    # paged: pages come as the sequence grows; contiguous: one buffer
                    job.cache = (self.pool.new_cache() if self.pool is not None
                                 else self.model.new_cache(job.prompt_len + req.max_new_tokens))
                    if job.shared:  # start after the pages taken from the prefix cache
                        job.cache.adopt(job.shared)
                    if self.prefix is not None:
                        self.stats.note_prefix(len(job.shared) * self.page_size, job.target_len)
            except Exception as exc:
                logger.exception("could not allocate the cache for request %s", req.uid)
                job.error = str(exc)
                self._end(job, "error")
                continue
            prepared.append((job, n))
        if not prepared:
            return None

        pieces = [torch.tensor(job.sequence[job.prefilled:job.prefilled + n], device=self.device)
                  for job, n in prepared]
        completing = [job.prefilled + n == job.target_len for job, n in prepared]
        samples = [finishes and job.replay is None for (job, _), finishes in zip(prepared, completing)]
        try:
            logits = self.model.prefill_batch(pieces, [job.cache for job, _ in prepared], samples)
            done = [job for (job, _), s in zip(prepared, samples) if s]
            sampled = self._sample(logits, done) if done else None
        except Exception as exc:  # the batch failed: end these requests, keep the engine running
            logger.exception("prefill step failed for %d request(s)", len(prepared))
            for job, _ in prepared:
                job.error = str(exc)
                self._end(job, "error")
            return None
        self._ran = self._prefilled_last = True
        self.stats.record(StepKind.PREFILL, requests=len(prepared), tokens=sum(n for _, n in prepared),
                          chunked=sum(not finishes for finishes in completing),
                          running=len(self.sched.running), waiting=len(self.sched.waiting), **self._usage())
        for (job, n), finishes in zip(prepared, completing):
            job.prefilled += n
            if finishes and job.replay is not None:
                job.replay = None  # recomputed after a preemption: the next input is already known (job.last)
            # after every piece, not only the last: while a long prompt is still being chunked, its
            # pages so far can already serve other requests
            self.sched.publish(job)
        if not done:
            return None  # only intermediate chunks, or recomputation: nothing to read
        for job in done:
            job.inflight += 1
        return _Launched(kind=StepKind.PREFILL, jobs=done, tokens=sampled)

    def _launch_decode(self, prev: _Launched | None) -> _Launched | None:
        """Launch one decode step and return it without reading its tokens.

        A request already in prev (its token not read yet) takes that token from the device.
        Others take their last token read. Returns None if nothing can run.
        """
        ready = self._decode_ready()
        if not ready:
            return None

        prev_rows = {id(job): row for row, job in enumerate(prev.jobs)} if prev else {}
        carried = [i for i, job in enumerate(ready) if id(job) in prev_rows]
        host = [0 if id(job) in prev_rows else job.last for job in ready]
        tokens = torch.tensor(host, device=self.device)
        if carried:  # the in-flight tokens go straight from the previous step's output
            src = torch.tensor([prev_rows[id(ready[i])] for i in carried], device=self.device)
            tokens[torch.tensor(carried, device=self.device)] = prev.tokens[src]
        try:
            if self.pool is not None:  # one slot table for the batch, one scatter and gather per layer
                logits = self.model.decode_paged(tokens, [job.cache for job in ready])
            else:
                logits = self.model.decode_batch(tokens, [job.cache for job in ready])  # (B, vocab)
            sampled = self._sample(logits, ready)
        except Exception as exc:  # the batch failed: end these requests, keep the engine running
            logger.exception("decode step failed for %d request(s)", len(ready))
            for job in ready:
                job.error = str(exc)
                self._end(job, "error")
            return None
        self._ran, self._prefilled_last = True, False
        self.stats.record(StepKind.DECODE, requests=len(ready), tokens=len(ready), chunked=0,
                          running=len(self.sched.running), waiting=len(self.sched.waiting), **self._usage())
        for job in ready:  # a request can have one step in flight already: this makes it two
            job.inflight += 1
        return _Launched(kind=StepKind.DECODE, jobs=ready, tokens=sampled)

    def _read(self, launched: _Launched) -> None:
        """Read a launched step's tokens to the host (waits for that step) and apply them."""
        for job, token in zip(launched.jobs, launched.tokens.tolist()):
            job.inflight -= 1
            if job not in self.sched.running:  # ended since launch: this token is dropped
                continue
            reason = self._emit(job, token)
            if reason:
                self._end(job, reason)

    def _emit(self, job: Job, token: int) -> str | None:
        """Record one generated token. Returns the finish reason if this token ends the request."""
        req = job.request
        job.credits -= 1
        job.count += 1
        job.generated.append(token)
        job.last = token
        reason = None
        if not req.ignore_eos and token in self.eos:
            reason = "stop"
        elif job.count >= req.max_new_tokens:
            reason = "length"
        self._outbox.append(Event("token", req.uid, token=token, reason=reason or ""))
        return reason
