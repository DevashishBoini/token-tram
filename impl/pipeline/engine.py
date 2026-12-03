"""Engine process: owns the model. Continuous batching with exclusive steps and overlapped execution.

Sockets (ZMQ):
  requests  PULL, bind     <- tokenizer (Request)
  control   PULL, bind     <- frontend (Ack, Abort)
  events    PUSH, connect  -> detokenizer (Event)

Each loop iteration launches exactly one step, of one kind:
  prefill step  the planned prompt pieces (a whole prompt, or a chunk of one), packed into one
                forward pass under prefill_token_budget. Requests whose prompt completes in the
                step get their first token sampled here.
  decode step   one new token for every decoding request with a free credit.
A step is never both. Prefill goes first whenever it has work.

Overlap: a step is launched on the GPU with its sampled tokens still on the device. The engine
then reads the previous step's tokens while the GPU runs the new one. The next launch takes a
carried request's input token straight from that output, so the CPU never waits for the GPU
just to feed the next step. The window has a cost: a request that ends on EOS in that window
may get one extra token computed, and its output is dropped on read. Length limits are known
before launch, so they cost nothing. overlap=False reads each step before the next launch.

Credits: a request gets buffer_tokens credits. Each token read costs one credit, and each Ack from
the frontend (the client read a token) returns one. A token in flight holds one credit, so credits
never go negative. A request with no free credit is left out of decode steps; the others keep
going, so one slow reader does not hold up the batch. A request with no Ack for stall_timeout_s
is cancelled.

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
every prompt, and of every finished request, are kept in a radix tree (impl/radix_cache.py) keyed by
their tokens. A new request whose sequence starts with cached tokens takes those pages and prefills
only the rest. Cached pages no running request holds are evicted, least recently used first, when the
pool needs room, before any request is preempted.

Tracing: every launched step is recorded (impl/stats.py): its kind, the requests and tokens it
carried, how many prefill pieces were partial prompts, the running and waiting counts, and the
memory figures. Preemptions are counted.

control_conn (a multiprocessing connection) is for the benchmark: peak memory, direct generation
for correctness checks, step statistics ("stats" returns them, "reset_stats" clears them), and
"clear_prefix", which empties the prefix cache.
It is served only when nothing is running.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection

import torch
import zmq
from torch import nn

from impl.generate import generate
from impl.paged_kv import PagePool
from impl.radix_cache import RadixCache
from impl.pipeline.messages import Abort, Ack, Event, Request
from impl.sampling import sample_token_tensor
from impl.scheduler import Job, Scheduler
from impl.stats import EngineStats, StepKind

logger = logging.getLogger("token_tram.engine")


@dataclass
class _Launched:
    """One step on the GPU whose tokens have not been read yet."""

    kind: StepKind
    jobs: list[Job]  # one row per request whose token this step produces, in row order
    tokens: torch.Tensor  # (len(jobs),) sampled token ids, still on the device


@torch.inference_mode()  # no autograd graph for any step: it would keep every step's activations alive
def run_engine(
    model: nn.Module,
    device: str,
    eos_token_ids: Sequence[int],
    addrs: dict[str, str],
    max_queue: int,
    buffer_tokens: int,
    stall_timeout_s: float,
    max_batch: int,
    kv_budget_bytes: int,
    kv_bytes_per_token: int,
    prefill_token_budget: int = 1024,
    overlap: bool = True,
    max_seq_len: int | None = None,
    paged_kv: bool = True,
    page_size: int = 16,
    optimistic_admission: bool = True,
    prefix_cache: bool = False,
    control_conn: Connection | None = None,
) -> None:
    if prefix_cache and not (paged_kv and optimistic_admission):
        raise ValueError("the prefix cache needs the paged layout with optimistic admission")
    ctx = zmq.Context()
    requests = ctx.socket(zmq.PULL)
    requests.bind(addrs["requests"])
    control = ctx.socket(zmq.PULL)
    control.bind(addrs["control"])
    events = ctx.socket(zmq.PUSH)
    events.connect(addrs["events"])
    poller = zmq.Poller()
    poller.register(requests, zmq.POLLIN)
    poller.register(control, zmq.POLLIN)

    eos = tuple(eos_token_ids)
    pool: PagePool | None = None
    prefix: RadixCache | None = RadixCache(page_size) if prefix_cache else None
    if paged_kv:  # one pool of pages sized by the budget; requests take pages as they grow
        cfg = model.config
        num_pages = kv_budget_bytes // (page_size * kv_bytes_per_token)
        pool = PagePool(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, num_pages, page_size,
                        device=device, dtype=next(model.parameters()).dtype)
        kv_budget_tokens = num_pages * page_size
        sched = Scheduler(max_batch, kv_budget_tokens, max_queue, page_size=page_size,
                          optimistic=optimistic_admission, prefix=prefix,
                          free_pages=lambda: pool.free_pages + (prefix.evictable_pages() if prefix else 0))
    else:  # contiguous: a request reserves its whole sequence as one buffer
        kv_budget_tokens = kv_budget_bytes // kv_bytes_per_token  # the scheduler counts token positions
        sched = Scheduler(max_batch, kv_budget_tokens, max_queue)
    jobs: dict[str, Job] = {}  # live requests (waiting or running) by uid
    aborted: set[str] = set()  # aborts that arrived before their request did
    stats = EngineStats()

    def usage() -> dict:
        """Memory figures for the step records: reserved and stored positions, and what is allocated."""
        # a shared page is stored once, in the tree, however many requests read it
        used = sum(j.cache.length - getattr(j.cache, "shared", 0) * page_size
                   for j in sched.running if j.cache is not None)
        if prefix is not None:
            used += prefix.cached_pages() * page_size
        if pool is not None:
            pages = pool.used_pages
            return {"reserved": sched.reserved_tokens, "used": used, "pages_used": pages,
                    "allocated": pages * pool.page_size}
        return {"reserved": sched.reserved_tokens, "used": used, "pages_used": 0,
                "allocated": sched.reserved_tokens}  # contiguous: each request holds its reservation

    def handle(msg) -> None:
        if isinstance(msg, Request):
            if msg.uid in aborted:
                aborted.discard(msg.uid)
                return
            if max_seq_len is not None:
                room = max_seq_len - len(msg.input_ids)
                if room <= 0:
                    logger.warning("request %s rejected: prompt of %d tokens fills the %d-token context",
                                   msg.uid, len(msg.input_ids), max_seq_len)
                    events.send_pyobj(Event(
                        "finish", msg.uid, reason="error", prompt_tokens=len(msg.input_ids),
                        error=f"prompt of {len(msg.input_ids)} tokens fills the model's {max_seq_len}-token context"))
                    return
                if msg.max_new_tokens > room:  # clamp the output to the room left
                    msg = dataclasses.replace(msg, max_new_tokens=room)
            job = Job(
                request=msg,
                enqueued_at=time.perf_counter(),
                credits=buffer_tokens,
                cancel_event=threading.Event(),
                generator=torch.Generator(device=device).manual_seed(msg.sampling["seed"]),
            )
            status = sched.submit(job)
            if status == "queued":
                jobs[msg.uid] = job
            elif status == "full":
                logger.warning("request %s rejected: queue is full (max_queue=%d)", msg.uid, max_queue)
                events.send_pyobj(Event("rejected", msg.uid))
            else:  # too_large: even an empty batch could not hold it
                logger.warning("request %s rejected: needs %d KV token positions, budget is %d",
                               msg.uid, sched.tokens_needed(job), kv_budget_tokens)
                events.send_pyobj(Event(
                    "finish", msg.uid, reason="error", prompt_tokens=len(msg.input_ids),
                    error=f"request needs {sched.tokens_needed(job)} KV token positions; "
                          f"budget is {kv_budget_tokens}"))
        elif isinstance(msg, Ack):
            job = jobs.get(msg.uid)
            if job is not None:
                job.credits += msg.n
        elif isinstance(msg, Abort):
            job = jobs.get(msg.uid)
            if job is None:
                aborted.add(msg.uid)
            else:
                job.cancel_event.set()  # a running job stops at the next step
                if job in sched.waiting:
                    sched.remove_waiting(job)
                    jobs.pop(msg.uid, None)

    def drain(timeout_ms: int) -> None:
        """Handle all messages that are waiting. Blocks up to timeout_ms if none are."""
        ready = dict(poller.poll(timeout_ms))
        for sock in (requests, control):
            if sock in ready:
                while True:
                    try:
                        handle(sock.recv_pyobj(zmq.NOBLOCK))
                    except zmq.Again:
                        break

    def finish(job: Job, reason: str) -> None:
        req = job.request
        if reason == "error":
            logger.error("request %s ended with an error after %d tokens: %s",
                         req.uid, job.count, job.error or "no message")
        elif reason == "cancelled":
            logger.info("request %s cancelled after %d tokens", req.uid, job.count)
        events.send_pyobj(Event("finish", req.uid, reason=reason, error=job.error,
                                prompt_tokens=job.prompt_len, completion_tokens=job.count))
        jobs.pop(req.uid, None)

    def sample(logits: torch.Tensor, job: Job) -> torch.Tensor:
        s = job.request.sampling
        return sample_token_tensor(logits, temperature=s["temperature"], top_k=s["top_k"],
                                   top_p=s["top_p"], generator=job.generator)

    def emit(job: Job, token: int) -> str | None:
        """Send one generated token. Returns the finish reason if this token ends the request."""
        req = job.request
        job.credits -= 1
        job.count += 1
        job.generated.append(token)
        job.last = token
        events.send_pyobj(Event("token", req.uid, token=token))
        if not req.ignore_eos and token in eos:
            return "stop"
        if job.count >= req.max_new_tokens:
            return "length"
        return None

    def end(job: Job, reason: str) -> None:
        if reason != "error":  # a failed step leaves the cache unreliable; the others stored valid pages
            sched.publish(job)
        sched.release(job)
        finish(job, reason)

    def reap() -> None:
        """Cancelled requests leave; decoding requests with no credits for too long are stalled out."""
        now = time.monotonic()
        for job in list(sched.running):
            if job.cancelled:
                end(job, "cancelled")
            elif job.decoding and job.credits <= 0:
                if job.blocked_since is None:
                    job.blocked_since = now
                elif now - job.blocked_since >= stall_timeout_s:
                    job.error = f"client read nothing for {stall_timeout_s:g} s"
                    end(job, "error")
            else:
                job.blocked_since = None

    # ----- pages: planning, trimming and preemption (paged layout only) -----

    def prefill_need(plan: list[tuple[Job, int]]) -> int:
        return sum(sched.plan_pages(job, n) for job, n in plan)

    def decode_ready() -> list[Job]:
        """The requests the next decode step would include, in admission order."""
        ready: list[Job] = []
        for job in sched.running:
            if not job.decoding or job.cancelled:
                continue
            if job.credits - job.inflight <= 0:  # every credit is already spent or in flight
                continue
            if job.count + job.inflight >= job.request.max_new_tokens:  # the length limit is known now
                continue
            ready.append(job)
        return ready

    def decode_need() -> int:
        return sum(j.cache.pages_needed(j.cache.length + 1) for j in decode_ready())

    def fit_plan(plan: list[tuple[Job, int]]) -> list[tuple[Job, int]]:
        """Keep the longest prefix of the plan that fits the free pages, in plan order. The admissions
        that do not fit go back to the front of the queue, in their original order (FIFO holds)."""
        kept: list[tuple[Job, int]] = []
        budget = pool.free_pages
        for i, (job, n) in enumerate(plan):
            need = sched.plan_pages(job, n)
            if need <= budget:
                kept.append((job, n))
                budget -= need
                continue
            for later, _ in reversed(plan[i:]):  # give back the new admissions, last one first
                if later.cache is None:  # admitted this round, nothing launched for it yet
                    sched.unadmit(later)
            break
        return kept

    def reclaim(need: int) -> None:
        """Evict cached pages no running request holds until `need` pages are free, or none are left."""
        if prefix is not None and pool.free_pages < need:
            pool.free(prefix.evict(need - pool.free_pages))

    def make_room(need: int, exclude: set[int]) -> None:
        """Free pages until `need` are free: first evict cached pages, then preempt the most recently
        admitted requests that hold pages. Only called with no step in flight, so the victims' caches
        are settled."""
        reclaim(need)
        while pool.free_pages < need:
            victim = next((j for j in reversed(sched.running)
                           if id(j) not in exclude and j.cache is not None and j.cache.pages), None)
            if victim is None:
                logger.warning("pool short by %d page(s) with nothing left to preempt", need - pool.free_pages)
                return
            logger.info("preempting request %s after %d tokens: pool has %d of %d pages free",
                        victim.request.uid, victim.count, pool.free_pages, pool.num_pages)
            sched.preempt(victim)
            stats.note_preemption()

    def launch_prefill(plan: list[tuple[Job, int]]) -> _Launched | None:
        """Launch the planned pieces in one packed pass. Returns the step if any request produces a
        token in it (its sequence completes and it is not recomputing after a preemption)."""
        prepared: list[tuple[Job, int]] = []
        for job, n in plan:
            req = job.request
            if not job.started:
                job.started = True
                events.send_pyobj(Event("started", req.uid, text_mode=req.text_mode,
                                        queue_wait_ms=(time.perf_counter() - job.enqueued_at) * 1000))
            try:
                if job.cache is None:  # paged: pages come as the sequence grows; contiguous: one buffer
                    job.cache = (pool.new_cache() if pool is not None
                                 else model.new_cache(job.prompt_len + req.max_new_tokens))
                if job.shared:  # start after the pages taken from the prefix cache
                    job.cache.adopt(job.shared)
                if prefix is not None:
                    stats.note_prefix(len(job.shared) * page_size, job.target_len)
            except Exception as exc:
                logger.exception("could not allocate the cache for request %s", req.uid)
                job.error = str(exc)
                end(job, "error")
                continue
            prepared.append((job, n))
        if not prepared:
            return None

        pieces = [torch.tensor(job.sequence[job.prefilled:job.prefilled + n], device=device)
                  for job, n in prepared]
        completing = [job.prefilled + n == job.target_len for job, n in prepared]
        samples = [finishes and job.replay is None for (job, _), finishes in zip(prepared, completing)]
        try:
            logits = model.prefill_batch(pieces, [job.cache for job, _ in prepared], samples)
            done = [job for (job, _), s in zip(prepared, samples) if s]
            sampled = (torch.stack([sample(logits[row], job) for row, job in enumerate(done)])
                       if done else None)
        except Exception as exc:  # the batch failed: end these requests, keep the engine running
            logger.exception("prefill step failed for %d request(s)", len(prepared))
            for job, _ in prepared:
                job.error = str(exc)
                end(job, "error")
            return None
        stats.record(StepKind.PREFILL, requests=len(prepared), tokens=sum(n for _, n in prepared),
                     chunked=sum(not finishes for finishes in completing),
                     running=len(sched.running), waiting=len(sched.waiting), **usage())
        for (job, n), finishes in zip(prepared, completing):
            job.prefilled += n
            if finishes and job.replay is not None:
                job.replay = None  # recomputed after a preemption: the next input is already known (job.last)
            if finishes:
                sched.publish(job)  # its prompt's full pages can serve the next request
        if not done:
            return None  # only intermediate chunks, or recomputation: nothing to read
        for job in done:
            job.inflight += 1
        return _Launched(kind=StepKind.PREFILL, jobs=done, tokens=sampled)

    def launch_decode(prev: _Launched | None) -> _Launched | None:
        """Launch one decode step and return it without reading its tokens.

        A request already in prev (its token not read yet) takes that token from the device.
        Others take their last token read. Returns None if nothing can run.
        """
        ready = decode_ready()
        if not ready:
            return None

        prev_rows = {id(job): row for row, job in enumerate(prev.jobs)} if prev else {}
        carried = [i for i, job in enumerate(ready) if id(job) in prev_rows]
        host = [0 if id(job) in prev_rows else job.last for job in ready]
        tokens = torch.tensor(host, device=device)
        if carried:  # the in-flight tokens go straight from the previous step's output
            src = torch.tensor([prev_rows[id(ready[i])] for i in carried], device=device)
            tokens[torch.tensor(carried, device=device)] = prev.tokens[src]
        try:
            if pool is not None:  # one slot table for the batch, one scatter and gather per layer
                logits = model.decode_paged(tokens, [job.cache for job in ready])
            else:
                logits = model.decode_batch(tokens, [job.cache for job in ready])  # (B, vocab)
            sampled = torch.stack([sample(logits[row], job) for row, job in enumerate(ready)])
        except Exception as exc:  # the batch failed: end these requests, keep the engine running
            logger.exception("decode step failed for %d request(s)", len(ready))
            for job in ready:
                job.error = str(exc)
                end(job, "error")
            return None
        stats.record(StepKind.DECODE, requests=len(ready), tokens=len(ready), chunked=0,
                     running=len(sched.running), waiting=len(sched.waiting), **usage())
        for job in ready:  # a request can have one step in flight already: this makes it two
            job.inflight += 1
        return _Launched(kind=StepKind.DECODE, jobs=ready, tokens=sampled)

    def read(launched: _Launched) -> None:
        """Read a launched step's tokens to the host (waits for that step) and apply them."""
        for job, token in zip(launched.jobs, launched.tokens.tolist()):
            job.inflight -= 1
            if job not in sched.running:  # ended since launch: this token is dropped
                continue
            reason = emit(job, token)
            if reason:
                end(job, reason)

    def handle_control() -> None:
        cmd = control_conn.recv()
        name = cmd[0]
        cuda = device == "cuda"
        if name == "peak":
            reply = torch.cuda.max_memory_allocated() if cuda else None
        elif name == "reset_peak":
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            reply = None
        elif name == "empty_cache":
            if cuda:
                torch.cuda.empty_cache()
            reply = None
        elif name == "direct":  # cmd = ("direct", token_ids, n): greedy, no server involved
            reply = generate(model, torch.tensor([cmd[1]], device=device), cmd[2], eos_token_ids=())
        elif name == "stats":
            reply = stats.snapshot()
        elif name == "clear_prefix":  # benchmark: start a configuration with an empty prefix cache
            if prefix is not None:
                pool.free(prefix.evict(prefix.cached_pages()))
            reply = None
        elif name == "reset_stats":
            stats.reset()
            reply = None
        else:
            reply = ValueError(f"unknown control command {name!r}")
        control_conn.send(reply)

    in_flight: _Launched | None = None  # the last launched step, not yet read
    try:
        while True:
            drain(0)
            if control_conn is not None and in_flight is None and not sched.running and control_conn.poll():
                try:
                    handle_control()
                except EOFError:  # the other end closed (the benchmark is gone): serve requests without it
                    control_conn = None
                continue
            reap()
            plan = sched.next_prefill(prefill_token_budget)  # also admits waiting requests
            if pool is not None:
                if plan:
                    reclaim(prefill_need(plan))  # cached pages nobody holds make room first
                if plan and prefill_need(plan) > pool.free_pages:
                    if in_flight is not None:  # victims must have no step in flight
                        read(in_flight)
                        in_flight = None
                    first_need = sched.plan_pages(*plan[0])
                    make_room(prefill_need(plan), exclude={id(j) for j, _ in plan})
                    plan = fit_plan(plan)
                    if not plan and not any(j.decoding for j in sched.running):
                        # nothing can decode and the first piece does not fit: free the newest holder
                        # so the next plan can run (the requests here are all still prefilling)
                        make_room(first_need, exclude=set())
                        plan = []
                if not plan:
                    reclaim(decode_need())
                if not plan and decode_need() > pool.free_pages:
                    if in_flight is not None:
                        read(in_flight)
                        in_flight = None
                    make_room(decode_need(), exclude=set())
            launched = launch_prefill(plan) if plan else launch_decode(in_flight)
            if in_flight is not None:
                read(in_flight)  # the GPU is busy with `launched`: this read overlaps with it
            in_flight = launched
            if not overlap and in_flight is not None:
                read(in_flight)  # overlap off: read at once (the baseline)
                in_flight = None
            if launched is None and in_flight is None:
                drain(50)  # nothing can run: wait for an ack, a request or an abort
    except BaseException:
        logger.exception("engine loop stopped")  # the reason for a dead engine
        raise
    finally:
        for sock in (requests, control, events):
            sock.close(linger=0)
        ctx.term()
