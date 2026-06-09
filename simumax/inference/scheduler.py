"""Continuous-batching scheduler with chunked prefill.

Each iteration the scheduler fills a token budget (``max_num_batched_tokens``):
decode tokens first (to protect TPOT), then prefill chunks, admitting new
requests from the waiting queue while KV capacity and ``max_num_seqs`` allow.
It returns an ``IterationBatch`` for the cost kernel plus the per-request
bookkeeping the serving loop applies after charging time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

from simumax.inference.cost_kernel import IterationBatch
from simumax.inference.kv_cache import PagedKVCacheManager
from simumax.inference.config import EngineConfig
from simumax.inference.request import Request, ReqState


@dataclass
class ScheduledStep:
    batch: IterationBatch
    prefill: List[Tuple[Request, int, bool]] = field(default_factory=list)  # (req, chunk, completes)
    decode: List[Request] = field(default_factory=list)
    preempted: List[Request] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.prefill and not self.decode


class ContinuousBatchingScheduler:
    def __init__(self, kv: PagedKVCacheManager, engine: EngineConfig, decode_only: bool = False):
        self.kv = kv
        self.engine = engine
        # decode_only: PD decode pool — requests arrive already prefilled (KV
        # transferred in), so admit straight into DECODE and never run prefill.
        self.decode_only = decode_only
        self.waiting: List[Request] = []
        self.running: List[Request] = []
        # decode query tokens per step: MTP verifies draft_depth+1 positions
        self.decode_q_len = (engine.draft_depth + 1) if engine.enable_mtp else 1

    def add(self, req: Request) -> None:
        self.waiting.append(req)

    @property
    def num_active(self) -> int:
        return len(self.waiting) + len(self.running)

    def _token_budget(self) -> int:
        return self.engine.max_num_batched_tokens

    def schedule_iteration(self, now: float = 0.0) -> ScheduledStep:
        step = ScheduledStep(batch=IterationBatch(decode_q_len=self.decode_q_len))
        budget = self._token_budget()

        # 1) decode for running sequences (priority: protect TPOT)
        decode_reqs = [r for r in self.running if r.state == ReqState.DECODE]
        evicted = set()
        i = 0
        while i < len(decode_reqs):
            r = decode_reqs[i]
            if r.req_id in evicted:
                i += 1
                continue
            grow_to = r.context_len + self.decode_q_len
            if self.kv.reserve(r.req_id, grow_to):
                step.decode.append(r)
                step.batch.decode_kv_lens.append(r.context_len)
                budget -= self.decode_q_len
                i += 1
            else:
                # out of KV: evict the newest still-running, not-yet-evicted decode
                # request (LIFO). Each victim is evicted exactly once (no duplicate
                # enqueue / double-free); if the victim isn't r, retry r against the
                # freed pages next loop turn.
                victim = None
                for cand in reversed(decode_reqs):
                    if cand.req_id not in evicted and cand in self.running:
                        victim = cand
                        break
                if victim is None:
                    break
                evicted.add(victim.req_id)
                self.running.remove(victim)
                self.kv.free(victim.req_id)
                victim.state = ReqState.WAITING
                # Recompute-preemption: re-prefill the prompt on resume (decode KV lost),
                # but PRESERVE generated/first_token_ms so output isn't rewound and TTFT
                # isn't corrupted (the user already received the first token).
                if not self.decode_only:
                    victim.prompt_processed = 0
                self.waiting.insert(0, victim)
                step.preempted.append(victim)
                if victim is r:
                    i += 1
        if budget <= 0:
            self._finalize_batch(step)
            return step

        # 2a) decode-only (PD decode pool): admit already-prefilled requests into DECODE
        if self.decode_only:
            self._admit_decode(now, step)
            self._finalize_batch(step)
            return step

        # 2b) prefill: continue in-flight chunked prefills, then admit from waiting
        prefilling = [r for r in self.running if r.state == ReqState.PREFILL]
        for r in prefilling:
            budget = self._schedule_prefill_chunk(r, budget, step)
            if budget <= 0:
                break

        while budget > 0 and len(self.running) < self.engine.max_num_seqs and self.waiting:
            r = self.waiting[0]
            # admission control: require KV headroom for the first prefill chunk
            chunk = self._chunk_for(r, budget)
            if chunk <= 0:
                break
            if not self.kv.reserve(r.req_id, r.prompt_processed + chunk):
                break  # no KV headroom; try again next iteration
            self.waiting.pop(0)
            r.state = ReqState.PREFILL
            self.running.append(r)
            budget = self._apply_prefill_chunk(r, chunk, budget, step)

        self._finalize_batch(step)
        return step

    def _admit_decode(self, now: float, step: ScheduledStep) -> None:
        """PD decode pool: move already-prefilled waiting requests into DECODE and
        let them decode this iteration. The first token was produced by the prefill
        pool, so we stamp first_token_ms at admission (the decode pool's TPOT
        baseline = handoff time); the 2nd token lands at the end of this iteration."""
        budget = self._token_budget() - len(step.decode) * self.decode_q_len
        while (len(self.running) < self.engine.max_num_seqs and self.waiting
               and budget >= self.decode_q_len):
            r = self.waiting[0]
            grow_to = r.context_len + self.decode_q_len
            if not self.kv.reserve(r.req_id, grow_to):
                break  # KV full; retry next iteration
            self.waiting.pop(0)
            r.state = ReqState.DECODE
            if r.first_token_ms is None:
                r.first_token_ms = now
                r.token_times.append(now)
            self.running.append(r)
            step.decode.append(r)
            step.batch.decode_kv_lens.append(r.context_len)
            budget -= self.decode_q_len

    def _chunk_for(self, r: Request, budget: int) -> int:
        rem = r.remaining_prefill
        if self.engine.enable_chunked_prefill:
            return max(0, min(self.engine.chunk_size, rem, budget))
        return max(0, min(rem, budget)) if rem <= budget else 0

    def _schedule_prefill_chunk(self, r: Request, budget: int, step: ScheduledStep) -> int:
        chunk = self._chunk_for(r, budget)
        if chunk <= 0:
            return budget
        if not self.kv.reserve(r.req_id, r.prompt_processed + chunk):
            return budget
        return self._apply_prefill_chunk(r, chunk, budget, step)

    def _apply_prefill_chunk(self, r: Request, chunk: int, budget: int, step: ScheduledStep) -> int:
        completes = (r.prompt_processed + chunk) >= r.input_len
        # kv_len = context attended to = processed prompt so far + this chunk
        kv_len = r.prompt_processed + chunk
        step.prefill.append((r, chunk, completes))
        step.batch.prefill_groups.append((chunk, kv_len))
        return budget - chunk

    def _finalize_batch(self, step: ScheduledStep) -> None:
        # LM head runs on every logit-producing position: one per completing prefill,
        # and decode_q_len per decode sequence (MTP verifies draft_depth+1 positions).
        completes = sum(1 for (_, _, c) in step.prefill if c)
        step.batch.num_output_positions = completes + len(step.decode) * self.decode_q_len
