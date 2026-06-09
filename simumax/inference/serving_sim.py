"""ServingSimulator — iteration-stepped continuous-batching inference timeline.

This is the deterministic default loop (O(iterations)): each iteration the
scheduler builds a mixed prefill+decode batch, the cost kernel prices it, the
clock advances by that iteration's time, and request states/timestamps update.
It reuses SimuMax's per-operator cost engine via ``InferenceCostKernel`` and
collects the raw per-request records that ``MetricsCollector`` turns into
TTFT / TPOT / throughput / MBU / max-batch numbers.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import InferenceConfig
from simumax.inference.cost_kernel import InferenceCostKernel
from simumax.inference.kv_cache import PagedKVCacheManager
from simumax.inference.request import Request, ReqState
from simumax.inference.scheduler import ContinuousBatchingScheduler, ScheduledStep


_MAX_ITERS = 2_000_000


@dataclass
class ServingResult:
    records: List[Request]                 # finished requests
    makespan_ms: float
    iterations: int
    kv: PagedKVCacheManager
    kernel: InferenceCostKernel
    config: InferenceConfig
    mode: str = "unified"                  # "unified" | "prefill" | "decode" (PD pool)
    infeasible: bool = False
    # accumulated iteration telemetry (for MBU / batch stats)
    iter_times_ms: List[float] = field(default_factory=list)
    iter_batch_tokens: List[int] = field(default_factory=list)
    iter_kv_read_bytes: List[float] = field(default_factory=list)
    iter_weight_bytes: List[float] = field(default_factory=list)
    iter_phase: List[str] = field(default_factory=list)
    iter_start_ms: List[float] = field(default_factory=list)


class ServingSimulator:
    def __init__(self, model: ModelConfig, system: SystemConfig, config: InferenceConfig,
                 mode: str = "unified", mesh=None):
        """mode: 'unified' (prefill+decode), 'prefill' (finish at first token, for
        the PD-disaggregation prefill pool), or 'decode' (PD decode pool — requests
        arrive already prefilled with KV transferred in, only decode iterations run).
        ``mesh`` overrides config.mesh (used to price the prefill vs decode pools on
        different parallelism)."""
        self.model = model
        self.system = system
        self.config = config
        self.engine = config.engine
        self.workload = config.workload
        self.mode = mode
        self.mesh = mesh if mesh is not None else config.mesh

        self.kernel = InferenceCostKernel(model, self.mesh, self.engine, system)
        weight_bytes = self.kernel.model_info["weight_bytes_per_device"]
        total_hbm = system.accelerator.mem_gbs * 1e9
        total_kv_bytes = total_hbm * config.kv_cache_mem_fraction - weight_bytes
        self.kv = PagedKVCacheManager(
            total_kv_bytes=total_kv_bytes,
            bytes_per_token=self.kernel.model_info["kv_bytes_per_token"],
            page_size=self.engine.page_size,
        )
        self.scheduler = ContinuousBatchingScheduler(
            self.kv, self.engine, decode_only=(mode == "decode"))
        self.tokens_per_decode_step = 1.0 + (
            self.engine.expected_accepted if self.engine.enable_mtp else 0.0
        )

    # ------------------------------------------------------------------ #
    # workload generation                                                #
    # ------------------------------------------------------------------ #
    def _generate_requests(self) -> List[Request]:
        w = self.workload
        rng = random.Random(w.seed)
        reqs: List[Request] = []
        arrival = 0.0
        for i in range(w.num_requests):
            inp = max(1, min(w.input_len.sample(rng), self.config.max_model_len - 1))
            out = max(1, min(w.output_len.sample(rng), self.config.max_model_len - inp))
            if w.mode == "poisson_arrival" and w.qps > 0:
                arrival += rng.expovariate(w.qps) * 1000.0  # seconds -> ms
            req = Request(req_id=i, arrival_ms=arrival, input_len=inp, output_len=out)
            if self.mode == "decode":
                # PD decode pool: prefill already happened on the prefill pool, so the
                # request arrives with its prompt processed and the first token produced.
                req.prompt_processed = inp
                req.generated = 1.0
            reqs.append(req)
        return reqs

    # ------------------------------------------------------------------ #
    # main loop                                                          #
    # ------------------------------------------------------------------ #
    def run(self) -> ServingResult:
        pool = self._generate_requests()
        result = ServingResult(
            records=[], makespan_ms=0.0, iterations=0, kv=self.kv,
            kernel=self.kernel, config=self.config, mode=self.mode,
        )
        if self.kv.num_total_pages <= 0:
            result.infeasible = True
            return result

        now = 0.0
        idx = 0
        closed_loop = self.workload.mode in ("fixed_concurrency", "trace")
        iters = 0
        while iters < _MAX_ITERS:
            # inject arrivals
            if closed_loop:
                while self.scheduler.num_active < self.workload.concurrency and idx < len(pool):
                    r = pool[idx]
                    r.arrival_ms = now
                    self.scheduler.add(r)
                    idx += 1
            else:
                while idx < len(pool) and pool[idx].arrival_ms <= now:
                    self.scheduler.add(pool[idx])
                    idx += 1

            step = self.scheduler.schedule_iteration(now)
            if step.is_empty:
                if not closed_loop and idx < len(pool):
                    now = max(now, pool[idx].arrival_ms)  # fast-forward to next arrival
                    continue
                if self.scheduler.num_active == 0 and idx >= len(pool):
                    break  # all done
                # nothing schedulable but work remains -> KV can't fit a single chunk
                result.infeasible = True
                break

            cost = self.kernel.iteration_cost(step.batch)
            has_p = bool(step.batch.prefill_groups)
            has_d = bool(step.batch.decode_kv_lens)
            phase = "mixed" if (has_p and has_d) else ("prefill_chunk" if has_p else "decode_step")
            result.iter_start_ms.append(now)
            now += cost.total_ms
            iters += 1
            result.iter_times_ms.append(cost.total_ms)
            result.iter_batch_tokens.append(step.batch.total_tokens)
            result.iter_kv_read_bytes.append(cost.kv_read_bytes)
            result.iter_weight_bytes.append(cost.weight_read_bytes)
            result.iter_phase.append(phase)
            self._apply(step, now, result.records)

        result.makespan_ms = now
        result.iterations = iters
        return result

    def _apply(self, step: ScheduledStep, now: float, records: List[Request]) -> None:
        for (req, chunk, completes) in step.prefill:
            req.prompt_processed += chunk
            if completes:
                if req.first_token_ms is None:
                    # fresh prefill: the first output token is produced now
                    req.first_token_ms = now
                    req.token_times.append(now)
                    req.generated = 1.0
                # else: resuming after a recompute-preemption — keep generated and
                # first_token_ms (do not rewind output or corrupt TTFT).
                if self.mode == "prefill":
                    # PD prefill pool: hand off after producing the first token
                    self._finish(req, now, records)
                    continue
                req.state = ReqState.DECODE
                if req.generated >= req.output_len:
                    self._finish(req, now, records)
        for req in step.decode:
            if req.state != ReqState.DECODE:
                continue
            req.generated += self.tokens_per_decode_step
            req.decode_iters += 1
            req.token_times.append(now)
            if req.generated >= req.output_len:
                self._finish(req, now, records)

    def _finish(self, req: Request, now: float, records: List[Request]) -> None:
        req.state = ReqState.FINISHED
        req.finish_ms = now
        req.generated = min(req.generated, float(req.output_len))
        self.kv.free(req.req_id)
        if req in self.scheduler.running:
            self.scheduler.running.remove(req)
        records.append(req)
