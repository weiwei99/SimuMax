"""Scheduler preemption correctness (from the cost-model audit).

Under KV pressure the decode loop evicts running sequences (LIFO). The old code
preempted ``decode_reqs[-1]`` repeatedly inside the loop, double-freeing it and
enqueuing duplicates of the same request; and it rewound a preempted request's
generated output and corrupted its TTFT. The fix evicts each victim exactly once
and preserves generated / first_token_ms (recompute-preemption re-prefills only).
"""
import os

import pytest

from simumax.inference.config import EngineConfig
from simumax.inference.kv_cache import PagedKVCacheManager
from simumax.inference.scheduler import ContinuousBatchingScheduler
from simumax.inference.request import Request, ReqState


def _running_decode_reqs(sched, kv, n, ctx):
    reqs = []
    for i in range(n):
        r = Request(req_id=i, arrival_ms=0.0, input_len=ctx - 1, output_len=20)
        r.state = ReqState.DECODE
        r.prompt_processed = ctx - 1
        r.generated = 1.0
        r.first_token_ms = 5.0
        r.token_times = [5.0]
        assert kv.reserve(r.req_id, r.context_len)
        sched.running.append(r)
        reqs.append(r)
    return reqs


def test_preemption_no_duplicate_eviction_or_enqueue():
    kv = PagedKVCacheManager(total_kv_bytes=10, bytes_per_token=1.0, page_size=1)  # 10 pages
    eng = EngineConfig(max_num_seqs=10, max_num_batched_tokens=1000)
    sched = ContinuousBatchingScheduler(kv, eng)
    _running_decode_reqs(sched, kv, n=3, ctx=3)   # 3 reqs x 3 pages = 9/10; growing -> preempt
    step = sched.schedule_iteration(now=10.0)

    pre_ids = [r.req_id for r in step.preempted]
    assert pre_ids and len(pre_ids) == len(set(pre_ids))           # each victim evicted once
    wait_ids = [r.req_id for r in sched.waiting]
    assert len(wait_ids) == len(set(wait_ids))                     # no duplicate enqueue
    # disjoint running / waiting (no request in both)
    assert not ({id(r) for r in sched.running} & {id(r) for r in sched.waiting})
    assert kv.used_pages >= 0
    # decoded requests + preempted account for all 3, no duplicates
    decoded = {r.req_id for r in step.decode}
    assert decoded.isdisjoint(set(pre_ids))
    assert decoded | set(pre_ids) == {0, 1, 2}


def test_preemption_preserves_generated_and_ttft():
    kv = PagedKVCacheManager(total_kv_bytes=10, bytes_per_token=1.0, page_size=1)
    eng = EngineConfig(max_num_seqs=10, max_num_batched_tokens=1000)
    sched = ContinuousBatchingScheduler(kv, eng)
    reqs = _running_decode_reqs(sched, kv, n=3, ctx=3)
    for r in reqs:
        r.generated = 7.0       # mid-decode progress to protect
    step = sched.schedule_iteration(now=10.0)
    for r in step.preempted:
        assert r.generated == 7.0           # output NOT rewound
        assert r.first_token_ms == 5.0      # TTFT NOT corrupted
        assert r.prompt_processed == 0      # re-prefill the prompt on resume
        assert r.state == ReqState.WAITING


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
