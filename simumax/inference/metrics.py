"""Metrics + trace export for the inference serving simulator."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

from simumax.inference.config import SLOConfig
from simumax.inference.serving_sim import ServingResult


def _pcts(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    arr = np.array([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
    }


class MetricsCollector:
    """Turns a ServingResult into the inference metrics dict."""

    def __init__(self, result: ServingResult, slo: Optional[SLOConfig] = None,
                 ttft_extra_ms: Optional[Dict[int, float]] = None):
        self.r = result
        self.slo = slo or result.config.slo
        # optional per-request TTFT addend (e.g. PD KV-transfer)
        self.ttft_extra = ttft_extra_ms or {}

    # ------------------------------------------------------------------ #
    def _ttft(self, req) -> Optional[float]:
        base = req.ttft_ms
        if base is None:
            return None
        return base + self.ttft_extra.get(req.req_id, 0.0)

    def _slo_ok(self, req) -> bool:
        ttft, tpot = self._ttft(req), req.tpot_ms
        ok = True
        defn = self.slo.goodput_definition
        if defn in ("ttft", "both") and self.slo.ttft_slo_ms is not None and ttft is not None:
            ok = ok and ttft <= self.slo.ttft_slo_ms
        if defn in ("tpot", "both") and self.slo.tpot_slo_ms is not None and tpot is not None:
            ok = ok and tpot <= self.slo.tpot_slo_ms
        return ok

    def collect(self) -> Dict:
        r = self.r
        records = r.records
        sys = r.kernel.system
        # use the mesh the kernel was ACTUALLY priced on (correct for PD decode pool /
        # any mesh override), not the top-level config mesh.
        mesh = r.kernel.mesh
        makespan_s = max(r.makespan_ms, 1e-9) / 1e3

        ttfts = [self._ttft(x) for x in records]
        tpots = [x.tpot_ms for x in records]
        itls = tpots  # mean ITL == TPOT in this analytical model

        total_out = sum(x.generated for x in records)
        total_in = sum(x.input_len for x in records)
        good_out = sum(x.generated for x in records if self._slo_ok(x))

        # --- bandwidth / flops utilization (per device) ---
        # MBU is utilization of the THEORETICAL peak HBM bandwidth (no efficiency derate;
        # deriving against the achievable peak would inflate MBU by 1/efficient_factor).
        bw = sys.accelerator.bandwidth.get("default")
        peak_bw_Bps = (bw.gbps * 1024 ** 3) if bw else 0.0
        bytes_moved = sum(r.iter_weight_bytes) + sum(r.iter_kv_read_bytes)
        mbu = (bytes_moved / (makespan_s * peak_bw_Bps)) if peak_bw_Bps else 0.0

        world = mesh.world_size
        matmul = sys.accelerator.op.get("matmul")
        peak_flops_dev = (matmul.tflops * 1e12) if matmul else 0.0
        avg_ctx = (total_in + total_out) / max(1, len(records)) if records else 1
        # MFU attention FLOPs must respect the sparse cap the cost kernel models:
        # DSA / DSV4 attend to ~index_topk tokens, not the full dense context.
        attn_ctx = int(max(1, avg_ctx))
        mdl = r.kernel.model
        if mdl.is_dsa and r.kernel.engine.model_sparse_attention and mdl.dsa_index_topk:
            attn_ctx = min(attn_ctx, int(mdl.dsa_index_topk))
        elif mdl.is_dsv4 and mdl.dsv4_index_topk:
            attn_ctx = min(attn_ctx, int(mdl.dsv4_index_topk) + int(mdl.dsv4_sliding_window or 0))
        fwd_flops_per_tok = mdl.flops_per_token(attn_ctx) / 3.0
        # The PD decode-only pool never prefilled its prompts (they arrive already
        # prefilled from the prefill pool), so its makespan prices only decode forwards.
        # Counting prefill FLOPs (total_in) here would inflate MFU by ~(in+out)/out.
        decode_only = getattr(r, "mode", "unified") == "decode"
        flop_tokens = total_out if decode_only else (total_in + total_out)
        total_flops = flop_tokens * fwd_flops_per_tok
        mfu = (total_flops / (makespan_s * peak_flops_dev * world)) if peak_flops_dev else 0.0

        # --- KV capacity / max batch ---
        kv = r.kv
        weight_gb = r.kernel.model_info["weight_bytes_per_device"] / 1e9
        avg_seq_ctx = int(avg_ctx)

        out = {
            "name": r.config.name,
            "infeasible": r.infeasible,
            "num_requests": len(records),
            "iterations": r.iterations,
            "makespan_ms": r.makespan_ms,
            "avg_batch_size": float(np.mean(r.iter_batch_tokens)) if r.iter_batch_tokens else 0.0,
            # latency
            "ttft_ms": _pcts(ttfts),
            "tpot_ms": _pcts(tpots),
            "itl_ms": _pcts(itls),
            # throughput
            "throughput_tokens_per_s": total_out / makespan_s,
            "goodput_tokens_per_s": good_out / makespan_s,
            "request_throughput_per_s": len(records) / makespan_s,
            "total_output_tokens": total_out,
            "total_input_tokens": 0 if decode_only else total_in,
            # utilization
            "mbu": mbu,
            "mfu": mfu,
            # capacity
            "weight_gb_per_device": weight_gb,
            "kv_cache_gb_per_device": kv.kv_cache_gb,
            "num_kv_pages": kv.num_total_pages,
            "max_concurrent_seqs": kv.max_concurrent_seqs(avg_seq_ctx),
            # diagnostics
            "decode_efficiency_fallback": r.kernel._fallback_ops,
            "slo": {
                "ttft_slo_ms": self.slo.ttft_slo_ms,
                "tpot_slo_ms": self.slo.tpot_slo_ms,
            },
        }
        return out


def write_trace(result: ServingResult, path: str) -> str:
    """Write a Chrome-trace timeline (prefill_chunk / decode_step / mixed slices)."""
    events = []
    pid = 0
    for start, dur, phase, toks in zip(
        result.iter_start_ms, result.iter_times_ms, result.iter_phase, result.iter_batch_tokens
    ):
        events.append({
            "name": phase,
            "ph": "X",
            "ts": start * 1e3,          # Chrome trace is microseconds
            "dur": max(dur * 1e3, 1.0),
            "pid": pid,
            "tid": 0,
            "args": {"batch_tokens": toks},
        })
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, fh, indent=1)
    return path


def print_report(metrics: Dict) -> None:
    m = metrics
    print(f"==== Inference: {m['name']} ====")
    if m["infeasible"]:
        print("  INFEASIBLE: weights leave no KV-cache budget (or prompt > capacity).")
        return
    print(f"  requests={m['num_requests']} iters={m['iterations']} makespan={m['makespan_ms']/1e3:.2f}s "
          f"avg_batch_tokens={m['avg_batch_size']:.0f}")
    print(f"  TTFT ms  mean={m['ttft_ms']['mean']:.1f} p50={m['ttft_ms']['p50']:.1f} p90={m['ttft_ms']['p90']:.1f} p99={m['ttft_ms']['p99']:.1f}")
    print(f"  TPOT ms  mean={m['tpot_ms']['mean']:.2f} p50={m['tpot_ms']['p50']:.2f} p90={m['tpot_ms']['p90']:.2f} p99={m['tpot_ms']['p99']:.2f}")
    print(f"  throughput={m['throughput_tokens_per_s']:.0f} tok/s  goodput={m['goodput_tokens_per_s']:.0f} tok/s  "
          f"req/s={m['request_throughput_per_s']:.2f}")
    print(f"  MBU={m['mbu']*100:.1f}%  MFU={m['mfu']*100:.1f}%")
    print(f"  weights={m['weight_gb_per_device']:.1f}GB/dev  KV={m['kv_cache_gb_per_device']:.1f}GB  "
          f"pages={m['num_kv_pages']}  max_concurrent_seqs={m['max_concurrent_seqs']}")
