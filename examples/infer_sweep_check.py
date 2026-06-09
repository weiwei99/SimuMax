"""Parallel inference sweep on B200 + automated sanity checks.

Runs a grid of (model x parameter/feature) inference simulations on the B200
system in parallel (one process per case), then runs physics + cross-config
checks and reports anything obviously unreasonable.

    PYTHONPATH=. python examples/infer_sweep_check.py

Findings are graded:
  FAIL  — unphysical / almost certainly a bug (e.g. MBU>100%, decode faster than
          a single weight read, NaN/negatives).
  WARN  — suspicious or a known-but-uncalibrated effect (e.g. comm-dominated
          decode -> see the calibration note in docs/inference.md).
"""
from __future__ import annotations

import math
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")

SYSTEM = "b200_bf16_ceperm"

# per-model parallel mesh (MoE needs EP to fit; dense uses plain TP)
MESH = {
    "deepseekv4": {"world_size": 32, "tp_size": 8, "ep_size": 32, "dtype": "bf16"},
    "glm5":       {"world_size": 32, "tp_size": 8, "ep_size": 32, "dtype": "bf16"},
    "qwen3-32b":  {"world_size": 8,  "tp_size": 8, "ep_size": 1,  "dtype": "bf16"},
}
BASE_ENGINE = {
    "enable_continuous_batching": True, "enable_chunked_prefill": True,
    "chunk_size": 2048, "max_num_batched_tokens": 8192, "max_num_seqs": 512,
    "weight_dtype": "bf16", "kv_cache_dtype": "bf16", "page_size": 16,
}
# per-model default weight dtype (DeepSeek-V4-Pro is 1.6T -> needs FP4 to fit)
WEIGHT_DTYPE = {"deepseekv4": "fp4"}


def _cases():
    cases = []
    for model in MESH:
        base_wl = dict(mode="fixed_concurrency", num_requests=128, concurrency=64,
                       input_len={"kind": "const", "value": 2048},
                       output_len={"kind": "const", "value": 128})
        variants = {
            "base":      (dict(base_wl), dict(BASE_ENGINE)),
            "long_in":   ({**base_wl, "input_len": {"kind": "const", "value": 8192}}, dict(BASE_ENGINE)),
            "high_conc": ({**base_wl, "concurrency": 256, "num_requests": 256}, dict(BASE_ENGINE)),
            "fp8":       (dict(base_wl), {**BASE_ENGINE, "weight_dtype": "fp8", "kv_cache_dtype": "fp8"}),
            "mtp":       (dict(base_wl), {**BASE_ENGINE, "enable_mtp": True, "draft_depth": 1, "acceptance_rate": 0.8}),
        }
        for variant, (wl, eng) in variants.items():
            # apply the model's default weight dtype unless the variant set fp8 explicitly
            wd = WEIGHT_DTYPE.get(model)
            if wd and eng.get("weight_dtype") != "fp8":
                eng["weight_dtype"] = wd
            mesh = dict(MESH[model])
            if eng.get("weight_dtype") in ("fp8", "fp4"):
                mesh["weight_dtype"] = eng["weight_dtype"]
            cases.append(dict(
                label=f"{model}/{variant}", group=model, variant=variant,
                model=model, system=SYSTEM, mesh=mesh, workload=wl, engine=eng,
                max_model_len=32768,
            ))
    return cases


def run_case(case: dict) -> dict:
    """Worker: build + run one simulation, return metrics + physics diagnostics."""
    from simumax.core.config import ModelConfig, SystemConfig
    from simumax.inference.config import InferenceConfig
    from simumax.inference.cost_kernel import InferenceCostKernel, IterationBatch
    from simumax.inference.serving_sim import ServingSimulator
    from simumax.inference.metrics import MetricsCollector
    from simumax.utils import get_simu_model_config, get_simu_system_config

    model = ModelConfig.init_from_config_file(get_simu_model_config(case["model"]))
    system = SystemConfig.init_from_config_file(get_simu_system_config(case["system"]))
    cfg = InferenceConfig.init_from_dict({
        "name": case["label"], "max_model_len": case["max_model_len"],
        "kv_cache_mem_fraction": 0.9,
        "mesh": case["mesh"], "workload": case["workload"], "engine": case["engine"],
        "slo": {"ttft_slo_ms": 2000, "tpot_slo_ms": 50, "goodput_definition": "both"},
    })
    cfg.sanity_check()

    res = ServingSimulator(model, system, cfg).run()
    m = MetricsCollector(res, cfg.slo).collect()

    # physics diagnostics from a representative decode iteration
    kernel = InferenceCostKernel(model, cfg.mesh, cfg.engine, system)
    conc = case["workload"]["concurrency"]
    ctx = case["workload"]["input_len"]["value"] + case["workload"]["output_len"]["value"] // 2
    bd = kernel.iteration_cost(IterationBatch(decode_kv_lens=[ctx] * conc, decode_q_len=1,
                                              num_output_positions=conc))
    # latency-vs-bandwidth discriminator: re-price comm at half the decode batch.
    # bandwidth-bound comm halves with tokens (~0.5); latency-bound comm stays ~flat
    # (~1.0). Only the latency-bound regime is the uncalibrated-tiny-message bug.
    half = max(1, conc // 2)
    bd_half = kernel.iteration_cost(IterationBatch(decode_kv_lens=[ctx] * half, decode_q_len=1,
                                                   num_output_positions=half))
    comm_scaling = (bd_half.comm_ms / bd.comm_ms) if bd.comm_ms else 0.0
    bw = system.accelerator.bandwidth.get("default")
    peak_bw = bw.gbps * 1024 ** 3 * bw.efficient_factor
    weight_floor_ms = kernel.model_info["weight_bytes_per_device"] / peak_bw * 1e3 if peak_bw else 0.0

    return {
        "label": case["label"], "group": case["group"], "variant": case["variant"],
        "model_name": model.model_name, "attn": model.attention_type,
        "ep": case["mesh"].get("ep_size", 1),
        "diag_phys_ms": bd.total_ms * (1 - (bd.comm_ms / bd.total_ms if bd.total_ms else 0.0)),
        "infeasible": m["infeasible"],
        "ttft": m["ttft_ms"]["mean"], "tpot": m["tpot_ms"]["mean"],
        "thr": m["throughput_tokens_per_s"], "good": m["goodput_tokens_per_s"],
        "mbu": m["mbu"], "mfu": m["mfu"],
        "weight_gb": m["weight_gb_per_device"], "kv_gb": m["kv_cache_gb_per_device"],
        "maxseq": m["max_concurrent_seqs"], "avg_batch": m["avg_batch_size"],
        "weight_dtype": case["engine"].get("weight_dtype", "bf16"),
        "diag_total_ms": bd.total_ms, "diag_comm_frac": (bd.comm_ms / bd.total_ms) if bd.total_ms else 0.0,
        "diag_moe_frac": (bd.moe_gemm_ms / bd.total_ms) if bd.total_ms else 0.0,
        "comm_scaling": comm_scaling,            # ~0.5 bandwidth-bound, ~1.0 latency-bound
        "offered_concurrency": conc,
        "weight_floor_ms": weight_floor_ms,
        "hbm_gb": system.accelerator.mem_gbs,
    }


def _finite(*xs):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def sanity_checks(results):
    findings = []
    by_key = {(r["group"], r["variant"]): r for r in results}

    def add(sev, label, msg):
        findings.append((sev, label, msg))

    for r in results:
        L = r["label"]
        # bounds / physical sanity
        if r["infeasible"]:
            add("FAIL", L, "infeasible (weights leave no KV budget) — unexpected for this mesh")
            continue
        if not _finite(r["ttft"], r["tpot"], r["thr"], r["mbu"], r["mfu"]):
            add("FAIL", L, "non-finite metric (NaN/inf)")
        if r["ttft"] <= 0 or r["tpot"] <= 0 or r["thr"] <= 0:
            add("FAIL", L, f"non-positive metric: ttft={r['ttft']:.1f} tpot={r['tpot']:.2f} thr={r['thr']:.1f}")
        if r["mbu"] > 1.0:
            add("FAIL", L, f"MBU={r['mbu']*100:.0f}% > 100% (exceeds memory bandwidth — unphysical)")
        if r["mfu"] > 1.0:
            add("FAIL", L, f"MFU={r['mfu']*100:.0f}% > 100% (exceeds peak FLOPS — unphysical)")
        if r["weight_gb"] >= r["hbm_gb"]:
            add("FAIL", L, f"weights {r['weight_gb']:.0f}GB >= HBM {r['hbm_gb']}GB")
        # decode must read weights at least once -> TPOT floor
        if r["tpot"] < 0.9 * r["weight_floor_ms"]:
            add("FAIL", L, f"TPOT {r['tpot']:.2f}ms < weight-read floor {r['weight_floor_ms']:.2f}ms (decode too fast)")
        # comm-dominated decode: only suspicious when LATENCY-bound (comm stays flat
        # as the batch shrinks) — that is the uncalibrated tiny-message signature.
        # Bandwidth-bound comm (halves with the batch) at large batch / cross-node EP
        # is expected physics (genuine dispatch volume), not a calibration gap.
        if r["diag_comm_frac"] > 0.6 and r.get("comm_scaling", 1.0) > 0.8:
            src = "EP all-to-all + TP all-reduce" if r["ep"] > 1 else "TP all-reduce"
            add("WARN", L, f"decode comm LATENCY-bound ({r['diag_comm_frac']*100:.0f}% of iter; {src}); "
                           f"comm flat vs batch (scaling={r['comm_scaling']:.2f}); physical (compute+mem) decode "
                           f"floor ≈ {r['diag_phys_ms']:.1f}ms — collective latency uncalibrated for tiny decode "
                           f"messages (see docs/inference.md)")
        if r["maxseq"] <= 0:
            add("FAIL", L, "max_concurrent_seqs <= 0")

    # cross-config checks within each model group
    for model in MESH:
        base = by_key.get((model, "base"))
        if not base or base["infeasible"]:
            continue
        fp8 = by_key.get((model, "fp8"))
        mtp = by_key.get((model, "mtp"))
        longi = by_key.get((model, "long_in"))
        hc = by_key.get((model, "high_conc"))
        # fp8-vs-bf16 cross-checks only make sense when the base ran in bf16 weights
        # (e.g. DeepSeek-V4-Pro's base is fp4, so "fp8 ~= 0.5x base" would be inverted).
        if fp8 and not fp8["infeasible"] and base.get("weight_dtype") == "bf16":
            if not (0.45 * base["weight_gb"] <= fp8["weight_gb"] <= 0.55 * base["weight_gb"]):
                add("WARN", f"{model}/fp8", f"fp8 weight {fp8['weight_gb']:.1f}GB not ~0.5x bf16 {base['weight_gb']:.1f}GB")
            if fp8["maxseq"] < base["maxseq"]:
                add("WARN", f"{model}/fp8", f"fp8-KV max_concurrent {fp8['maxseq']} < bf16 {base['maxseq']} (expected >=)")
        if mtp and not mtp["infeasible"]:
            if mtp["tpot"] >= base["tpot"]:
                add("WARN", f"{model}/mtp", f"MTP TPOT {mtp['tpot']:.1f} not < base {base['tpot']:.1f}")
            if mtp["thr"] <= base["thr"]:
                add("WARN", f"{model}/mtp", f"MTP throughput {mtp['thr']:.0f} not > base {base['thr']:.0f}")
        if longi and not longi["infeasible"] and longi["ttft"] <= base["ttft"]:
            add("WARN", f"{model}/long_in", f"longer input TTFT {longi['ttft']:.0f} not > base {base['ttft']:.0f}")
        if hc and not hc["infeasible"] and hc["thr"] <= base["thr"]:
            # only expect higher throughput when high_conc is NOT KV-capacity-saturated.
            # If offered concurrency exceeds the KV-cache max-batch, the system is
            # overloaded (requests queue) and throughput plateaus/degrades — expected.
            if hc["offered_concurrency"] <= hc["maxseq"]:
                add("WARN", f"{model}/high_conc", f"4x concurrency throughput {hc['thr']:.0f} not > base {base['thr']:.0f}")

    return findings


def main():
    cases = _cases()
    print(f"running {len(cases)} cases on {SYSTEM} in parallel...\n")
    with ProcessPoolExecutor() as ex:
        results = list(ex.map(run_case, cases))

    hdr = (f"{'case':22s} {'attn':4s} {'wGB':>5s} {'TTFT ms':>9s} {'TPOT ms':>8s} "
           f"{'thr t/s':>8s} {'MBU%':>5s} {'MFU%':>5s} {'maxseq':>7s} {'commf%':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(results, key=lambda x: x["label"]):
        print(f"{r['label']:22s} {r['attn']:4s} {r['weight_gb']:5.0f} {r['ttft']:9.0f} {r['tpot']:8.1f} "
              f"{r['thr']:8.0f} {r['mbu']*100:5.1f} {r['mfu']*100:5.1f} {r['maxseq']:7d} {r['diag_comm_frac']*100:7.0f}")

    print("\n=== sanity check ===")
    findings = sanity_checks(results)
    fails = [f for f in findings if f[0] == "FAIL"]
    warns = [f for f in findings if f[0] == "WARN"]
    if not findings:
        print("  no anomalies.")
    for sev, label, msg in fails + warns:
        print(f"  [{sev}] {label}: {msg}")
    print(f"\n  {len(fails)} FAIL, {len(warns)} WARN across {len(results)} cases")


if __name__ == "__main__":
    main()
