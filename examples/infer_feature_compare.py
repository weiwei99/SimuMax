"""Compare inference-engine features for DeepSeek-V4 / GLM-5.

Runs the same workload under different engine-feature configs and prints one
table of TTFT / TPOT / throughput / goodput / MBU / max-batch, so you can see
how chunked-prefill+continuous-batching, MTP/speculative decoding, FP8 weights+KV
and prefill/decode disaggregation move the numbers.

    PYTHONPATH=. python examples/infer_feature_compare.py

Note: absolute decode latency depends on per-shape efficiency / comm-latency
calibration (see docs/inference.md). The *relative* feature deltas are the point.
"""
from simumax.inference import InferLLM, InferenceConfig
from simumax.utils import (
    get_simu_model_config,
    get_simu_system_config,
    get_simu_inference_config,
)

# (label, model, system, inference-config, workload overrides)
CASES = [
    ("DSv4 chunked+CB", "deepseekv4", "b200_bf16_ceperm", "dsv4_chunked_cb", {}),
    ("DSv4 + MTP",      "deepseekv4", "b200_bf16_ceperm", "dsv4_mtp", {}),
    ("DSv4 + FP8 KV",   "deepseekv4", "b200_bf16_ceperm", "dsv4_fp8_kv", {}),
    ("DSv4 PD-disagg",  "deepseekv4", "b200_bf16_ceperm", "dsv4_pd_disagg", {}),
    ("DSv4-Flash 1node", "deepseekv4-flash", "b200_bf16_ceperm", "dsv4_flash_chunked_cb", {}),
    ("GLM-5 chunked+CB", "glm5",      "b200_bf16_ceperm", "glm5_chunked_cb", {}),
]


def run_case(model, system, infer, overrides):
    cfg = InferenceConfig.init_from_config_file(get_simu_inference_config(infer))
    # keep the demo quick
    cfg.workload.num_requests = min(cfg.workload.num_requests, 32)
    for k, v in overrides.items():
        setattr(cfg.workload, k, v)
    infer_llm = InferLLM().configure(
        get_simu_model_config(model), get_simu_system_config(system), cfg
    )
    return infer_llm.run().analysis(console_log=False)


def main():
    header = (
        f"{'feature':18s} {'TTFT ms':>9s} {'TPOT ms':>9s} {'thr tok/s':>10s} "
        f"{'good tok/s':>11s} {'MBU%':>6s} {'MFU%':>6s} {'maxseq':>7s}"
    )
    print(header)
    print("-" * len(header))
    for label, model, system, infer, ov in CASES:
        m = run_case(model, system, infer, ov)
        pd = " (PD)" if m.get("pd_disaggregation") else ""
        print(
            f"{label:18s} {m['ttft_ms']['mean']:9.1f} {m['tpot_ms']['mean']:9.2f} "
            f"{m['throughput_tokens_per_s']:10.0f} {m['goodput_tokens_per_s']:11.0f} "
            f"{m['mbu']*100:6.1f} {m['mfu']*100:6.1f} {m['max_concurrent_seqs']:7d}{pd}"
        )


if __name__ == "__main__":
    main()
