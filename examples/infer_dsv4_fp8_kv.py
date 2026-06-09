"""DeepSeek-V4 inference: FP8 weights + FP8 KV cache (B200).

FP8 weights cut the memory-bound decode time; FP8 KV halves KV bytes/token,
raising max concurrent sequences under the HBM budget.

    PYTHONPATH=. python examples/infer_dsv4_fp8_kv.py
"""
from simumax.inference import InferLLM, InferenceConfig
from simumax.utils import (
    get_simu_model_config,
    get_simu_system_config,
    get_simu_inference_config,
)


def main():
    model = get_simu_model_config("deepseekv4")
    system = get_simu_system_config("b200_bf16_ceperm")

    print(">> FP8 weights + FP8 KV")
    InferLLM().configure(model, system, get_simu_inference_config("dsv4_fp8_kv")).run().analysis()

    print("\n>> bf16 weights + bf16 KV (same workload)")
    cfg = InferenceConfig.init_from_config_file(get_simu_inference_config("dsv4_fp8_kv"))
    cfg.mesh.weight_dtype = "bf16"
    cfg.engine.weight_dtype = "bf16"
    cfg.engine.kv_cache_dtype = "bf16"
    cfg.name = "dsv4_bf16"
    InferLLM().configure(model, system, cfg).run().analysis()


if __name__ == "__main__":
    main()
