"""DeepSeek-V4 inference: MTP / speculative decoding (B200).

Compares against the no-MTP baseline to show the effective-TPOT speedup.

    PYTHONPATH=. python examples/infer_dsv4_mtp.py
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

    print(">> with MTP (draft_depth=1, acceptance=0.8)")
    InferLLM().configure(model, system, get_simu_inference_config("dsv4_mtp")).run().analysis()

    print("\n>> baseline (MTP off)")
    cfg = InferenceConfig.init_from_config_file(get_simu_inference_config("dsv4_mtp"))
    cfg.engine.enable_mtp = False
    cfg.name = "dsv4_no_mtp"
    InferLLM().configure(model, system, cfg).run().analysis()


if __name__ == "__main__":
    main()
