"""DeepSeek-V4 inference: prefill/decode (PD) disaggregation (B200).

Separate prefill and decode pools decouple TTFT from TPOT; a KV-transfer cost is
added to TTFT. Uses a Poisson arrival workload.

    PYTHONPATH=. python examples/infer_dsv4_pd_disagg.py
"""
from simumax.inference import InferLLM
from simumax.utils import (
    get_simu_model_config,
    get_simu_system_config,
    get_simu_inference_config,
)


def main():
    infer = InferLLM().configure(
        get_simu_model_config("deepseekv4"),
        get_simu_system_config("b200_bf16_ceperm"),
        get_simu_inference_config("dsv4_pd_disagg"),
    )
    infer.run().analysis()
    path = infer.simulate("tmp/dsv4_pd_disagg")
    print(f"decode-pool trace written to {path}")


if __name__ == "__main__":
    main()
