"""DeepSeek-V4 inference: chunked prefill + continuous batching (B200).

    PYTHONPATH=. python examples/infer_dsv4_chunked_cb.py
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
        get_simu_inference_config("dsv4_chunked_cb"),
    )
    infer.run().analysis()
    path = infer.simulate("tmp/dsv4_chunked_cb")
    print(f"trace written to {path}")


if __name__ == "__main__":
    main()
