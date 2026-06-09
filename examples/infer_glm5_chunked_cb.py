"""GLM-5 inference: chunked prefill + continuous batching (A100).

    PYTHONPATH=. python examples/infer_glm5_chunked_cb.py
"""
from simumax.inference import InferLLM
from simumax.utils import (
    get_simu_model_config,
    get_simu_system_config,
    get_simu_inference_config,
)


def main():
    infer = InferLLM().configure(
        get_simu_model_config("glm5"),
        get_simu_system_config("b200_bf16_ceperm"),
        get_simu_inference_config("glm5_chunked_cb"),
    )
    infer.run().analysis()
    path = infer.simulate("tmp/glm5_chunked_cb")
    print(f"trace written to {path}")


if __name__ == "__main__":
    main()
