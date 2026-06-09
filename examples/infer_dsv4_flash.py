"""DeepSeek-V4-Flash inference: hybrid CSA/HCA attention on a single 8-GPU node.

V4-Flash (284B total / 13B active, FP4 experts) fits one B200 node and serves
1M-context with the same hybrid attention as V4-Pro (just smaller dims and
index_topk=512).

    PYTHONPATH=. python examples/infer_dsv4_flash.py
"""
from simumax.inference import InferLLM
from simumax.utils import (
    get_simu_model_config,
    get_simu_system_config,
    get_simu_inference_config,
)


def main():
    infer = InferLLM().configure(
        get_simu_model_config("deepseekv4-flash"),
        get_simu_system_config("b200_bf16_ceperm"),
        get_simu_inference_config("dsv4_flash_chunked_cb"),
    )
    infer.run().analysis()
    path = infer.simulate("tmp/dsv4_flash")
    print(f"trace written to {path}")


if __name__ == "__main__":
    main()
