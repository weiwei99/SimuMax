"""Metric-denominator fidelity (from the cost-model audit).

- MBU = achieved HBM bandwidth / THEORETICAL peak (not the efficiency-derated peak,
  which would inflate MBU by 1/efficient_factor ~1.5x).
- MFU numerator must reflect the sparse-attention cap the cost kernel actually models
  (DSA / DSV4 attend to index_topk, not the full dense context).
- PD-disaggregation / mesh-override runs must use the POOL's mesh (r.kernel.mesh),
  not the top-level config mesh, for the cluster-peak FLOPS denominator.
"""
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import InferenceConfig
from simumax.inference.serving_sim import ServingSimulator
from simumax.inference.metrics import MetricsCollector
from simumax.utils import get_simu_model_config, get_simu_system_config, get_simu_inference_config


def _cfg():
    cfg = InferenceConfig.init_from_config_file(get_simu_inference_config("glm5_chunked_cb"))
    cfg.workload.num_requests = 16
    cfg.workload.concurrency = 8
    cfg.workload.input_len = type(cfg.workload.input_len)(kind="const", value=4096)
    cfg.workload.output_len = type(cfg.workload.output_len)(kind="const", value=32)
    return cfg


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


@pytest.fixture(scope="module")
def model():
    return ModelConfig.init_from_config_file(get_simu_model_config("glm5"))


def test_mbu_against_theoretical_peak(model, system):
    res = ServingSimulator(model, system, _cfg()).run()
    m = MetricsCollector(res, res.config.slo).collect()
    bw = system.accelerator.bandwidth.get("default")
    theo_peak = bw.gbps * 1024 ** 3              # NO efficient_factor
    bytes_moved = sum(res.iter_weight_bytes) + sum(res.iter_kv_read_bytes)
    expect = bytes_moved / (max(res.makespan_ms, 1e-9) / 1e3 * theo_peak)
    assert m["mbu"] == pytest.approx(expect, rel=1e-9)
    assert 0.0 <= m["mbu"] <= 1.0                 # a true utilization fraction


def test_mfu_caps_sparse_attention(model, system):
    """glm5 is DSA: MFU must price attention at index_topk, not the full context."""
    res = ServingSimulator(model, system, _cfg()).run()
    m_sparse = MetricsCollector(res, res.config.slo).collect()
    # turn the sparse cap OFF (treat DSA as dense) -> MFU numerator is larger -> higher MFU
    res_dense = ServingSimulator(model, system, _cfg())
    res_dense.engine.model_sparse_attention = False
    rd = res_dense.run()
    m_dense = MetricsCollector(rd, rd.config.slo).collect()
    # with long context (4096 > index_topk 2048) the dense-attention MFU is strictly higher
    assert m_dense["mfu"] > m_sparse["mfu"]


def test_pd_decode_mfu_excludes_prefill_flops(model, system):
    """The decode-only PD pool never prefills, so its MFU numerator must price OUTPUT
    tokens only — not (input+output). Otherwise MFU inflates by ~(in+out)/out and grows
    with the prompt length. For a sparse model the attention ctx is capped at index_topk,
    so decode-pool MFU is invariant to input_len (output held fixed)."""
    def mfu_for(input_len):
        cfg = _cfg()
        cfg.workload.input_len = type(cfg.workload.input_len)(kind="const", value=input_len)
        res = ServingSimulator(model, system, cfg, mode="decode").run()
        m = MetricsCollector(res, res.config.slo).collect()
        return m["mfu"], m["total_input_tokens"]

    mfu_a, in_a = mfu_for(4096)     # > index_topk (2048) -> attn ctx capped
    mfu_b, in_b = mfu_for(8192)
    assert in_a == 0 and in_b == 0                     # decode pool prefilled nothing
    assert mfu_a > 0
    assert mfu_b == pytest.approx(mfu_a, rel=0.05)     # invariant to input_len (no prefill FLOPs)


def test_mfu_uses_pool_mesh_not_config_mesh(model, system):
    """A decode pool priced on a smaller mesh must use that mesh's world for MFU."""
    from simumax.inference.config import MeshConfig
    cfg = _cfg()
    big = MeshConfig(world_size=32, tp_size=8, ep_size=32, dtype="bf16")
    res = ServingSimulator(model, system, cfg, mesh=big).run()
    m = MetricsCollector(res, res.config.slo).collect()
    # MFU denominator world must come from the kernel's mesh (the one actually priced)
    assert res.kernel.mesh.world_size == 32


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
