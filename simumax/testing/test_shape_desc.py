"""Inference cost kernel constructs proper shape_desc so the system's measured
per-shape efficiency tables (accurate_efficient_factor) are actually consulted —
prefill can hit existing entries, and decode keys are well-formed so
decode_efficiency_overrides / future measured decode tables can target them.
"""
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig
from simumax.inference.cost_kernel import InferenceCostKernel, IterationBatch
from simumax.utils import get_simu_model_config, get_simu_system_config


@pytest.fixture(scope="module")
def b200():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


def _kernel(model, system, tp=1, ep=1, **eng):
    m = ModelConfig.init_from_config_file(get_simu_model_config(model))
    mesh = MeshConfig(world_size=8, tp_size=tp, ep_size=ep, dtype="bf16")
    return InferenceCostKernel(m, mesh, EngineConfig(**eng), system), m


def test_sdp_shape_desc_matches_table_format(b200):
    # qwen3-32b at tp=1 has head_num=64, kv_head_num=8, head_size=128 -> a real b200 entry
    k, m = _kernel("qwen3-32b", b200, tp=1)
    key = k._sdp_shape(batch=1, seq_len=4096)
    table = b200.accelerator.op["sdp_fwd"].accurate_efficient_factor
    assert key in table, f"{key!r} not a table key"
    assert table[key] == pytest.approx(0.8715233665672911, rel=1e-9)


def test_prefill_attention_hits_measured_sdp_table(b200):
    b200.reset_record_info()
    k, m = _kernel("qwen3-32b", b200, tp=1)
    k.iteration_cost(IterationBatch(prefill_groups=[(4096, 4096)], num_output_positions=1))
    # the sdp_fwd measured factor must have been consulted (hit recorded), not the scalar fallback
    assert "sdp_fwd" in b200.hit_efficiency
    assert any("seq_len=4096" in key and "head_num=64" in key for key in b200.hit_efficiency["sdp_fwd"])


def test_gemm_calls_pass_wellformed_shape_desc(b200):
    b200.reset_record_info()
    k, m = _kernel("qwen3-32b", b200, tp=1)
    k.iteration_cost(IterationBatch(decode_kv_lens=[2048] * 8, decode_q_len=1, num_output_positions=8))
    # matmul GEMM keys must now be well-formed (contain m=/k=/n=), not empty "shape="
    miss = b200.miss_efficiency.get("matmul", {})
    assert miss, "no matmul shape recorded"
    assert all(("m=" in key and "k=" in key and "n=" in key) for key in miss), list(miss)[:3]


def test_efficiency_override_by_kernel_key(b200):
    # the sdp key the kernel emits can be targeted by efficiency_overrides. Use a
    # compute-bound prefill so the (compute) override is observable in the roofline
    # (decode is memory-bound, so a compute-eff override there is correctly hidden).
    k0, m = _kernel("qwen3-32b", b200, tp=1)
    key = k0._sdp_shape(batch=1, seq_len=4096)
    base = k0.iteration_cost(IterationBatch(prefill_groups=[(4096, 4096)])).attn_ms
    over = _kernel("qwen3-32b", b200, tp=1, decode_efficiency_overrides={key: 0.05})[0]
    tuned = over.iteration_cost(IterationBatch(prefill_groups=[(4096, 4096)])).attn_ms
    # eff 0.05 (vs measured 0.87) makes the compute-bound prefill attention much slower
    assert tuned > 1.5 * base


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
