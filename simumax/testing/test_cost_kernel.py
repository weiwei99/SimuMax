"""Phase 2c tests: InferenceCostKernel structural + relative behavior.

Absolute times depend on per-shape efficiency / comm-latency calibration (see
the decode-efficiency note in docs/inference.md), so these assert robust
*relative* and *structural* properties rather than exact numbers.
"""
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig, InferenceConfig
from simumax.inference.cost_kernel import InferenceCostKernel, IterationBatch
from simumax.utils import (
    get_simu_model_config,
    get_simu_system_config,
    get_simu_inference_config,
)


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("a100_pcie"))


@pytest.fixture(scope="module")
def dsv4():
    # MLA+MoE model for general kernel mechanics (deepseekv4 is now the V4 hybrid,
    # covered separately in test_dsv4_hybrid.py).
    return ModelConfig.init_from_config_file(get_simu_model_config("deepseekv3"))


def _kernel(model, system, **eng):
    mesh = MeshConfig(world_size=32, tp_size=8, ep_size=32, dtype="bf16",
                      weight_dtype=eng.get("weight_dtype", "bf16"))
    engine = EngineConfig(**eng)
    return InferenceCostKernel(model, mesh, engine, system)


def test_empty_batch_is_zero(dsv4, system):
    k = _kernel(dsv4, system)
    assert k.iteration_cost(IterationBatch()).total_ms == 0.0


def test_weights_finite_and_fit(dsv4, system):
    k = _kernel(dsv4, system)
    w = k.model_info["weight_bytes_per_device"]
    assert w > 0
    hbm = system.accelerator.mem_gbs * 1e9
    assert w < hbm  # 32-way EP brings DSv4 within one device's HBM


def test_prefill_attn_scales_with_context(dsv4, system):
    k = _kernel(dsv4, system)
    # Use long contexts so the kv-length-dependent work dominates the per-layer
    # HBM latency floor (short contexts are latency-bound, not length-bound).
    a1 = k.iteration_cost(IterationBatch(prefill_groups=[(2048, 8192)])).attn_ms
    a2 = k.iteration_cost(IterationBatch(prefill_groups=[(2048, 32768)])).attn_ms
    # attention work ~ q_len * kv_len; 4x kv_len -> clearly more attention time
    assert a2 > 2.0 * a1


def test_decode_q_len_one_is_cheaper_than_prefill(dsv4, system):
    k = _kernel(dsv4, system)
    pre = k.iteration_cost(IterationBatch(prefill_groups=[(4096, 4096)])).attn_ms
    dec = k.iteration_cost(IterationBatch(decode_kv_lens=[4096], decode_q_len=1)).attn_ms
    assert dec < pre  # single-token query is far cheaper than full-sequence prefill


def test_fp8_weight_halves_moe_read(dsv4, system):
    bf16 = _kernel(dsv4, system, weight_dtype="bf16")
    fp8 = _kernel(dsv4, system, weight_dtype="fp8")
    assert fp8.model_info["weight_bytes_per_device"] == pytest.approx(
        0.5 * bf16.model_info["weight_bytes_per_device"], rel=1e-9
    )
    batch = IterationBatch(decode_kv_lens=[4096] * 32, decode_q_len=1)
    # MoE expert read is weight-bound in decode -> fp8 halves it
    assert fp8.iteration_cost(batch).moe_gemm_ms < 0.6 * bf16.iteration_cost(batch).moe_gemm_ms


def test_fp8_kv_halves_kv_read(system):
    # deepseekv3 is MLA without DSA -> KV read is pure latent, so fp8 halves it cleanly
    # (a DSA model's indexer key is always fp8, so the total wouldn't halve exactly).
    v3 = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv3"))
    bf16 = _kernel(v3, system, kv_cache_dtype="bf16")
    fp8 = _kernel(v3, system, kv_cache_dtype="fp8")
    assert fp8.model_info["kv_bytes_per_token"] == pytest.approx(
        0.5 * bf16.model_info["kv_bytes_per_token"], rel=1e-9
    )
    batch = IterationBatch(decode_kv_lens=[8192] * 16, decode_q_len=1)
    assert fp8.iteration_cost(batch).kv_read_bytes == pytest.approx(
        0.5 * bf16.iteration_cost(batch).kv_read_bytes, rel=1e-9
    )


def test_mla_kv_smaller_than_gqa():
    mla = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv3"))
    # MLA caches a small latent; per-token KV is far below a dense MHA equivalent
    mla_kv = mla.kv_cache_bytes_per_token(tp_size=8, kv_cache_dtype="bf16")
    # a hypothetical full-MHA DSv4 would cache 2*head_num*head_size per layer
    mha_equiv = 2 * mla.head_num * mla.head_size * mla.layer_num * 2
    assert mla_kv < 0.2 * mha_equiv


def test_decode_throughput_scales_with_batch(dsv4, system):
    """Per-iteration time grows sublinearly with batch (weight/comm amortized)."""
    k = _kernel(dsv4, system)
    t1 = k.iteration_cost(IterationBatch(decode_kv_lens=[4096] * 1, decode_q_len=1)).total_ms
    t64 = k.iteration_cost(IterationBatch(decode_kv_lens=[4096] * 64, decode_q_len=1)).total_ms
    # 64x the sequences must cost far less than 64x the time (amortized weights)
    assert t64 < 8 * t1


def test_templates_build_kernel():
    system = SystemConfig.init_from_config_file(get_simu_system_config("a100_pcie"))
    for model_name, infer_name in [
        ("deepseekv4", "dsv4_chunked_cb"),
        ("deepseekv4", "dsv4_fp8_kv"),
        ("glm5", "glm5_chunked_cb"),
    ]:
        model = ModelConfig.init_from_config_file(get_simu_model_config(model_name))
        cfg = InferenceConfig.init_from_config_file(get_simu_inference_config(infer_name))
        k = InferenceCostKernel(model, cfg.mesh, cfg.engine, system)
        bd = k.iteration_cost(IterationBatch(decode_kv_lens=[2048] * 8, decode_q_len=1))
        assert bd.total_ms > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
