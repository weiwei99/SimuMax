"""Attention FLOP-accounting corrections (from the cost-model audit).

- MLA non-absorb prefill must NOT re-bill the latent->per-head K/V up-projection that
  the projection GEMM already counts: a full prefill (q_len==kv_len) decompresses zero
  cached context.
- The MLA score Q@K must contract over (qk_head_dim + qk_pos_emb_head_dim), not omit
  the decoupled-RoPE dimension.
- The triangular 0.5 (causal) discount applies ONLY to dense uncapped prefill; sparse /
  capped / windowed attention (DSA cap, DSV4 window-only & CSA) attend to a fixed
  per-query key budget and must not be halved.
"""
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig
from simumax.inference.cost_kernel import InferenceCostKernel
from simumax.utils import get_simu_model_config, get_simu_system_config


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


def _k(system, model, **eng):
    m = ModelConfig.init_from_config_file(get_simu_model_config(model))
    mesh = MeshConfig(world_size=32, tp_size=8, ep_size=32 if (m.expert_num or 1) > 1 else 1,
                      weight_dtype="fp4" if model == "deepseekv4" else None)
    return InferenceCostKernel(m, mesh, EngineConfig(**eng), system)


def test_mla_full_prefill_no_decompress_double_count(system):
    """Full prefill (q_len==kv_len): the cached context is empty, so decompress is 0 and
    main_flops is exactly the score (no double-billed kv up-projection)."""
    k = _k(system, "glm5", model_sparse_attention=False)   # disable DSA cap so eff_kv==kv_len
    m = k.model
    n, L = 4, 2048
    g = k._attn_group(count=n, q_len=L, kv_len=L, is_decode=False)
    hn = m.head_num / k.tp
    qk = m.qk_head_dim or m.head_size
    rope = m.qk_pos_emb_head_dim or 0
    score = 0.5 * 2 * n * hn * L * L * ((qk + rope) + m.v_head_dim)   # causal 0.5, dense prefill
    assert g["main_flops"] == pytest.approx(score, rel=1e-9)         # decompress term == 0


def test_mla_chunked_prefill_decompress_only_cached(system):
    """Chunked prefill: decompress covers only (kv_len - q_len) cached positions."""
    k = _k(system, "glm5", model_sparse_attention=False)
    m = k.model
    n, q, kv = 2, 512, 4096
    g = k._attn_group(count=n, q_len=q, kv_len=kv, is_decode=False)
    hn = m.head_num / k.tp
    qk = m.qk_head_dim or m.head_size
    rope = m.qk_pos_emb_head_dim or 0
    ctx = kv - q
    decompress = 2 * n * ctx * m.kv_lora_rank * hn * (qk + m.v_head_dim)
    score = 0.5 * 2 * n * hn * q * kv * ((qk + rope) + m.v_head_dim)
    assert g["main_flops"] == pytest.approx(decompress + score, rel=1e-9)


def test_dsa_capped_prefill_not_halved(system):
    """DSA prefill with kv_len >> index_topk: main attention is capped (eff_kv=index_topk),
    so it must NOT take the 0.5 triangular discount (causal_main == 1.0)."""
    k = _k(system, "glm5", model_sparse_attention=True)
    m = k.model
    n, q, kv = 2, 1024, 65536          # kv >> index_topk
    g = k._attn_group(count=n, q_len=q, kv_len=kv, is_decode=False)
    assert g["eff_kv"] == m.dsa_index_topk          # capped
    hn = m.head_num / k.tp
    qk = m.qk_head_dim or m.head_size
    rope = m.qk_pos_emb_head_dim or 0
    eff = m.dsa_index_topk
    ctx = eff - q
    decompress = 2 * n * ctx * m.kv_lora_rank * hn * (qk + m.v_head_dim)
    score_full = 1.0 * 2 * n * hn * q * eff * ((qk + rope) + m.v_head_dim)   # NO 0.5
    assert g["main_flops"] == pytest.approx(decompress + score_full, rel=1e-9)


def test_dsv4_window_and_csa_prefill_not_halved(system):
    """DSV4 window-only (ratio 0) and CSA (ratio 4) attend to a fixed budget -> causal 1.0;
    HCA (ratio 128, dense over the compressed stream) keeps the 0.5 triangular discount."""
    k = _k(system, "deepseekv4")
    m = k.model
    n, q, kv = 2, 2048, 131072
    win = k._attn_v4_layer(n, q, kv, 0, is_decode=False)
    csa = k._attn_v4_layer(n, q, kv, 4, is_decode=False)
    hca = k._attn_v4_layer(n, q, kv, 128, is_decode=False)
    H = m.head_num / k.tp
    D = m.head_size
    assert win["main_flops"] == pytest.approx(1.0 * 2 * (2 * n * H * D * q * win["keys"]), rel=1e-9)
    assert csa["main_flops"] == pytest.approx(1.0 * 2 * (2 * n * H * D * q * csa["keys"]), rel=1e-9)
    assert hca["main_flops"] == pytest.approx(0.5 * 2 * (2 * n * H * D * q * hca["keys"]), rel=1e-9)


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
