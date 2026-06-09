"""DSA (sparse attention) + MLA absorb/non-absorb cost modeling.

DSA (DeepSeek-V3.2 / GLM-5): a lightning indexer scores all past tokens (cheap,
fp8) and selects top-`index_topk`; the main MLA attention attends only to those.
So main attention compute + KV-IO are capped at index_topk, plus an indexer term
that grows with full context, plus a small indexer key cache.

MLA absorb vs non-absorb:
- non-absorb (prefill): decompress latent -> full per-head K/V, dense attention
  (head_size contraction); materializes per-head K/V (large IO).
- absorb (decode): attend in latent space (kv_lora_rank contraction), read only
  the compressed latent (small IO), no decompression.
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


def _kernel(model_name, system, **eng):
    m = ModelConfig.init_from_config_file(get_simu_model_config(model_name))
    mesh = MeshConfig(world_size=32, tp_size=8, ep_size=32, dtype="bf16")
    return InferenceCostKernel(m, mesh, EngineConfig(**eng), system), m


# --------------------------------------------------------------------------- #
# DSA model-config surface                                                     #
# --------------------------------------------------------------------------- #
def test_is_dsa_property():
    # GLM-5 uses V3.2-style DSA; DeepSeek-V4 uses the different hybrid (is_dsv4, not is_dsa).
    glm5 = ModelConfig.init_from_config_file(get_simu_model_config("glm5"))
    dsv4 = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv4"))
    v3 = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv3"))
    assert glm5.is_dsa and not v3.is_dsa
    assert not dsv4.is_dsa and dsv4.is_dsv4
    assert glm5.dsa_index_topk == 2048
    assert glm5.dsa_index_n_heads == 32 and glm5.dsa_index_head_dim == 128


def test_kv_footprint_includes_indexer_for_dsa():
    glm5 = ModelConfig.init_from_config_file(get_simu_model_config("glm5"))
    v3 = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv3"))
    latent = (glm5.kv_lora_rank + glm5.qk_pos_emb_head_dim) * glm5.layer_num * 2
    indexer = glm5.dsa_index_head_dim * glm5.layer_num * 1  # fp8 index keys
    assert glm5.kv_cache_bytes_per_token(tp_size=8, kv_cache_dtype="bf16") == latent + indexer
    # non-DSA MLA has no indexer term
    latent_v3 = (v3.kv_lora_rank + v3.qk_pos_emb_head_dim) * v3.layer_num * 2
    assert v3.kv_cache_bytes_per_token(tp_size=8, kv_cache_dtype="bf16") == latent_v3


# --------------------------------------------------------------------------- #
# DSA cost-kernel behavior (_attn_group)                                       #
# --------------------------------------------------------------------------- #
def test_dsa_caps_main_attention_at_index_topk(system):
    k, m = _kernel("glm5", system)
    topk = m.dsa_index_topk
    g_short = k._attn_group(count=1, q_len=1, kv_len=topk, is_decode=True)
    g_long = k._attn_group(count=1, q_len=1, kv_len=8 * topk, is_decode=True)
    # main attention is capped: effective kv and main flops/IO do not grow past topk
    assert g_short["eff_kv"] == topk and g_long["eff_kv"] == topk
    assert g_long["main_flops"] == pytest.approx(g_short["main_flops"], rel=1e-9)
    assert g_long["main_kv_read"] == pytest.approx(g_short["main_kv_read"], rel=1e-9)


def test_dsa_indexer_scales_with_full_context(system):
    k, m = _kernel("glm5", system)
    topk = m.dsa_index_topk
    g1 = k._attn_group(count=1, q_len=1, kv_len=4 * topk, is_decode=True)
    g2 = k._attn_group(count=1, q_len=1, kv_len=8 * topk, is_decode=True)
    # indexer scores ALL tokens -> doubles when context doubles
    assert g1["indexer_flops"] > 0
    assert g2["indexer_flops"] == pytest.approx(2 * g1["indexer_flops"], rel=1e-9)
    assert g2["indexer_read"] == pytest.approx(2 * g1["indexer_read"], rel=1e-9)


def test_dsa_disabled_falls_back_to_dense(system):
    on, m = _kernel("glm5", system, model_sparse_attention=True)
    off, _ = _kernel("glm5", system, model_sparse_attention=False)
    kv = 8 * m.dsa_index_topk
    g_on = on._attn_group(count=1, q_len=1, kv_len=kv, is_decode=True)
    g_off = off._attn_group(count=1, q_len=1, kv_len=kv, is_decode=True)
    assert g_on["eff_kv"] == m.dsa_index_topk          # capped
    assert g_off["eff_kv"] == kv                       # dense, full context
    assert g_off["indexer_flops"] == 0                 # no indexer when disabled
    assert g_off["main_flops"] > g_on["main_flops"]    # dense attends to far more


# --------------------------------------------------------------------------- #
# MLA absorb vs non-absorb                                                     #
# --------------------------------------------------------------------------- #
def test_mla_absorb_decode_reads_only_latent(system):
    # use a non-DSA MLA model so the cap doesn't mask the comparison
    k, m = _kernel("deepseekv3", system)
    kv = 4096
    dec = k._attn_group(count=1, q_len=1, kv_len=kv, is_decode=True)   # absorb
    pre = k._attn_group(count=1, q_len=1, kv_len=kv, is_decode=False)  # non-absorb
    assert dec["absorb"] is True and pre["absorb"] is False
    latent = (m.kv_lora_rank + m.qk_pos_emb_head_dim)
    # absorb reads only the compressed latent per token
    assert dec["main_kv_read"] == pytest.approx(kv * latent * 2, rel=1e-9)
    # non-absorb materializes full per-head K/V -> much larger IO
    assert pre["main_kv_read"] > 5 * dec["main_kv_read"]


def test_mla_decode_prefers_absorb(system):
    # at decode (q=1, large kv), absorb is far cheaper than doing non-absorb
    k, m = _kernel("deepseekv3", system)
    kv = 8192
    absorb = k._attn_group(count=1, q_len=1, kv_len=kv, is_decode=True)
    nonabsorb = k._attn_group(count=1, q_len=1, kv_len=kv, is_decode=False)
    # non-absorb decode must decompress the whole context -> much more compute
    assert nonabsorb["main_flops"] > 5 * absorb["main_flops"]


def test_mha_path_unaffected(system):
    # dense GQA model: no absorb/latent, no indexer; KV read uses kv_head_num
    k, m = _kernel("qwen3-32b", system, model_sparse_attention=True)
    g = k._attn_group(count=1, q_len=1, kv_len=4096, is_decode=True)
    assert g["absorb"] is False and g["indexer_flops"] == 0
    kv_heads = m.kv_head_num / 8
    assert g["main_kv_read"] == pytest.approx(4096 * 2 * kv_heads * m.head_size * 2, rel=1e-9)


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
