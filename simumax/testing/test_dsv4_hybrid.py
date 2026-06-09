"""DeepSeek-V4 hybrid attention (CSA + HCA + sliding window) cost modeling.

DeepSeek-V4 (DeepseekV4ForCausalLM) replaces V3.2's top-k-of-raw-tokens DSA with a
per-layer **hybrid**: a single compressed MQA KV head (head_dim=512, kv_heads=1)
where each layer's `compress_ratios[layer]` selects:
  - ratio 0   -> sliding-window only (attend last `sliding_window` tokens)
  - ratio 4   -> CSA: gated-pool every 4 tokens, lightning indexer selects
                 top-`index_topk` compressed entries, + sliding window
  - ratio 128 -> HCA: gated-pool every 128 tokens, dense attention over them
                 + sliding window
"""
import math
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig
from simumax.inference.cost_kernel import InferenceCostKernel
from simumax.utils import get_simu_model_config, get_simu_system_config


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


def _v4_kernel(system):
    m = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv4"))
    mesh = MeshConfig(world_size=32, tp_size=8, ep_size=32, dtype="bf16")
    return InferenceCostKernel(m, mesh, EngineConfig(), system), m


# --------------------------------------------------------------------------- #
# config surface                                                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,topk,layers", [
    ("deepseekv4", 1024, 61),         # V4-Pro
    ("deepseekv4-flash", 512, 43),    # V4-Flash
])
def test_dsv4_config_and_accessors(name, topk, layers):
    m = ModelConfig.init_from_config_file(get_simu_model_config(name))
    assert m.attention_type == "deepseek_v4"
    assert m.is_dsv4 and not m.is_dsa   # V4 hybrid, not V3.2 DSA
    assert m.kv_head_num == 1 and m.head_size == 512
    assert m.dsv4_sliding_window == 128
    assert m.dsv4_index_topk == topk
    assert m.o_lora_rank == 1024
    ratios = m.dsv4_compress_ratios
    assert len(ratios) == m.layer_num == layers
    assert 4 in ratios and 128 in ratios   # both CSA and HCA layers present
    # KV footprint follows the per-layer compressed formula
    D, idx = m.head_size, m.dsv4_index_head_dim
    exp = sum((D / r * 2 + (idx / r if r == 4 else 0)) for r in ratios if r)
    assert m.kv_cache_bytes_per_token(tp_size=8, kv_cache_dtype="bf16") == pytest.approx(exp, rel=1e-9)


# --------------------------------------------------------------------------- #
# KV footprint: per-layer compressed -> ~10% of a dense-equivalent            #
# --------------------------------------------------------------------------- #
def test_dsv4_kv_footprint_is_per_layer_compressed():
    m = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv4"))
    D, idx, elem = m.head_size, m.dsv4_index_head_dim, 2
    expected = 0.0
    for R in m.dsv4_compress_ratios:
        if R == 0:
            continue                       # window-only: constant, ~0 per token
        expected += D / R * elem
        if R == 4:
            expected += idx / R * 1        # fp8 indexer keys for CSA
    assert m.kv_cache_bytes_per_token(tp_size=8, kv_cache_dtype="bf16") == pytest.approx(expected, rel=1e-9)
    # far below a dense single-head (uncompressed) equivalent
    dense_equiv = D * m.layer_num * elem
    assert m.kv_cache_bytes_per_token(tp_size=8, kv_cache_dtype="bf16") < 0.15 * dense_equiv


# --------------------------------------------------------------------------- #
# per-layer attention modes                                                   #
# --------------------------------------------------------------------------- #
def test_dsv4_window_layer_is_constant(system):
    k, m = _v4_kernel(system)
    win = m.dsv4_sliding_window
    g_short = k._attn_v4_layer(count=1, q_len=1, kv_len=4096, compress_ratio=0, is_decode=True)
    g_long = k._attn_v4_layer(count=1, q_len=1, kv_len=131072, compress_ratio=0, is_decode=True)
    assert g_short["keys"] == win and g_long["keys"] == win   # window only, constant
    assert g_long["indexer_flops"] == 0


def test_dsv4_csa_caps_hca_grows(system):
    k, m = _v4_kernel(system)
    win, topk = m.dsv4_sliding_window, m.dsv4_index_topk
    kv = 256 * 1024  # 256k context
    csa = k._attn_v4_layer(count=1, q_len=1, kv_len=kv, compress_ratio=4, is_decode=True)
    hca = k._attn_v4_layer(count=1, q_len=1, kv_len=kv, compress_ratio=128, is_decode=True)
    # CSA: window + min(index_topk, kv/4); capped at window+topk for long context
    assert csa["keys"] == win + min(topk, kv // 4) == win + topk
    assert csa["indexer_flops"] > 0                      # indexer scores compressed entries
    # HCA: window + kv/128 (dense over compressed), no indexer
    assert hca["keys"] == win + kv // 128
    assert hca["indexer_flops"] == 0


def test_dsv4_csa_indexer_scores_compressed_not_raw(system):
    k, m = _v4_kernel(system)
    # indexer flops scale with the COMPRESSED length (kv/4), so doubling context doubles it
    g1 = k._attn_v4_layer(count=1, q_len=1, kv_len=64 * 1024, compress_ratio=4, is_decode=True)
    g2 = k._attn_v4_layer(count=1, q_len=1, kv_len=128 * 1024, compress_ratio=4, is_decode=True)
    assert g2["indexer_flops"] == pytest.approx(2 * g1["indexer_flops"], rel=1e-9)


# --------------------------------------------------------------------------- #
# end-to-end: V4 attention far cheaper than V3.2 MLA at long context          #
# --------------------------------------------------------------------------- #
def test_dsv4_attention_cheaper_than_mla_long_context(system):
    from simumax.inference.cost_kernel import IterationBatch
    v4, _ = _v4_kernel(system)
    mla_m = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv3"))
    mesh = MeshConfig(world_size=32, tp_size=8, ep_size=32, dtype="bf16")
    mla = InferenceCostKernel(mla_m, mesh, EngineConfig(), system)
    batch = IterationBatch(decode_kv_lens=[262144] * 4, decode_q_len=1, num_output_positions=4)
    v4_attn = v4.iteration_cost(batch).attn_ms
    mla_attn = mla.iteration_cost(batch).attn_ms
    assert v4_attn < mla_attn   # hybrid compression wins at 256k context


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
