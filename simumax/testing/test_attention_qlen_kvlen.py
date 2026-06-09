"""Back-compat + decode-generalization tests for the attention cost kernel.

Phase 2a of the inference extension generalizes CoreAttention / MLACoreAttention
from the training assumption ``q_len == kv_len == seq_len`` to an arbitrary
``(q_len, kv_len)`` pair, threaded as optional attributes on the input
``TensorSize`` and read with training-identical defaults via
``CoreAttention._infer_attn_meta``.

These tests lock two properties:
  1. **Back-compat:** with no annotations the generalized FLOPs/mem match the
     original closed-form (``seq_len * seq_len``) exactly — the training path is
     byte-identical.
  2. **Decode:** with ``q_len=1, kv_len=context`` the attention FLOPs collapse by
     a factor ``1/context`` (memory-bound decode), and the KV-cache read scales
     with ``kv_len`` and the (possibly quantized) ``kv_cache_elem_size``.
"""
import os

import pytest

from simumax.core.config import StrategyConfig, SystemConfig
from simumax.core.base_struct import InputOutputInfo
from simumax.core.tensor import TensorSize
from simumax.core.transformer.dense_module import CoreAttention, MLACoreAttention
from simumax.utils import get_simu_strategy_config, get_simu_system_config


@pytest.fixture(scope="module")
def cfgs():
    strategy = StrategyConfig.init_from_config_file(
        get_simu_strategy_config("tp1_pp2_dp4_mbs1")
    )
    system = SystemConfig.init_from_config_file(get_simu_system_config("a100_pcie"))
    return strategy, system


def _make_core(strategy, system, head_num=32, kv_head_num=32, head_size=128):
    attn = CoreAttention(
        head_size=head_size,
        head_num=head_num,
        kv_head_num=kv_head_num,
        use_math_sdp=False,
        use_flash_sdp=True,
        has_cached_inputs=False,
        enable_recompute=False,
        strategy=strategy,
        system=system,
    )
    return attn


def _make_mla(strategy, system, head_num=128, kv_head_num=128, head_size=192, v_head_dim=128):
    attn = MLACoreAttention(
        head_size=head_size,
        head_num=head_num,
        kv_head_num=kv_head_num,
        use_math_sdp=False,
        use_flash_sdp=True,
        has_cached_inputs=False,
        enable_recompute=False,
        strategy=strategy,
        system=system,
        v_head_dim=v_head_dim,
    )
    return attn


def _set_input(attn, batch, seq, hidden, **attrs):
    t = TensorSize(shape=(batch, seq, hidden))
    for k, v in attrs.items():
        setattr(t, k, v)
    attn.input_info = InputOutputInfo(tensors=[t])
    return attn


def _fwd_cost(attn):
    attn._comp_leaf_flops_info()
    attn._comp_leaf_mem_accessed_info()
    return attn._compute_info.fwd_flops, attn._compute_info.fwd_accessed_mem


# --------------------------------------------------------------------------- #
# 1. Back-compat: generalized formula == original closed form (q_len==kv_len)  #
# --------------------------------------------------------------------------- #
def test_core_attention_backcompat(cfgs):
    strategy, system = cfgs
    b, s, head_num, head_size = 2, 4096, 32, 128
    hidden = head_num * head_size
    attn = _make_core(strategy, system, head_num=head_num, head_size=head_size)
    _set_input(attn, b, s, hidden)
    flops, mem = _fwd_cost(attn)

    sparse = strategy.attention_sparse_ratio
    esize = attn.element_size
    # original: fwd = 2 * (2*b*hn*hs*s*s) * (1-sparse)
    exp_flops = 4 * b * head_num * head_size * s * s * (1 - sparse)
    # original flash fwd mem: (q + k + v + out + lse) * esize, all at seq_len
    q = k = v = b * head_num * s * head_size
    out = b * s * head_num * head_size
    lse = b * head_num * s
    exp_mem = (q + k + v + out + lse) * esize
    assert flops == pytest.approx(exp_flops, rel=1e-12)
    assert mem == pytest.approx(exp_mem, rel=1e-12)


def test_mla_attention_backcompat(cfgs):
    strategy, system = cfgs
    b, s = 2, 4096
    head_num, head_size, v_head_dim = 128, 192, 128
    hidden = head_size * (head_num + head_num) + head_num * v_head_dim  # arbitrary; only size(2) read for hidden
    attn = _make_mla(strategy, system, head_num=head_num, head_size=head_size, v_head_dim=v_head_dim)
    _set_input(attn, b, s, hidden)
    flops, mem = _fwd_cost(attn)

    sparse = strategy.attention_sparse_ratio
    esize = attn.element_size
    base = (b * head_num * head_size * s * s + b * head_num * v_head_dim * s * s) * (1 - sparse)
    exp_flops = 2 * base
    q = b * head_num * s * head_size
    k = b * head_num * s * head_size
    v = b * head_num * s * v_head_dim
    out = b * s * v_head_dim * head_num
    lse = b * head_num * s
    exp_mem = (q + k + v + out + lse) * esize
    assert flops == pytest.approx(exp_flops, rel=1e-12)
    assert mem == pytest.approx(exp_mem, rel=1e-12)


# --------------------------------------------------------------------------- #
# 2. Decode (q_len=1): FLOPs collapse ~1/context; KV read dominated by kv_len  #
# --------------------------------------------------------------------------- #
def test_core_attention_decode_flops_scaling(cfgs):
    strategy, system = cfgs
    b, s, head_num, head_size = 4, 8192, 32, 128
    hidden = head_num * head_size
    # prefill self-attention (q_len == kv_len == s)
    attn_p = _set_input(_make_core(strategy, system, head_num=head_num, head_size=head_size), b, s, hidden)
    flops_prefill, _ = _fwd_cost(attn_p)
    # decode one token against a context of s (q_len=1, kv_len=s)
    attn_d = _set_input(
        _make_core(strategy, system, head_num=head_num, head_size=head_size),
        b, s, hidden, q_len=1, kv_len=s,
    )
    flops_decode, _ = _fwd_cost(attn_d)
    # q_len*kv_len = 1*s vs s*s  ->  exactly 1/s
    assert flops_decode == pytest.approx(flops_prefill / s, rel=1e-9)


def test_core_attention_decode_kv_read(cfgs):
    strategy, system = cfgs
    b, s, head_num, head_size = 4, 8192, 32, 128
    hidden = head_num * head_size
    esize = _make_core(strategy, system).element_size
    # decode with bf16 KV cache (kv_cache_elem_size defaults to element_size)
    attn = _set_input(
        _make_core(strategy, system, head_num=head_num, head_size=head_size),
        b, s, hidden, q_len=1, kv_len=s,
    )
    _, mem_bf16 = _fwd_cost(attn)
    # closed form: q/out/lse at q_len=1, k/v at kv_len=s
    q = b * head_num * 1 * head_size
    out = b * 1 * head_num * head_size
    lse = b * head_num * 1
    k = v = b * head_num * s * head_size
    exp_bf16 = (q + out + lse) * esize + (k + v) * esize
    assert mem_bf16 == pytest.approx(exp_bf16, rel=1e-12)
    # KV read dominates the decode memory traffic
    assert (k + v) * esize > 0.99 * mem_bf16

    # fp8 KV cache halves the KV-read bytes (kv_cache_elem_size=1 vs bf16=2)
    attn_fp8 = _set_input(
        _make_core(strategy, system, head_num=head_num, head_size=head_size),
        b, s, hidden, q_len=1, kv_len=s, kv_cache_elem_size=1,
    )
    _, mem_fp8 = _fwd_cost(attn_fp8)
    exp_fp8 = (q + out + lse) * esize + (k + v) * 1
    assert mem_fp8 == pytest.approx(exp_fp8, rel=1e-12)
    assert mem_fp8 < mem_bf16


def test_mla_decode_flops_scaling(cfgs):
    strategy, system = cfgs
    b, s = 2, 8192
    head_num, head_size, v_head_dim = 128, 192, 128
    hidden = head_size * (head_num + head_num) + head_num * v_head_dim
    attn_p = _set_input(_make_mla(strategy, system), b, s, hidden)
    flops_prefill, _ = _fwd_cost(attn_p)
    attn_d = _set_input(_make_mla(strategy, system), b, s, hidden, q_len=1, kv_len=s)
    flops_decode, _ = _fwd_cost(attn_d)
    assert flops_decode == pytest.approx(flops_prefill / s, rel=1e-9)


# --------------------------------------------------------------------------- #
# 3. Causal factor is opt-in (default 1.0 leaves training untouched)          #
# --------------------------------------------------------------------------- #
def test_causal_factor_opt_in(cfgs):
    strategy, system = cfgs
    b, s, head_num, head_size = 2, 2048, 32, 128
    hidden = head_num * head_size
    base = _set_input(_make_core(strategy, system, head_num=head_num, head_size=head_size), b, s, hidden)
    flops_base, _ = _fwd_cost(base)
    half = _set_input(
        _make_core(strategy, system, head_num=head_num, head_size=head_size),
        b, s, hidden, attn_causal_factor=0.5,
    )
    flops_half, _ = _fwd_cost(half)
    assert flops_half == pytest.approx(0.5 * flops_base, rel=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
