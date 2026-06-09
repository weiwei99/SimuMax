"""Decode-aware TP all-reduce communication model.

SimuMax's collective-latency model (``compute_net_op_time``) prices an intra-node
all-reduce as ``base_latency * 2(n-1) + fixed_launch`` — a naive-ring hop count
plus an eager per-collective kernel-launch cost. That is calibrated for *training*
collectives (huge messages where latency is negligible against transfer), but it
over-charges *decode* all-reduces ~6x: modern engines CUDA-graph-capture decode
(no per-op launch -> the fixed launch cost vanishes) and use NVLS / tree / custom
all-reduce on NVLink (in-network reduction -> latency ~ceil(log2 n), not 2(n-1)).

The inference kernel models this with ``engine.tp_comm_backend``:
  - "low_latency" (default): transfer term identical to the ring model, latency
    = ceil(log2 n) * base_latency, no eager launch cost. Calibratable via
    ``tp_allreduce_latency_us`` (flat per-collective latency).
  - "collective" (legacy): delegates to ``compute_net_op_time`` exactly.

The training path is untouched (``compute_net_op_time`` itself is unchanged).
"""
import math
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig
from simumax.inference.cost_kernel import InferenceCostKernel, IterationBatch
from simumax.utils import get_simu_model_config, get_simu_system_config


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


def _kernel(system, model="qwen3-32b", tp=8, ep=1, world=8, **eng):
    m = ModelConfig.init_from_config_file(get_simu_model_config(model))
    mesh = MeshConfig(world_size=world, tp_size=tp, ep_size=ep, dtype="bf16")
    return InferenceCostKernel(m, mesh, EngineConfig(**eng), system)


def test_low_latency_is_default():
    assert EngineConfig().tp_comm_backend == "low_latency"


def test_collective_backend_matches_legacy(system):
    """The legacy backend must equal the raw compute_net_op_time collective cost."""
    k = _kernel(system, tp_comm_backend="collective")
    m = k.model
    batch = IterationBatch(decode_kv_lens=[2112] * 64, decode_q_len=1, num_output_positions=64)
    ar_size = batch.total_tokens * m.hidden_size * k.act_elem
    expected = m.layer_num * 2 * k._comm_call("all_reduce", ar_size, k.tp, k.mesh.tp_net, "tp")
    assert k._tp_comm_time(batch) == pytest.approx(expected, rel=1e-9)


def test_decode_low_latency_far_cheaper_than_collective(system):
    """Decode TP all-reduce: low_latency drops the unphysical eager-launch + ring latency."""
    batch = IterationBatch(decode_kv_lens=[2112] * 64, decode_q_len=1, num_output_positions=64)
    legacy = _kernel(system, tp_comm_backend="collective")._tp_comm_time(batch)
    low = _kernel(system, tp_comm_backend="low_latency")._tp_comm_time(batch)
    assert legacy > 0 and low > 0
    assert low < 0.4 * legacy            # at least ~2.5x cheaper for tiny decode messages
    # a full 64-layer decode TP all-reduce on 8xNVLink should be a few ms, not >10ms
    assert low < 3.0


def test_low_latency_drops_eager_launch(system):
    """One low_latency all-reduce ~= transfer + ceil(log2 n)*base_latency (no 22us fixed)."""
    k = _kernel(system, tp_comm_backend="low_latency")
    net = k._resolve_net(k.mesh.tp_net, k.tp)
    nd = system.networks[net]
    op = nd.op["all_reduce"]
    n = k.tp
    size = 64 * k.model.hidden_size * k.act_elem
    actual = size * op.scale * (1 + op.offset / n)
    bw = nd.bandwidth.gbps
    eff = op.efficient_factor if op.efficient_factor is not None else nd.bandwidth.efficient_factor
    base_lat = op.latency_us if op.latency_us is not None else nd.bandwidth.latency_us
    expect = actual / (bw * 1024 ** 3 * eff) * 1e3 + base_lat * math.ceil(math.log2(n)) / 1e3
    assert k._tp_allreduce_once(size) == pytest.approx(expect, rel=1e-9)


def test_tp_allreduce_latency_override(system):
    """Explicit flat per-collective latency is honored (calibration hook)."""
    size = 64 * 5120 * 2
    k = _kernel(system, tp_comm_backend="low_latency", tp_allreduce_latency_us=8.0)
    net = k._resolve_net(k.mesh.tp_net, k.tp)
    nd = system.networks[net]
    op = nd.op["all_reduce"]
    n = k.tp
    actual = size * op.scale * (1 + op.offset / n)
    eff = op.efficient_factor if op.efficient_factor is not None else nd.bandwidth.efficient_factor
    expect = actual / (nd.bandwidth.gbps * 1024 ** 3 * eff) * 1e3 + 8.0 / 1e3
    assert k._tp_allreduce_once(size) == pytest.approx(expect, rel=1e-9)


def test_prefill_tp_comm_scales_with_tokens(system):
    """Prefill TP comm is transfer-dominated -> scales ~linearly with tokens."""
    k = _kernel(system, tp_comm_backend="low_latency")
    t1 = k._tp_comm_time(IterationBatch(prefill_groups=[(2048, 2048)]))
    t2 = k._tp_comm_time(IterationBatch(prefill_groups=[(4096, 4096)]))
    # not exactly 2x (a fixed per-collective latency remains), but clearly super-linear-ish
    assert t2 > 1.7 * t1


def test_no_tp_means_no_comm(system):
    k = _kernel(system, tp=1, world=1)
    assert k._tp_comm_time(IterationBatch(decode_kv_lens=[2112] * 8, decode_q_len=1)) == 0.0


def test_comm_latency_scale_applies(system):
    batch = IterationBatch(decode_kv_lens=[2112] * 64, decode_q_len=1, num_output_positions=64)
    base = _kernel(system, comm_latency_scale=1.0)._total_comm_time(batch)
    half = _kernel(system, comm_latency_scale=0.5)._total_comm_time(batch)
    assert half == pytest.approx(0.5 * base, rel=1e-9)


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
