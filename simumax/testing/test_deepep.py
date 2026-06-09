"""DeepEP MoE expert-parallel communication model.

Real MoE inference uses DeepEP, not a naive all-to-all:
  - decode -> low-latency RDMA kernels, overlapped with compute (hook) -> mostly hidden
  - prefill -> normal high-throughput kernels (bandwidth-bound), fp8 dispatch + bf16 combine
So decode EP comm should be far cheaper than the naive all-to-all, and the overlap
fraction should scale the (hidden) decode comm.
"""
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig
from simumax.inference.cost_kernel import InferenceCostKernel, IterationBatch
from simumax.utils import get_simu_model_config, get_simu_system_config


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


def _kernel(system, **eng):
    m = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv4"))
    mesh = MeshConfig(world_size=32, tp_size=8, ep_size=32, dtype="bf16", weight_dtype="fp4")
    return InferenceCostKernel(m, mesh, EngineConfig(**eng), system)


def test_deepep_decode_far_cheaper_than_naive(system):
    decode = IterationBatch(decode_kv_lens=[8192] * 32, decode_q_len=1)
    naive = _kernel(system, moe_comm_backend="naive_all2all")._ep_comm_time(decode)
    deepep = _kernel(system, moe_comm_backend="deepep")._ep_comm_time(decode)
    assert naive > 0 and deepep > 0
    assert deepep < 0.2 * naive   # low-latency RDMA + overlap collapses decode EP comm


def test_deepep_overlap_scales_decode(system):
    decode = IterationBatch(decode_kv_lens=[8192] * 32, decode_q_len=1)
    no_ov = _kernel(system, moe_comm_backend="deepep", deepep_overlap_frac=0.0)._ep_comm_time(decode)
    ov80 = _kernel(system, moe_comm_backend="deepep", deepep_overlap_frac=0.8)._ep_comm_time(decode)
    assert ov80 == pytest.approx(0.2 * no_ov, rel=1e-9)   # (1 - overlap_frac)


def test_deepep_prefill_is_bandwidth_bound(system):
    # prefill EP comm scales ~linearly with prefill tokens (high-throughput kernels)
    k = _kernel(system, moe_comm_backend="deepep")
    t1 = k._ep_comm_time(IterationBatch(prefill_groups=[(2048, 2048)]))
    t2 = k._ep_comm_time(IterationBatch(prefill_groups=[(4096, 4096)]))
    assert t2 == pytest.approx(2 * t1, rel=1e-6)


def test_deepep_prefill_per_gpu_sharded(system):
    """An EP all-to-all is sharded across ep ranks: each NIC carries tokens/ep of the
    routes. The bandwidth volume must divide by ep (else prefill EP comm is ep-x too high)."""
    m = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv4"))
    eng = EngineConfig(moe_comm_backend="deepep")
    pf = IterationBatch(prefill_groups=[(2048, 2048)])
    # doubling ep (both cross-node -> same rdma bw) halves per-GPU prefill EP comm
    k16 = InferenceCostKernel(m, MeshConfig(world_size=64, tp_size=8, ep_size=16, weight_dtype="fp4"), eng, system)
    k32 = InferenceCostKernel(m, MeshConfig(world_size=64, tp_size=8, ep_size=32, weight_dtype="fp4"), eng, system)
    assert k32._ep_comm_time(pf) == pytest.approx(0.5 * k16._ep_comm_time(pf), rel=1e-6)
    # matches the per-GPU physical formula: topk*(tok/ep)*hidden*(fp8+bf16) / rdma_bw * layers
    tok, topk, hid, ep = 2048, m.topk or 1, m.hidden_size, 32
    per_layer = topk * (tok / ep) * hid * 3 / (eng.deepep_rdma_bw_gbps * 1e9) * 1e3
    assert k32._ep_comm_time(pf) == pytest.approx(k32.moe_layers * per_layer, rel=1e-6)


def test_deepep_prefill_realistic_magnitude(system):
    """glm5 prefill of one 2048-token chunk across ep=32 should be ~tens of ms, not ~500ms."""
    m = ModelConfig.init_from_config_file(get_simu_model_config("glm5"))
    k = InferenceCostKernel(m, MeshConfig(world_size=32, tp_size=8, ep_size=32), EngineConfig(), system)
    t = k._ep_comm_time(IterationBatch(prefill_groups=[(2048, 2048)]))
    assert 0 < t < 50.0   # per-GPU sharded RDMA dispatch+combine over the MoE stack


def test_naive_backend_unchanged(system):
    # the legacy path equals the raw all2all collective cost
    k = _kernel(system, moe_comm_backend="naive_all2all")
    decode = IterationBatch(decode_kv_lens=[4096] * 16, decode_q_len=1)
    m = k.model
    a2a = (m.topk or 1) * decode.total_tokens * m.hidden_size * k.act_elem
    expected = k.moe_layers * 2 * k._comm_call("all2all", a2a, k.ep, k.mesh.ep_net, "ep")
    assert k._ep_comm_time(decode) == pytest.approx(expected, rel=1e-9)


def test_deepep_default_and_dense_model_has_no_ep(system):
    assert EngineConfig().moe_comm_backend == "deepep"   # realistic default
    # dense model (qwen3) has no expert parallel -> 0 regardless of backend
    dense = ModelConfig.init_from_config_file(get_simu_model_config("qwen3-32b"))
    kd = InferenceCostKernel(dense, MeshConfig(world_size=8, tp_size=8, ep_size=1), EngineConfig(), system)
    assert kd._ep_comm_time(IterationBatch(decode_kv_lens=[4096] * 8, decode_q_len=1)) == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
