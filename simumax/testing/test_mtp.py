"""MTP / speculative decoding: draft-generation cost + effective TPOT.

A decode iteration under MTP = a draft pass (the MTP module, mtp_layer_num layers,
run draft_depth times at q_len=1) + a verify pass (the full model at
q_len=draft_depth+1). Per iteration it emits 1 + E[accepted] tokens, so effective
TPOT = iter_time / (1 + E[accepted]). Previously the draft cost was omitted.
"""
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig, InferenceConfig
from simumax.inference.cost_kernel import InferenceCostKernel, IterationBatch
from simumax.inference import InferLLM
from simumax.utils import (
    get_simu_model_config,
    get_simu_system_config,
    get_simu_inference_config,
)


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


def _kernel(system, draft_depth=1, enable=True):
    m = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv4"))
    mesh = MeshConfig(world_size=32, tp_size=8, ep_size=32, dtype="bf16")
    eng = EngineConfig(enable_mtp=enable, draft_depth=draft_depth, acceptance_rate=0.8)
    return InferenceCostKernel(m, mesh, eng, system), m


def _decode(q_len, n=16, kv=4096):
    return IterationBatch(decode_kv_lens=[kv] * n, decode_q_len=q_len)


def test_no_draft_cost_when_mtp_disabled(system):
    k, _ = _kernel(system, enable=False)
    assert k.iteration_cost(_decode(q_len=1)).mtp_draft_ms == 0.0


def test_mtp_adds_positive_draft_cost(system):
    k, _ = _kernel(system, draft_depth=1)
    bd = k.iteration_cost(_decode(q_len=2))   # verify width = draft_depth+1
    assert bd.mtp_draft_ms > 0.0
    # total includes the draft term
    assert bd.total_ms == pytest.approx(
        bd.attn_ms + bd.dense_gemm_ms + bd.moe_gemm_ms + bd.lm_head_ms + bd.comm_ms + bd.mtp_draft_ms,
        rel=1e-9,
    )


def test_draft_cost_scales_with_draft_depth(system):
    k1, _ = _kernel(system, draft_depth=1)
    k2, _ = _kernel(system, draft_depth=2)
    d1 = k1.iteration_cost(_decode(q_len=2)).mtp_draft_ms
    d2 = k2.iteration_cost(_decode(q_len=3)).mtp_draft_ms
    assert d2 == pytest.approx(2 * d1, rel=1e-6)   # draft_depth sequential draft passes


def test_draft_is_small_vs_verify(system):
    # MTP module is ~mtp_layer_num of layer_num layers -> draft << verify pass
    k, m = _kernel(system, draft_depth=1)
    bd = k.iteration_cost(_decode(q_len=2))
    verify = bd.attn_ms + bd.dense_gemm_ms + bd.moe_gemm_ms + bd.comm_ms
    assert bd.mtp_draft_ms < verify   # one-ish layer vs all layers


def test_mtp_lowers_effective_tpot_end_to_end(system):
    # serving: with the draft cost included, MTP still lowers TPOT (token gain >> draft overhead)
    base = InferenceConfig.init_from_config_file(get_simu_inference_config("dsv4_mtp"))
    base.workload.num_requests = 16
    base.workload.concurrency = 16
    base.engine.enable_mtp = False
    on = InferenceConfig.init_from_config_file(get_simu_inference_config("dsv4_mtp"))
    on.workload.num_requests = 16
    on.workload.concurrency = 16
    model, sysn = get_simu_model_config("deepseekv4"), get_simu_system_config("b200_bf16_ceperm")
    m_base = InferLLM().configure(model, sysn, base).run().analysis(console_log=False)
    m_on = InferLLM().configure(model, sysn, on).run().analysis(console_log=False)
    assert m_on["tpot_ms"]["mean"] < m_base["tpot_ms"]["mean"]
    assert m_on["throughput_tokens_per_s"] > m_base["throughput_tokens_per_s"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
