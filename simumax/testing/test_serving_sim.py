"""Phase 6: end-to-end serving simulator + feature-delta integration tests."""
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference import InferLLM, InferenceConfig
from simumax.inference.serving_sim import ServingSimulator
from simumax.utils import (
    get_simu_model_config,
    get_simu_system_config,
    get_simu_inference_config,
)


def _glm5_cfg(**wl):
    cfg = InferenceConfig.init_from_config_file(get_simu_inference_config("glm5_chunked_cb"))
    cfg.workload.num_requests = 16
    cfg.workload.concurrency = 8
    cfg.workload.input_len.value = 1024
    cfg.workload.output_len.value = 32
    for k, v in wl.items():
        setattr(cfg.workload, k, v)
    return cfg


def _run(model, system, cfg):
    return InferLLM().configure(
        get_simu_model_config(model), get_simu_system_config(system), cfg
    ).run().analysis(console_log=False)


def test_all_requests_finish():
    model = ModelConfig.init_from_config_file(get_simu_model_config("glm5"))
    system = SystemConfig.init_from_config_file(get_simu_system_config("a100_pcie"))
    sim = ServingSimulator(model, system, _glm5_cfg())
    res = sim.run()
    assert not res.infeasible
    assert len(res.records) == 16
    for r in res.records:
        assert r.ttft_ms is not None and r.ttft_ms > 0
        assert r.tpot_ms is not None and r.tpot_ms > 0  # output_len 32 > 1
        assert r.generated >= r.output_len


def test_metrics_well_formed():
    m = _run("glm5", "a100_pcie", _glm5_cfg())
    for key in ("ttft_ms", "tpot_ms", "throughput_tokens_per_s", "mbu", "mfu",
                "max_concurrent_seqs", "kv_cache_gb_per_device"):
        assert key in m
    assert m["throughput_tokens_per_s"] > 0
    assert m["max_concurrent_seqs"] > 0
    assert 0.0 <= m["mbu"] <= 1.5  # utilization, allow slack


def test_mtp_lowers_tpot_and_raises_throughput():
    base = _glm5_cfg()
    base.engine.enable_mtp = False
    mtp = _glm5_cfg()
    mtp.engine.enable_mtp = True
    mtp.engine.draft_depth = 1
    mtp.engine.acceptance_rate = 0.8
    m_base = _run("glm5", "a100_pcie", base)
    m_mtp = _run("glm5", "a100_pcie", mtp)
    assert m_mtp["tpot_ms"]["mean"] < m_base["tpot_ms"]["mean"]
    assert m_mtp["throughput_tokens_per_s"] > m_base["throughput_tokens_per_s"]


def test_fp8_kv_raises_max_concurrent():
    bf16 = _glm5_cfg()
    fp8 = _glm5_cfg()
    fp8.engine.kv_cache_dtype = "fp8"
    m_bf16 = _run("glm5", "a100_pcie", bf16)
    m_fp8 = _run("glm5", "a100_pcie", fp8)
    # half the KV bytes/token -> ~2x sequences fit
    assert m_fp8["max_concurrent_seqs"] > m_bf16["max_concurrent_seqs"]


def test_infeasible_when_weights_dont_fit():
    # DSv4 with ep_size=1 puts all 256 experts (671B) on one device -> no KV budget
    cfg = InferenceConfig.init_from_config_file(get_simu_inference_config("dsv4_chunked_cb"))
    cfg.mesh.ep_size = 1
    cfg.mesh.world_size = 8
    cfg.workload.num_requests = 4
    m = _run("deepseekv4", "a100_pcie", cfg)
    assert m["infeasible"] is True


def test_pd_disaggregation_runs():
    cfg = InferenceConfig.init_from_config_file(get_simu_inference_config("dsv4_pd_disagg"))
    cfg.workload.num_requests = 8
    m = _run("deepseekv4", "b200_bf16_ceperm", cfg)
    assert m.get("pd_disaggregation") is True
    assert "kv_transfer_ms_mean" in m
    assert m["tpot_ms"]["mean"] > 0


def test_trace_export(tmp_path):
    model = ModelConfig.init_from_config_file(get_simu_model_config("glm5"))
    system = SystemConfig.init_from_config_file(get_simu_system_config("a100_pcie"))
    infer = InferLLM().configure(model, system, _glm5_cfg())
    infer.run()
    path = infer.simulate(str(tmp_path / "trace"))
    assert os.path.exists(path)
    import json
    data = json.load(open(path))
    assert "traceEvents" in data and len(data["traceEvents"]) > 0
    phases = {e["name"] for e in data["traceEvents"]}
    assert phases & {"prefill_chunk", "decode_step", "mixed"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
