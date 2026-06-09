"""PD-disaggregation decode pool runs DECODE-ONLY (not re-prefill).

The decode pool of a PD-disaggregated engine receives requests whose prefill is
already done (KV transferred in from the prefill pool); it must only run decode
iterations. Running it in "unified" mode re-prefills every request, double-counting
the prefill work and inflating decode-pool TPOT with chunked-prefill interference.
The "decode" mode seeds requests as already-prefilled and only decodes, so TPOT
isolates pure decode iteration time.
"""
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import InferenceConfig
from simumax.inference.serving_sim import ServingSimulator
from simumax.utils import get_simu_model_config, get_simu_system_config, get_simu_inference_config


def _cfg():
    cfg = InferenceConfig.init_from_config_file(get_simu_inference_config("glm5_chunked_cb"))
    cfg.workload.num_requests = 16
    cfg.workload.concurrency = 8
    cfg.workload.input_len = type(cfg.workload.input_len)(kind="const", value=2048)
    cfg.workload.output_len = type(cfg.workload.output_len)(kind="const", value=32)
    return cfg


@pytest.fixture(scope="module")
def model():
    return ModelConfig.init_from_config_file(get_simu_model_config("glm5"))


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


def test_decode_mode_has_no_prefill_phase(model, system):
    res = ServingSimulator(model, system, _cfg(), mode="decode").run()
    assert not res.infeasible
    assert len(res.records) == 16
    # every iteration is a pure decode step — the decode pool never prefills
    assert res.iterations > 0
    assert all(p == "decode_step" for p in res.iter_phase)


def test_decode_mode_requests_generate_full_output(model, system):
    res = ServingSimulator(model, system, _cfg(), mode="decode").run()
    for r in res.records:
        assert r.generated >= r.output_len
        assert r.first_token_ms is not None
        assert r.tpot_ms is not None and r.tpot_ms > 0


def test_decode_pool_tpot_below_unified(model, system):
    """Isolated decode (no chunked-prefill interference) must give lower TPOT."""
    uni = ServingSimulator(model, system, _cfg(), mode="unified").run()
    dec = ServingSimulator(model, system, _cfg(), mode="decode").run()
    uni_tpot = sum(r.tpot_ms for r in uni.records) / len(uni.records)
    dec_tpot = sum(r.tpot_ms for r in dec.records) / len(dec.records)
    assert dec_tpot < uni_tpot


def test_decode_tpot_near_single_iteration(model, system):
    """Decode-pool TPOT ~ one pure-decode iteration time (small fixed-batch case)."""
    res = ServingSimulator(model, system, _cfg(), mode="decode").run()
    mean_tpot = sum(r.tpot_ms for r in res.records) / len(res.records)
    mean_iter = sum(res.iter_times_ms) / len(res.iter_times_ms)
    # TPOT is the per-token decode cadence; it should track the decode iteration time
    assert mean_iter > 0
    assert 0.5 * mean_iter <= mean_tpot <= 2.0 * mean_iter


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
