"""Full-pipeline regression guard: training perf must not drift.

The inference extension touches shared code (attention cost kernel, ModelConfig
fields, etc.). This test pins the end-to-end MFU of a dense (llama3-8b) and an
MLA+MoE (deepseekv2) training estimate to golden values captured right after the
Phase-2a attention generalization, which was independently verified to be
byte-identical to the pre-change `examples/perf_*` output. Any future inference
work that perturbs the training numbers will fail here.

If a config under `configs/` is intentionally changed, refresh the goldens.
"""
import contextlib
import io
import os

import pytest

from simumax.core.config import ModelConfig, StrategyConfig, SystemConfig
from simumax.core.perf_llm import PerfLLM
from simumax.utils import (
    get_simu_model_config,
    get_simu_strategy_config,
    get_simu_system_config,
)

# Golden MFU values (post Phase-2a == pre-change; training path unchanged).
GOLDEN = {
    ("llama3-8b", "tp1_pp2_dp4_mbs1", "a100_pcie"): 0.4866207638687226,
    ("deepseekv2", "ep4_pp2_dp4_mbs1", "a100_pcie"): 0.298526698425307,
}


def _run_mfu(model, strat, system):
    perf = PerfLLM()
    perf.configure(
        strategy_config=StrategyConfig.init_from_config_file(get_simu_strategy_config(strat)),
        model_config=ModelConfig.init_from_config_file(get_simu_model_config(model)),
        system_config=SystemConfig.init_from_config_file(get_simu_system_config(system)),
    )
    # Mirror the example's set_megatron_config so numbers line up with the goldens.
    perf.model_config.padded_vocab_size = True
    perf.model_config.make_vocab_size_divisible_by = 128
    perf.run_estimate()
    with contextlib.redirect_stdout(io.StringIO()):
        res = perf.analysis(save_path=None, console_log=False)
    return res["mfu"]


@pytest.mark.parametrize("key,golden", list(GOLDEN.items()), ids=lambda x: x if isinstance(x, str) else None)
def test_training_mfu_unchanged(key, golden):
    if not isinstance(key, tuple):  # parametrize id passthrough guard
        return
    model, strat, system = key
    mfu = _run_mfu(model, strat, system)
    assert mfu == pytest.approx(golden, rel=1e-9), (
        f"Training MFU drifted for {key}: got {mfu!r}, expected {golden!r}. "
        "The inference extension must not change the training path."
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
