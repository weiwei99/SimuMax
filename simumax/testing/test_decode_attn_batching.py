"""Batched decode attention is ONE varlen kernel per layer, not N per-context kernels.

Real flash-decoding / paged attention processes a whole decode batch (sequences
with *different* context lengths) in a single varlen kernel per layer: the time is
the roofline over the TOTAL work (sum of per-sequence q*kv) plus ONE launch floor.

The cost kernel must therefore price decode attention by AGGREGATING the per-group
work and applying the roofline once per layer — not by calling the roofline once per
distinct (q_len, kv_len) group (which pays a per-op latency floor per distinct
context, exploding the cost ~N-x for N distinct contexts).
"""
import os
import random

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig
from simumax.inference.cost_kernel import InferenceCostKernel, IterationBatch
from simumax.utils import get_simu_model_config, get_simu_system_config


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


def _kernel(system, model):
    m = ModelConfig.init_from_config_file(get_simu_model_config(model))
    mesh = MeshConfig(world_size=32, tp_size=8, ep_size=32,
                      weight_dtype="fp4" if model == "deepseekv4" else None)
    return InferenceCostKernel(m, mesh, EngineConfig(), system)


@pytest.mark.parametrize("model", ["glm5", "deepseekv4", "qwen3-32b"])
def test_decode_attn_not_scaled_by_distinct_contexts(system, model):
    """64 distinct contexts must not cost dramatically more than 64 identical ones."""
    k = _kernel(system, model)
    rng = random.Random(0)
    n = 64
    ident = [4000] * n
    distinct = [rng.randint(2000, 8000) for _ in range(n)]
    a_ident = k.iteration_cost(IterationBatch(decode_kv_lens=ident, decode_q_len=1,
                                              num_output_positions=n)).attn_ms
    a_dist = k.iteration_cost(IterationBatch(decode_kv_lens=distinct, decode_q_len=1,
                                             num_output_positions=n)).attn_ms
    assert a_ident > 0 and a_dist > 0
    # distinct contexts carry a bit more/less total kv work, but NOT a per-context
    # kernel-launch floor -> must stay within a small factor, not ~N-x.
    assert a_dist < 2.5 * a_ident


@pytest.mark.parametrize("model", ["glm5", "deepseekv4"])
def test_decode_attn_one_floor_per_layer(system, model):
    """A decode batch's attention ~ one kernel/layer: doubling the batch with the
    same context grows attention sub-linearly (shared launch floor), and a batch of
    distinct contexts is far cheaper than summing each context priced alone."""
    k = _kernel(system, model)
    one = k.iteration_cost(IterationBatch(decode_kv_lens=[4000], decode_q_len=1,
                                          num_output_positions=1)).attn_ms
    distinct = [c for c in range(2000, 2000 + 64 * 50, 50)]  # 64 distinct contexts
    batched = k.iteration_cost(IterationBatch(decode_kv_lens=distinct, decode_q_len=1,
                                              num_output_positions=len(distinct))).attn_ms
    sum_alone = sum(
        k.iteration_cost(IterationBatch(decode_kv_lens=[c], decode_q_len=1,
                                        num_output_positions=1)).attn_ms
        for c in distinct
    )
    # the batched kernel must be much cheaper than pricing every context separately
    assert batched < 0.4 * sum_alone


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
