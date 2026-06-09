"""Phase 1 tests: inference config surface, ModelConfig additions, loaders."""
import os

import pytest

from simumax.core.config import ModelConfig, StrategyConfig
from simumax.inference.config import (
    MeshConfig,
    EngineConfig,
    InferenceConfig,
    LengthDist,
)
from simumax.utils import get_simu_model_config, get_simu_inference_config


INFER_TEMPLATES = [
    "dsv4_chunked_cb",
    "dsv4_pd_disagg",
    "dsv4_mtp",
    "dsv4_fp8_kv",
    "glm5_chunked_cb",
]


@pytest.mark.parametrize("name", INFER_TEMPLATES)
def test_inference_templates_load_and_validate(name):
    cfg = InferenceConfig.init_from_config_file(get_simu_inference_config(name))
    cfg.sanity_check()  # must not raise
    assert cfg.mesh.world_size > 0
    assert cfg.engine.page_size > 0
    # round-trips through to_dict without error
    cfg.to_dict()


def test_model_templates_have_inference_fields():
    for model in ("deepseekv4", "glm5"):
        mc = ModelConfig.init_from_config_file(get_simu_model_config(model))
        assert mc.mtp_module_num >= 1
        assert mc.mtp_layer_num >= 1
    # existing training configs still load (additive fields default cleanly)
    v3 = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv3"))
    assert v3.mtp_module_num == 0 and v3.sparse_attention is None


def test_kv_cache_bytes_per_token_mla():
    # deepseekv3 is MLA without DSA -> clean latent-only formula
    mc = ModelConfig.init_from_config_file(get_simu_model_config("deepseekv3"))
    assert not mc.is_dsa
    # MLA caches (kv_lora_rank + qk_pos_emb_head_dim) per layer, replicated over TP.
    expected = (mc.kv_lora_rank + mc.qk_pos_emb_head_dim) * mc.layer_num * 2  # bf16
    assert mc.kv_cache_bytes_per_token(tp_size=8, kv_cache_dtype="bf16") == expected
    # fp8 halves it
    assert mc.kv_cache_bytes_per_token(tp_size=8, kv_cache_dtype="fp8") == expected / 2


def test_kv_cache_bytes_per_token_gqa_tp_shards():
    # llama3-8b is a real GQA model (head_num=32, kv_head_num=8)
    mc = ModelConfig.init_from_config_file(get_simu_model_config("llama3-8b"))
    assert mc.attention_type != "mla" and mc.kv_head_num < mc.head_num
    base = 2 * mc.kv_head_num * mc.head_size * mc.layer_num * 2  # tp1, bf16
    assert mc.kv_cache_bytes_per_token(tp_size=1, kv_cache_dtype="bf16") == base
    # kv-heads shard across TP
    assert mc.kv_cache_bytes_per_token(tp_size=8, kv_cache_dtype="bf16") == base / 8


def test_mesh_to_strategy_is_inference_safe():
    mesh = MeshConfig(world_size=8, tp_size=8, dtype="bf16", weight_dtype="fp8")
    strat = mesh.to_strategy(seq_len=4096, micro_batch_size=2)
    assert isinstance(strat, StrategyConfig)
    assert strat.tp_size == 8 and strat.world_size == 8
    assert strat.enable_recompute is False
    assert strat.enable_sequence_parallel is False
    assert strat.zero_state == 0
    assert strat.micro_batch_num == 1
    assert strat.fp8 is True  # weight_dtype fp8 -> fp8 matmul path
    assert strat.seq_len == 4096 and strat.micro_batch_size == 2


def test_mtp_expected_accepted():
    eng = EngineConfig(enable_mtp=True, draft_depth=3, acceptance_rate=0.5)
    # geometric: 0.5 + 0.25 + 0.125 = 0.875
    assert eng.expected_accepted == pytest.approx(0.875, rel=1e-9)
    eng2 = EngineConfig(enable_mtp=False)
    assert eng2.expected_accepted == 0.0
    eng3 = EngineConfig(enable_mtp=True, draft_depth=2, acceptance_by_pos=[0.9, 0.8])
    # 0.9 + 0.9*0.8 = 1.62
    assert eng3.expected_accepted == pytest.approx(1.62, rel=1e-9)


def test_length_dist_sampling():
    import random
    rng = random.Random(0)
    assert LengthDist(kind="const", value=100).sample(rng) == 100
    u = LengthDist(kind="uniform", low=10, high=20).sample(rng)
    assert 10 <= u <= 20
    ln = LengthDist(kind="lognormal", mean=512, sigma=0.5).sample(rng)
    assert ln >= 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
