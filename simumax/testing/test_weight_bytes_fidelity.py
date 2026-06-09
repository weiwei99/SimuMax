"""Per-device weight-byte fidelity (from the cost-model audit).

- Attention weights are derived from the same per-device projection shapes the GEMM
  model uses (_attn_proj_gemms): MLA/DSV4 LoRA down-projections are REPLICATED (not
  TP-sharded), and DSV4 uses its LoRA shapes (not the GQA qkv/attn proj elements).
- A sub-byte weight dtype (fp4) quantizes only the MoE experts; attention / dense /
  router / LM-head weights stay at the base (bf16) dtype.
"""
import os

import pytest

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig
from simumax.inference.cost_kernel import InferenceCostKernel
from simumax.utils import get_simu_model_config, get_simu_system_config


@pytest.fixture(scope="module")
def system():
    return SystemConfig.init_from_config_file(get_simu_system_config("b200_bf16_ceperm"))


def _k(system, model, **eng):
    m = ModelConfig.init_from_config_file(get_simu_model_config(model))
    wd = eng.get("weight_dtype")
    mesh = MeshConfig(world_size=32, tp_size=8, ep_size=32 if (m.expert_num or 1) > 1 else 1,
                      weight_dtype=wd)
    return InferenceCostKernel(m, mesh, EngineConfig(**eng), system)


def _expected(k):
    m = k.model
    attn = sum(kk * nn * cc for (kk, nn, cc) in k._attn_proj_gemms())
    dense = k.dense_layers * k._mlp_dense_elements() / k.tp
    shared = k.moe_layers * k._shared_expert_elements() / k.tp
    router = k.moe_layers * (m.hidden_size * (m.expert_num or 1)) if k.is_moe else 0
    lmh = m.vocab_elements / k.tp
    base = (attn + dense + shared + router + lmh) * k.base_w_elem
    le = (m.expert_num / k.ep) if k.is_moe else 0
    expert = k.moe_layers * le * m.mlp_elements / k.etp * k.w_elem
    return base + expert


@pytest.mark.parametrize("model", ["qwen3-32b", "glm5", "deepseekv4"])
def test_weight_bytes_consistent_with_proj_gemms(system, model):
    wd = "fp4" if model == "deepseekv4" else "bf16"
    k = _k(system, model, weight_dtype=wd)
    assert k.model_info["weight_bytes_per_device"] == pytest.approx(_expected(k), rel=1e-9)


def test_mha_output_proj_counts_head_dims_not_hidden(system):
    """qwen3 has head_num*head_size (8192) != hidden (5120): the output projection is
    (head_num*head_size)->hidden, wider than the hidden->hidden the old attn_proj_elements
    assumed. The proj-gemms-derived weight therefore correctly exceeds the old formula."""
    k = _k(system, "qwen3-32b", weight_dtype="bf16")
    m = k.model
    assert m.head_num * m.head_size != m.hidden_size       # head_dim != hidden/head_num
    old_attn = m.layer_num * (m.qkv_proj_elements + m.attn_proj_elements) / k.tp
    new_attn = sum(kk * nn * cc for (kk, nn, cc) in k._attn_proj_gemms())
    assert new_attn > old_attn                              # old under-counted the output proj


def test_fp4_quantizes_only_experts(system):
    """DSV4 fp4: non-expert weights stay bf16, so fp4 weights are HEAVIER than an
    all-fp4 estimate and LIGHTER than all-bf16."""
    k = _k(system, "deepseekv4", weight_dtype="fp4")
    assert k.base_w_elem == 2.0 and k.w_elem == 0.5
    total = k.model_info["weight_bytes_per_device"]
    m = k.model
    attn = sum(kk * nn * cc for (kk, nn, cc) in k._attn_proj_gemms())
    nonexpert = (attn + k.dense_layers * k._mlp_dense_elements() / k.tp
                 + k.moe_layers * k._shared_expert_elements() / k.tp
                 + (k.moe_layers * m.hidden_size * (m.expert_num or 1) if k.is_moe else 0)
                 + m.vocab_elements / k.tp)
    experts = k.moe_layers * (m.expert_num / k.ep) * m.mlp_elements / k.etp
    all_fp4 = (nonexpert + experts) * 0.5
    all_bf16 = (nonexpert + experts) * 2.0
    assert all_fp4 < total < all_bf16


def test_mla_downproj_replicated_not_tp_sharded(system):
    """glm5 MLA: the W_DQ/W_DKV down-projections (H->lora_rank) are replicated, so the
    attention weight bytes do NOT scale as 1/tp the way a fully-sharded model would."""
    m = ModelConfig.init_from_config_file(get_simu_model_config("glm5"))
    def attn_w(tp):
        k = InferenceCostKernel(m, MeshConfig(world_size=32, tp_size=tp, ep_size=8), EngineConfig(), system)
        return sum(kk * nn * cc for (kk, nn, cc) in k._attn_proj_gemms())
    a1, a8 = attn_w(1), attn_w(8)
    # if everything were sharded, a8 == a1/8; the replicated down-projs make a8 > a1/8
    assert a8 > a1 / 8.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-v"]))
