"""Configuration surface for inference serving simulation.

Design decision: inference does NOT overload ``StrategyConfig`` (whose
``sanity_check`` enforces training invariants — gradient accumulation, recompute,
ZeRO, ``seq_len % cp``). Instead an ``InferenceConfig`` aggregates a reusable
parallel ``MeshConfig`` plus inference-only sub-configs (workload, engine
features, SLOs). ``MeshConfig.to_strategy()`` produces a *shadow* ``StrategyConfig``
with inference-safe defaults so the existing cost-kernel modules — which read
``self.strategy.<field>`` — work unchanged.
"""
from __future__ import annotations

import math
import json
import random
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional

from simumax.core.config import Config, StrategyConfig


def _elem_size(dtype: str) -> float:
    return {"bf16": 2, "fp16": 2, "fp32": 4, "fp8": 1, "int8": 1, "fp4": 0.5}.get(dtype, 2)


def _filter_kwargs(cls, d: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only keys that are declared dataclass fields of ``cls``."""
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in d.items() if k in valid}


# --------------------------------------------------------------------------- #
# Parallel mesh (reusable slice of StrategyConfig the cost kernel reads)        #
# --------------------------------------------------------------------------- #
@dataclass
class MeshConfig(Config):
    """A parallelism placement for one inference pool (prefill, decode, or unified)."""

    world_size: int = 8
    tp_size: int = 1
    cp_size: int = 1
    pp_size: int = 1
    ep_size: int = 1
    etp_size: int = 1

    dtype: str = "bf16"
    fp8: bool = False
    weight_dtype: Optional[str] = None  # None -> follow dtype; else bf16/fp8/int8

    use_flash_sdp: bool = True
    use_math_sdp: bool = False
    use_fused_norm: bool = True
    use_fused_swiglu: bool = True
    attention_sparse_ratio: float = 0.0
    moe_dispatcher_policy: str = "all2all"
    pp_comm_async: bool = True

    tp_net: str = "auto"
    cp_net: str = "auto"
    pp_net: str = "auto"
    dp_net: str = "auto"
    ep_net: str = "auto"
    etp_net: str = "auto"
    edp_net: str = "auto"

    @property
    def shard_size(self) -> int:
        return self.pp_size * self.tp_size * self.cp_size

    @property
    def dp_size(self) -> int:
        assert self.world_size % self.shard_size == 0, (
            f"world_size {self.world_size} not divisible by tp*cp*pp {self.shard_size}"
        )
        return self.world_size // self.shard_size

    @property
    def edp_size(self) -> int:
        denom = self.ep_size * self.etp_size * self.pp_size
        return self.world_size // denom if denom else 1

    def to_strategy(self, seq_len: int, micro_batch_size: int = 1) -> StrategyConfig:
        """Build an inference-safe shadow StrategyConfig for the cost kernel."""
        return StrategyConfig(
            seq_len=seq_len,
            micro_batch_size=micro_batch_size,
            micro_batch_num=1,
            dtype=self.dtype,
            fp8=bool(self.fp8 or (self.weight_dtype == "fp8")),
            world_size=self.world_size,
            tp_size=self.tp_size,
            cp_size=self.cp_size,
            pp_size=self.pp_size,
            ep_size=self.ep_size,
            etp_size=self.etp_size,
            # --- inference-safe overrides (no training-only behavior) ---
            enable_sequence_parallel=False,  # SP reshapes seq dims; wrong for 1-token decode
            enable_recompute=False,
            recompute_variance=False,
            zero_state=0,
            enable_dropout=False,
            interleaving_size=1,
            attention_sparse_ratio=self.attention_sparse_ratio,
            use_flash_sdp=self.use_flash_sdp,
            use_math_sdp=self.use_math_sdp,
            use_fused_norm=self.use_fused_norm,
            use_fused_swiglu=self.use_fused_swiglu,
            moe_dispatcher_policy=self.moe_dispatcher_policy,
            pp_comm_async=self.pp_comm_async,
            tp_net=self.tp_net,
            cp_net=self.cp_net,
            pp_net=self.pp_net,
            dp_net=self.dp_net,
            ep_net=self.ep_net,
            etp_net=self.etp_net,
            edp_net=self.edp_net,
        )

    @classmethod
    def init_from_dict(cls, d: Dict[str, Any]) -> "MeshConfig":
        return cls(**_filter_kwargs(cls, d or {}))


# --------------------------------------------------------------------------- #
# Workload                                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class LengthDist(Config):
    """Sequence-length distribution for request input/output lengths."""

    kind: str = "const"  # const | uniform | lognormal | trace
    value: int = 512     # const
    low: int = 1         # uniform
    high: int = 1024     # uniform
    mean: float = 512.0  # lognormal (arithmetic mean of the length)
    sigma: float = 0.5   # lognormal shape (in log space)
    values: List[int] = field(default_factory=list)  # trace samples

    def sample(self, rng: random.Random) -> int:
        if self.kind == "const":
            return int(self.value)
        if self.kind == "uniform":
            return int(rng.randint(int(self.low), int(self.high)))
        if self.kind == "lognormal":
            # mu chosen so E[exp(N(mu,sigma^2))] == mean
            mu = math.log(max(self.mean, 1e-9)) - 0.5 * self.sigma ** 2
            return max(1, int(round(rng.lognormvariate(mu, self.sigma))))
        if self.kind == "trace":
            if not self.values:
                return int(self.value)
            return int(self.values[rng.randrange(len(self.values))])
        raise ValueError(f"unknown length distribution kind: {self.kind}")

    @classmethod
    def init_from_dict(cls, d: Any) -> "LengthDist":
        if isinstance(d, (int, float)):
            return cls(kind="const", value=int(d))
        return cls(**_filter_kwargs(cls, d or {}))


@dataclass
class WorkloadConfig(Config):
    """What requests arrive and when."""

    mode: str = "fixed_concurrency"  # fixed_concurrency | poisson_arrival | trace
    num_requests: int = 256
    concurrency: int = 64            # fixed_concurrency: in-flight request count
    qps: float = 0.0                 # poisson_arrival: arrival rate (req/s)
    duration_s: Optional[float] = None  # poisson_arrival: stop after this wall time
    trace_path: Optional[str] = None    # trace: path to a request trace JSON
    seed: int = 0
    input_len: LengthDist = field(default_factory=lambda: LengthDist(kind="const", value=1024))
    output_len: LengthDist = field(default_factory=lambda: LengthDist(kind="const", value=128))

    @classmethod
    def init_from_dict(cls, d: Dict[str, Any]) -> "WorkloadConfig":
        d = dict(d or {})
        kw = _filter_kwargs(cls, d)
        if "input_len" in d:
            kw["input_len"] = LengthDist.init_from_dict(d["input_len"])
        if "output_len" in d:
            kw["output_len"] = LengthDist.init_from_dict(d["output_len"])
        return cls(**kw)


# --------------------------------------------------------------------------- #
# Engine features (the four toggles + quantization)                            #
# --------------------------------------------------------------------------- #
@dataclass
class EngineConfig(Config):
    """Inference-engine feature flags the simulator models and compares."""

    # chunked prefill + continuous batching
    enable_continuous_batching: bool = True
    enable_chunked_prefill: bool = True
    chunk_size: int = 2048
    max_num_batched_tokens: int = 8192
    max_num_seqs: int = 256

    # prefill/decode disaggregation
    pd_disaggregation: bool = False
    prefill_mesh: Optional[MeshConfig] = None
    decode_mesh: Optional[MeshConfig] = None
    kv_transfer_link: str = "inter_node"  # network name used for KV transfer
    kv_transfer_overlap: bool = True

    # MTP / speculative decoding
    enable_mtp: bool = False
    draft_depth: int = 1               # tokens proposed per step
    acceptance_rate: float = 0.7       # geometric acceptance default
    acceptance_by_pos: Optional[List[float]] = None
    verify_in_one_pass: bool = True

    # quantization
    weight_dtype: str = "bf16"         # bf16 | fp8 | int8
    kv_cache_dtype: str = "bf16"       # bf16 | fp8 | int8
    act_dtype: str = "bf16"
    page_size: int = 16                # tokens per KV page

    # roofline calibration for decode-shaped ops (shape_desc -> efficiency factor)
    decode_efficiency_overrides: Optional[Dict[str, float]] = None
    # comm calibration: SimuMax's collective latency is tuned for large training
    # messages; tiny decode all-to-alls (DeepEP-style kernels) are far cheaper.
    # Scale all per-iteration comm time by this factor to calibrate to real runs.
    comm_latency_scale: float = 1.0
    # TP all-reduce comm model. "low_latency" (default): the ring transfer term plus
    # a decode-aware latency of ceil(log2 n) * base_latency (NVLS/tree in-network
    # reduction depth) with NO per-collective eager launch cost (decode is
    # CUDA-graph-captured). "collective": legacy compute_net_op_time (naive ring
    # 2(n-1) hops + eager kernel-launch fixed cost) — over-charges tiny decode
    # messages, kept for conservative estimates / back-compat.
    tp_comm_backend: str = "low_latency"
    # optional calibration: flat per-collective TP all-reduce latency (us). When set,
    # overrides the ceil(log2 n)*base_latency default (e.g. measured custom-AR latency).
    tp_allreduce_latency_us: Optional[float] = None
    # MoE expert-parallel comm backend: "deepep" (decode=low-latency RDMA overlapped
    # with compute, prefill=high-throughput, fp8 dispatch) or "naive_all2all" (legacy
    # collective). DeepEP params are calibratable (H800-published-ish defaults).
    moe_comm_backend: str = "deepep"
    deepep_overlap_frac: float = 0.8     # decode dispatch/combine hidden behind compute
    deepep_intra_bw_gbps: float = 150.0  # NVLink dispatch/combine effective BW
    deepep_rdma_bw_gbps: float = 45.0    # inter-node RDMA effective BW
    deepep_ll_latency_us: float = 150.0  # low-latency per dispatch/combine op floor
    # model DSA sparse attention (cap main attention at index_topk + indexer cost).
    # Set False to treat a DSA model as dense (for "what does DSA buy me" comparison).
    model_sparse_attention: bool = True

    # simulation engine
    use_event_loop: bool = False       # False = iteration-stepped; True = SimuSystem DES

    @property
    def expected_accepted(self) -> float:
        """E[accepted draft tokens] per verify step (excludes the always-correct token)."""
        if not self.enable_mtp:
            return 0.0
        if self.acceptance_by_pos:
            # product of acceptance up to each position
            total, p = 0.0, 1.0
            for a in self.acceptance_by_pos[: self.draft_depth]:
                p *= a
                total += p
            return total
        a = self.acceptance_rate
        k = self.draft_depth
        if a >= 1.0:
            return float(k)
        return a * (1 - a ** k) / (1 - a)

    @classmethod
    def init_from_dict(cls, d: Dict[str, Any]) -> "EngineConfig":
        d = dict(d or {})
        kw = _filter_kwargs(cls, d)
        if d.get("prefill_mesh") is not None:
            kw["prefill_mesh"] = MeshConfig.init_from_dict(d["prefill_mesh"])
        if d.get("decode_mesh") is not None:
            kw["decode_mesh"] = MeshConfig.init_from_dict(d["decode_mesh"])
        return cls(**kw)


@dataclass
class SLOConfig(Config):
    """Service-level objectives used for goodput accounting."""

    ttft_slo_ms: Optional[float] = None
    tpot_slo_ms: Optional[float] = None
    goodput_definition: str = "both"  # ttft | tpot | both
    max_model_len: int = 32768

    @classmethod
    def init_from_dict(cls, d: Dict[str, Any]) -> "SLOConfig":
        return cls(**_filter_kwargs(cls, d or {}))


# --------------------------------------------------------------------------- #
# Top-level inference configuration                                            #
# --------------------------------------------------------------------------- #
@dataclass
class InferenceConfig(Config):
    """Top-level config for an inference serving simulation."""

    mesh: MeshConfig = field(default_factory=MeshConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    slo: SLOConfig = field(default_factory=SLOConfig)

    kv_cache_mem_fraction: float = 0.9  # fraction of free HBM (after weights) for KV
    max_model_len: int = 32768
    name: str = "inference"

    def sanity_check(self) -> None:
        for m in [self.mesh, self.engine.prefill_mesh, self.engine.decode_mesh]:
            if m is None:
                continue
            assert m.world_size % m.shard_size == 0, (
                f"world_size {m.world_size} not divisible by tp*cp*pp {m.shard_size}"
            )
            assert m.world_size > 0 and m.tp_size > 0
        assert self.engine.page_size > 0
        assert 0 < self.kv_cache_mem_fraction <= 1.0
        assert self.engine.weight_dtype in ("bf16", "fp16", "fp32", "fp8", "int8", "fp4")
        assert self.engine.kv_cache_dtype in ("bf16", "fp16", "fp32", "fp8", "int8")
        if self.engine.pd_disaggregation:
            assert self.engine.prefill_mesh is not None and self.engine.decode_mesh is not None, (
                "pd_disaggregation requires prefill_mesh and decode_mesh"
            )
        if self.engine.enable_chunked_prefill:
            assert self.engine.chunk_size <= self.engine.max_num_batched_tokens

    @classmethod
    def init_from_dict(cls, d: Dict[str, Any]) -> "InferenceConfig":
        d = dict(d or {})
        kw = _filter_kwargs(cls, d)
        if "mesh" in d:
            kw["mesh"] = MeshConfig.init_from_dict(d["mesh"])
        if "workload" in d:
            kw["workload"] = WorkloadConfig.init_from_dict(d["workload"])
        if "engine" in d:
            kw["engine"] = EngineConfig.init_from_dict(d["engine"])
        if "slo" in d:
            kw["slo"] = SLOConfig.init_from_dict(d["slo"])
        obj = cls(**kw)
        # keep max_model_len consistent between top-level and SLO
        if "slo" not in d or "max_model_len" not in (d.get("slo") or {}):
            obj.slo.max_model_len = obj.max_model_len
        return obj

    @classmethod
    def init_from_config_file(cls, config_file: str) -> "InferenceConfig":
        with open(config_file, "r", encoding="utf-8") as fh:
            return cls.init_from_dict(json.load(fh))
