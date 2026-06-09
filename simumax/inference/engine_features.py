"""Engine-feature controllers that need their own orchestration.

Chunked prefill, continuous batching, MTP/speculative decoding and quantization
are handled inline by the scheduler / cost kernel (MTP via
``EngineConfig.expected_accepted`` and a wider decode ``q_len``; quant via the
dtype fields). Prefill/Decode (PD) disaggregation, by contrast, runs two
independent hardware pools and is orchestrated here.

PD model (documented approximation): the prefill pool and decode pool run on
separate meshes and do not contend, which is exactly PD's purpose. We therefore
measure TTFT on the prefill pool (continuous-batching prefill, finishing at the
first token) plus a KV-transfer cost, and TPOT / decode-throughput on the decode
pool. Temporal overlap between the two pools is not co-simulated; steady-state
throughput is min(prefill, decode) throughput.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import InferenceConfig
from simumax.inference.serving_sim import ServingSimulator, ServingResult


@dataclass
class PDResult:
    prefill: ServingResult
    decode: ServingResult
    transfer_ms_by_req: Dict[int, float]
    config: InferenceConfig


class PDDisaggregatedSimulator:
    def __init__(self, model: ModelConfig, system: SystemConfig, config: InferenceConfig):
        assert config.engine.pd_disaggregation, "PD simulator requires pd_disaggregation"
        assert config.engine.prefill_mesh is not None and config.engine.decode_mesh is not None
        self.model = model
        self.system = system
        self.config = config
        self.engine = config.engine

    def _kv_transfer_ms(self, context_len: int) -> float:
        """Time to move a request's prefilled KV from prefill -> decode pool."""
        dec_tp = self.engine.decode_mesh.tp_size
        kv_bytes = self.model.kv_cache_bytes_per_token(
            tp_size=dec_tp, kv_cache_dtype=self.engine.kv_cache_dtype
        ) * context_len
        nets = self.system.networks
        net = nets.get(self.engine.kv_transfer_link) or nets.get("inter_node")
        if net is None:
            return 0.0
        gbps = net.bandwidth.gbps * (net.bandwidth.efficient_factor or 1.0)
        if gbps <= 0:
            return 0.0
        return kv_bytes / (gbps * 1e9) * 1e3

    def run(self) -> PDResult:
        # 1) prefill pool: continuous-batching prefill, finish at first token
        prefill_sim = ServingSimulator(
            self.model, self.system, self.config,
            mode="prefill", mesh=self.engine.prefill_mesh,
        )
        prefill_res = prefill_sim.run()

        # 2) per-request KV transfer cost (added to TTFT)
        transfer = {r.req_id: self._kv_transfer_ms(r.input_len) for r in prefill_res.records}

        # 3) decode pool: TPOT / decode-throughput on the decode mesh. Requests
        # arrive already prefilled (KV transferred in), so the pool runs DECODE-ONLY
        # — re-prefilling here (mode="unified") would double-count prefill and
        # inflate TPOT with chunked-prefill interference.
        decode_sim = ServingSimulator(
            self.model, self.system, self.config,
            mode="decode", mesh=self.engine.decode_mesh,
        )
        decode_res = decode_sim.run()

        return PDResult(
            prefill=prefill_res,
            decode=decode_res,
            transfer_ms_by_req=transfer,
            config=self.config,
        )
