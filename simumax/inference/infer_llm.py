"""InferLLM — public entry point for inference serving simulation.

Mirrors the PerfLLM UX:

    infer = InferLLM()
    infer.configure(model_config, system_config, inference_config)
    metrics = infer.run().analysis()      # dict of TTFT/TPOT/throughput/MBU/max-batch
    infer.simulate("out/dsv4_trace")      # Chrome-trace timeline

``configure`` accepts either config objects or paths to JSON config files.
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Union

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import InferenceConfig
from simumax.inference.serving_sim import ServingSimulator, ServingResult
from simumax.inference.engine_features import PDDisaggregatedSimulator, PDResult
from simumax.inference.metrics import MetricsCollector, print_report, write_trace, _pcts


def _load_model(x: Union[ModelConfig, str]) -> ModelConfig:
    return x if isinstance(x, ModelConfig) else ModelConfig.init_from_config_file(x)


def _load_system(x: Union[SystemConfig, str]) -> SystemConfig:
    return x if isinstance(x, SystemConfig) else SystemConfig.init_from_config_file(x)


def _load_infer(x: Union[InferenceConfig, str]) -> InferenceConfig:
    return x if isinstance(x, InferenceConfig) else InferenceConfig.init_from_config_file(x)


class InferLLM:
    def __init__(self) -> None:
        self.model: Optional[ModelConfig] = None
        self.system: Optional[SystemConfig] = None
        self.config: Optional[InferenceConfig] = None
        self.result: Optional[ServingResult] = None
        self.pd_result: Optional[PDResult] = None
        self._metrics: Optional[Dict] = None

    def configure(self, model_config, system_config, inference_config) -> "InferLLM":
        self.model = _load_model(model_config)
        self.system = _load_system(system_config)
        self.config = _load_infer(inference_config)
        self.config.sanity_check()
        return self

    def run(self) -> "InferLLM":
        assert self.config is not None, "call configure() first"
        if self.config.engine.pd_disaggregation:
            self.pd_result = PDDisaggregatedSimulator(self.model, self.system, self.config).run()
            self.result = self.pd_result.decode
        else:
            self.result = ServingSimulator(self.model, self.system, self.config).run()
        return self

    def analysis(self, console_log: bool = True) -> Dict:
        assert self.result is not None, "call run() first"
        if self.pd_result is not None:
            metrics = self._pd_metrics()
        else:
            metrics = MetricsCollector(self.result, self.config.slo).collect()
        self._metrics = metrics
        if console_log:
            print_report(metrics)
            if metrics.get("pd_disaggregation"):
                print(f"  [PD] kv_transfer_ms mean={metrics['kv_transfer_ms_mean']:.1f}  "
                      f"prefill_throughput={metrics['prefill_throughput_tokens_per_s']:.0f} tok/s")
        return metrics

    def _pd_metrics(self) -> Dict:
        pr = self.pd_result
        # TPOT / throughput / capacity from the decode pool
        m = MetricsCollector(pr.decode, self.config.slo).collect()
        # TTFT from the prefill pool + KV transfer
        ttfts = [
            (req.ttft_ms or 0.0) + pr.transfer_ms_by_req.get(req.req_id, 0.0)
            for req in pr.prefill.records if req.ttft_ms is not None
        ]
        m["ttft_ms"] = _pcts(ttfts)
        m["pd_disaggregation"] = True
        m["kv_transfer_ms_mean"] = (sum(pr.transfer_ms_by_req.values()) / len(pr.transfer_ms_by_req)) if pr.transfer_ms_by_req else 0.0
        prefill_out = sum(1 for _ in pr.prefill.records)
        prefill_tokens = sum(r.input_len for r in pr.prefill.records)
        m["prefill_throughput_tokens_per_s"] = prefill_tokens / (max(pr.prefill.makespan_ms, 1e-9) / 1e3)
        return m

    def simulate(self, save_path: str) -> str:
        """Export the iteration timeline as a Chrome trace (tracing_logs.json)."""
        assert self.result is not None, "call run() first"
        os.makedirs(save_path, exist_ok=True)
        out = os.path.join(save_path, "tracing_logs.json")
        write_trace(self.result, out)
        return out

    @property
    def metrics(self) -> Optional[Dict]:
        return self._metrics
