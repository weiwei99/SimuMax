"""SimuMax inference serving-simulation extension.

This package layers a request-level, continuous-batching inference serving
simulator on top of SimuMax's existing per-operator training cost engine. The
training path is untouched; everything here is additive.

Public surface (built up across phases):
- config: MeshConfig / WorkloadConfig / EngineConfig / SLOConfig / InferenceConfig
- cost_kernel: InferenceCostKernel (reuses the generalized forward cost path)
- kv_cache, scheduler, request, engine_features, serving_sim: the simulator
- metrics: TTFT / TPOT / throughput / MBU / max-batch reporting
- infer_llm: InferLLM, a PerfLLM-style public entry point
"""

from simumax.inference.config import (
    MeshConfig,
    LengthDist,
    WorkloadConfig,
    EngineConfig,
    SLOConfig,
    InferenceConfig,
)
from simumax.inference.cost_kernel import InferenceCostKernel, IterationBatch
from simumax.inference.serving_sim import ServingSimulator, ServingResult
from simumax.inference.engine_features import PDDisaggregatedSimulator, PDResult
from simumax.inference.metrics import MetricsCollector, write_trace, print_report
from simumax.inference.infer_llm import InferLLM

__all__ = [
    "MeshConfig",
    "LengthDist",
    "WorkloadConfig",
    "EngineConfig",
    "SLOConfig",
    "InferenceConfig",
    "InferenceCostKernel",
    "IterationBatch",
    "ServingSimulator",
    "ServingResult",
    "PDDisaggregatedSimulator",
    "PDResult",
    "MetricsCollector",
    "write_trace",
    "print_report",
    "InferLLM",
]
