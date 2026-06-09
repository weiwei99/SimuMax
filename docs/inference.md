# Inference Serving Simulation

SimuMax can simulate **LLM inference serving** in addition to training. It models
a request-level, continuous-batching engine — request arrivals, a scheduler,
evolving batch composition, a paged KV cache, and admission/preemption — and
reports the metrics that matter for serving: **TTFT, TPOT/ITL, throughput
(incl. goodput), and max concurrent batch / KV-cache capacity** (plus MBU/MFU).

It reuses SimuMax's existing per-operator cost engine as the "cost kernel", so
hardware roofline behavior, MLA/MoE attention, and the communication model are
shared with the training path. The training path is unchanged.

## Quick start

```bash
PYTHONPATH=. python examples/infer_feature_compare.py      # compare all features
PYTHONPATH=. python examples/infer_dsv4_chunked_cb.py      # one config, full report + trace
```

```python
from simumax.inference import InferLLM
from simumax.utils import get_simu_model_config, get_simu_system_config, get_simu_inference_config

infer = InferLLM().configure(
    get_simu_model_config("deepseekv4"),
    get_simu_system_config("b200_bf16_ceperm"),
    get_simu_inference_config("dsv4_chunked_cb"),
)
metrics = infer.run().analysis()     # dict of TTFT/TPOT/throughput/MBU/max-batch
infer.simulate("tmp/dsv4")           # Chrome-trace timeline (tracing_logs.json)
```

`configure(model, system, inference)` accepts config objects or paths to JSON
config files, mirroring `PerfLLM`.

## The three inputs

Inference keeps SimuMax's `model` and `system` configs and adds a new
**`inference`** config (under `configs/inference/`). It does *not* reuse the
training `strategy` config (whose recompute/ZeRO/grad-accum invariants don't
apply); instead it carries a reusable parallel `mesh`:

| Block | Key fields |
|---|---|
| `mesh` | `world_size, tp_size, ep_size, etp_size, pp_size, cp_size, dtype, weight_dtype, *_net` |
| `workload` | `mode` (`fixed_concurrency`/`poisson_arrival`/`trace`), `num_requests`, `concurrency`, `qps`, `input_len`, `output_len` (each a `{kind: const/uniform/lognormal/trace, …}` distribution) |
| `engine` | the feature toggles (below) + quant (`weight_dtype`, `kv_cache_dtype`, `page_size`) |
| `slo` | `ttft_slo_ms`, `tpot_slo_ms`, `goodput_definition` |
| top | `kv_cache_mem_fraction`, `max_model_len` |

`MeshConfig.to_strategy()` builds an inference-safe *shadow* `StrategyConfig`
(recompute off, ZeRO off, SP off, `micro_batch_num=1`) so the existing cost
modules run unchanged.

## Engine features

All four are toggleable and comparable:

- **Chunked prefill + continuous batching** — long prefills are split into
  `chunk_size` chunks and mixed with decode tokens up to `max_num_batched_tokens`
  per iteration; decode is prioritized to protect TPOT.
- **Prefill/Decode (PD) disaggregation** — separate `prefill_mesh` and
  `decode_mesh` pools; TTFT is measured on the prefill pool plus a KV-transfer
  cost over `kv_transfer_link`, TPOT on the decode pool.
- **MTP / speculative decoding** — `draft_depth` tokens are proposed and verified
  in one pass; with geometric `acceptance_rate` (or `acceptance_by_pos`) the
  effective tokens/iteration is `1 + E[accepted]`, lowering effective TPOT.
- **Quantization** — `weight_dtype` and `kv_cache_dtype` ∈ {bf16, fp8, int8}.
  FP8/INT8 weights cut the memory-bound decode time; FP8/INT KV halves KV
  bytes/token, raising max concurrent sequences under the HBM budget.

## Cost model

**Attention (`q_len ≠ kv_len`).** The training attention leaves
(`CoreAttention`/`MLACoreAttention`) were generalized from the
`q_len == kv_len == seq_len` assumption to an arbitrary `(q_len, kv_len)` pair
(prefill chunk: `q_len = chunk`, `kv_len = context`; decode: `q_len = 1` or
`draft_depth+1`, `kv_len = context`). When the inference annotations are absent —
the training path — the formulas are **byte-identical** to before (locked by
`simumax/testing/test_attention_qlen_kvlen.py` and `test_training_unchanged.py`).

**Batched decode is one varlen kernel per layer.** A decode batch's sequences have
*different* context lengths, but real flash-decoding / paged attention processes
them in a single varlen kernel per layer. The cost kernel therefore **aggregates**
the per-context work (Σ of per-sequence `q·kv` FLOPs and KV-read bytes) and prices
the roofline + launch floor **once per layer**, rather than once per distinct
`(q_len, kv_len)` group — which would pay the per-op latency floor `batch_size`×
over and make decode attention scale with the *number of distinct contexts*
(`test_decode_attn_batching.py`). Prefill chunks are still priced per group (few
groups, compute-bound).

The inference kernel models three attention mechanisms (`InferenceCostKernel._attn_group`):
- **MHA / GQA** (`attention_type="mha"`): score over `head_size`; KV-read uses
  `kv_head_num` (GQA caches/reads fewer KV heads → less footprint & IO, same FLOPs).
- **MLA absorb (decode) vs non-absorb (prefill)**: decode *absorbs* W_UK/W_UV and
  attends in latent space (`kv_lora_rank` contraction), reading only the compressed
  latent; prefill *decompresses* the latent to full per-head K/V and does dense
  attention (`head_size` contraction), materializing per-head K/V (large IO). At
  decode this makes absorb ~100× cheaper in FLOPs and several× less IO than
  decompressing the whole context every step; at prefill (large `q_len`) non-absorb's
  smaller contraction wins.
- **DSA (V3.2-style, `glm5`)**: a lightning indexer (`index_n_heads`×`index_head_dim`,
  fp8) scores the full context and selects top-`index_topk` (=2048) **raw** tokens;
  the main MLA attention only attends to those, so its FLOPs and KV-IO are **capped at
  `index_topk`**. Added cost: indexer compute + a tiny fp8 indexer key cache. Toggle
  with `engine.model_sparse_attention`. Validated in `test_dsa_mla.py`.
- **DeepSeek-V4 hybrid (`deepseekv4`, `attention_type="deepseek_v4"`)**: a single
  compressed MQA KV head (`head_dim=512`, `kv_heads=1`); each layer's
  `compress_ratios[layer]` picks a mode — **ratio 0** = sliding-window only (last
  `sliding_window=128` tokens); **ratio 4 = CSA** = gated-pool every 4 tokens, the
  lightning indexer selects top-`index_topk`(=1024) of the *compressed* entries, plus
  the sliding window; **ratio 128 = HCA** = pool every 128, dense over the compressed
  stream plus the window. Layers interleave CSA/HCA. Result: per-layer KV cache is
  compressed (≈9% of a dense-equivalent) and CSA attention is capped while HCA grows
  only as `L/128`, so 1M-context decode stays cheap. Validated in
  `simumax/testing/test_dsv4_hybrid.py`.

**KV-cache memory** (`ModelConfig.kv_cache_bytes_per_token`, the single source of
truth):
- MHA/GQA: `2 · kv_head_num/tp · head_size · layers · elem`.
- **MLA**: `(kv_lora_rank + qk_pos_emb_head_dim) · layers · elem` — only the
  compressed latent + RoPE key are cached, the dominant MLA serving advantage.

**KV capacity / max batch.** `total_kv_bytes = mem_gbs · kv_cache_mem_fraction −
weight_bytes_per_device`, paged at `page_size`. This drives admission/preemption
and the max-concurrent-seqs metric. MoE models need expert parallelism to fit;
the shipped DSv4 templates use `ep_size=32` (DeepSeek-V4 is ~671B).

**GEMM / MoE / comm.** Per-token projection, dense-MLP, shared-expert, expert
grouped-GEMM and LM-head FLOPs come from `ModelConfig` element counts; each is
priced through the shared roofline (`max(compute, memory)`) so decode is
correctly weight-/KV-bandwidth-bound.

**TP all-reduce uses a decode-aware model** (`engine.tp_comm_backend`, default
`"low_latency"`). The transfer term is the ring algorithmic-bandwidth volume
(`2·(n−1)/n · size`, identical to the collective model); the *latency* term is
`⌈log₂ n⌉ · base_latency` — NVLS / tree in-network reduction depth — with **no**
per-collective eager kernel-launch cost, because decode is CUDA-graph-captured.
The legacy `"collective"` backend (naive-ring `2(n−1)` hops + eager launch
`fixed_latency`) is retained for conservative estimates; it over-charges tiny
decode messages ~6× (e.g. a 64-layer qwen3 decode TP all-reduce on 8×NVLink drops
from ~13 ms to ~2 ms). Calibrate the per-collective latency directly with
`engine.tp_allreduce_latency_us`.

**MoE expert-parallel comm uses a DeepEP model** (`engine.moe_comm_backend`,
default `"deepep"`): decode uses low-latency RDMA kernels overlapped with compute
(`deepep_overlap_frac`, default 0.8) so EP comm is mostly hidden; prefill uses
high-throughput kernels (bandwidth-bound, fp8 dispatch + bf16 combine). Set
`"naive_all2all"` for the legacy collective. Params (`deepep_intra_bw_gbps`,
`deepep_rdma_bw_gbps`, `deepep_ll_latency_us`) are calibratable. The dispatch/combine
volume is **per-GPU** (`tokens/ep · topk · hidden`), since an all-to-all is sharded
across the `ep` ranks — omitting the `/ep` factor over-charges prefill EP comm by ~`ep`.
With both models, decode comm is realistic; at large batch / cross-node EP it is
*bandwidth*-bound (genuine dispatch volume) rather than latency-bound.

**Per-device weights.** Attention weight bytes come from the same per-device
projection shapes the GEMM model uses (MLA/DSV4 LoRA, GQA), so the *replicated* LoRA
down-projections are not TP-sharded and DSV4 uses its LoRA shapes. A sub-byte
`weight_dtype` (fp4) quantizes only the MoE experts; attention/dense/router/LM-head
weights stay at the base (bf16) dtype.

## Metrics

`analysis()` returns a dict: `ttft_ms`/`tpot_ms`/`itl_ms` (mean + p50/p90/p99),
`throughput_tokens_per_s`, `goodput_tokens_per_s`, `request_throughput_per_s`,
`mbu`, `mfu`, `weight_gb_per_device`, `kv_cache_gb_per_device`,
`max_concurrent_seqs`, `num_kv_pages`. `simulate(path)` writes a Chrome trace
with `prefill_chunk` / `decode_step` / `mixed` slices.

- **MBU** is utilization of the *theoretical* peak HBM bandwidth (no efficiency
  derate). **MFU** prices attention at the sparse cap the cost kernel models (DSA /
  DSV4 attend to ~`index_topk`, not the dense context), and uses the pool's own mesh
  (correct for the PD decode pool).
- **PD disaggregation** runs the decode pool **decode-only**: requests arrive already
  prefilled (KV transferred in) and only decode iterations run — no chunked-prefill
  interference — so TPOT isolates pure decode (e.g. DSv4-Pro ~13 ms vs ~30 ms unified).

## Calibration (important)

The inference kernel constructs the **same `shape_desc` keys** the system's
measured tables use (`matmul`: `b=.., m=tokens, k=.., n=.., layout=TN, ...`;
`group_matmul`: `ng=.., M=tokens/expert, N=.., K=.., ...`; `sdp_fwd`: `batch=..,
seq_len=.., head_num=.., kv_head_num=.., qk_head_dim=.., v_head_dim=..`). So a
**prefill** whose shape was measured **hits** the `accurate_efficient_factor`
table (e.g. qwen3-32b prefill@4096 on B200 uses the measured sdp factor 0.87, not
the scalar 0.71), and every miss is recorded with a well-formed key.

But SimuMax's per-shape GEMM tables were tuned for **training** shapes (large
batches, full sequences). **Decode** shapes (q_len=1, tiny per-expert M) are not in
the tables, so they fall back to the scalar efficiency. The two collective models
are now decode-aware: MoE EP all-to-all uses the DeepEP model and TP all-reduce
uses the `low_latency` model (both above), so decode comm is no longer dominated by
the training-tuned collective latency. Also: decode is memory-bound, so the
roofline picks the memory term — a *compute* efficiency override only matters for
compute-bound prefill. Calibration hooks:

- `engine.tp_comm_backend` (`low_latency`/`collective`) + `tp_allreduce_latency_us`:
  TP all-reduce decode latency model.
- `engine.moe_comm_backend` + `deepep_*` params: MoE expert-parallel comm model.
- `engine.decode_efficiency_overrides`: `{shape_desc: efficiency_factor}` keyed by
  the exact shape_desc the kernel emits (measured decode GEMM/attention efficiency).
- `engine.comm_latency_scale`: scale per-iteration comm time (TP all-reduce + EP)
  to match real interconnect / kernels.

Until calibrated against real vLLM/SGLang/TRT-LLM runs, trust the **relative**
feature comparisons (FP8 vs bf16, MTP on/off, PD on/off, batch sweeps) rather
than absolute numbers. Calibrate decode shapes by extending the
`simu_tools/efficency_test/` workflow with q_len=1 / small-batch / large-kv
measurements.

## Models

`configs/models/deepseekv4.json` and `configs/models/glm5.json` carry the real
architectures pulled from HuggingFace:
- **`deepseekv4`** = `deepseek-ai/DeepSeek-V4-Pro` (`DeepseekV4ForCausalLM`,
  1.6T total / 49B active, FP4 experts, 1M context). Hybrid CSA+HCA attention
  (`sparse_attention = {type:"dsv4_hybrid", compress_ratios, index_topk,
  index_n_heads, index_head_dim, sliding_window}`) — modeled by the cost kernel
  (see the attention section).
- **`deepseekv4-flash`** = `deepseek-ai/DeepSeek-V4-Flash` (284B / 13B active, FP4,
  43 layers, `index_topk=512`) — same hybrid attention, fits a single 8×B200 node
  (`configs/inference/dsv4_flash_chunked_cb.json`, `examples/infer_dsv4_flash.py`).
- **`glm5`** = `zai-org/GLM-5` (`GlmMoeDsaForCausalLM`: MLA + MoE + V3.2-style DSA +
  MTP, ~769B / 38B active).

New optional `ModelConfig` fields (`mtp_module_num`, `sparse_attention`,
`o_lora_rank`, `o_groups`, `partial_rotary_factor`, …) are additive and default to
training behavior, so adding/adjusting model JSONs is safe. Note: V4's GEMM/output
LoRA (`wq_a/wq_b`, `wo_a/wo_b`, `o_groups`) and FP4 experts are approximated on the
GEMM side; the modeling focus is the hybrid sparse-attention compute + KV cache.
