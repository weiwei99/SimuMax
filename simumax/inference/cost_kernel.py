"""InferenceCostKernel — per-iteration forward cost for inference serving.

This bridges the inference configs to SimuMax's existing per-operator cost
primitives. It reuses, unchanged:
  * the generalized attention leaves (``CoreAttention`` / ``MLACoreAttention``)
    for attention FLOPs (q_len != kv_len, validated in test_attention_qlen_kvlen),
  * ``ModelConfig`` element-count properties for GEMM / MoE FLOPs and weights,
  * ``ModelConfig.kv_cache_bytes_per_token`` as the single source of truth for
    the KV-cache read (MLA latent vs GQA per-head), and
  * the ``SystemConfig`` roofline (``compute_op_accuracy_time`` /
    ``compute_mem_access_time`` / ``compute_end2end_time``) and comm model
    (``compute_net_op_time``).

The kernel exposes ``iteration_cost(batch)`` returning the wall time (ms) of one
forward iteration over a mixed prefill+decode batch, plus a per-component
breakdown. ``model_info`` exposes the per-device weight footprint that the KV
manager subtracts from HBM.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from simumax.core.config import ModelConfig, SystemConfig
from simumax.inference.config import MeshConfig, EngineConfig, _elem_size


# --------------------------------------------------------------------------- #
# Batch description handed to the kernel each iteration                        #
# --------------------------------------------------------------------------- #
@dataclass
class IterationBatch:
    """One scheduler iteration's token composition.

    prefill_groups: list of ``(q_len, kv_len)`` — one per (chunk of a) prefilling
        sequence. ``q_len`` is the chunk token count, ``kv_len`` the context it
        attends to (prior cache + this chunk).
    decode_kv_lens: list of ``kv_len`` — one per decoding sequence; each emits
        ``decode_q_len`` query tokens (1, or draft_depth+1 for MTP verify).
    num_output_positions: positions producing logits through the LM head.
    """

    prefill_groups: List[Tuple[int, int]] = field(default_factory=list)
    decode_kv_lens: List[int] = field(default_factory=list)
    decode_q_len: int = 1
    num_output_positions: int = 0

    @property
    def prefill_tokens(self) -> int:
        return sum(q for q, _ in self.prefill_groups)

    @property
    def decode_tokens(self) -> int:
        return len(self.decode_kv_lens) * self.decode_q_len

    @property
    def total_tokens(self) -> int:
        return self.prefill_tokens + self.decode_tokens

    @property
    def is_empty(self) -> bool:
        return not self.prefill_groups and not self.decode_kv_lens


@dataclass
class CostBreakdown:
    total_ms: float = 0.0
    attn_ms: float = 0.0
    dense_gemm_ms: float = 0.0
    moe_gemm_ms: float = 0.0
    lm_head_ms: float = 0.0
    comm_ms: float = 0.0
    mtp_draft_ms: float = 0.0
    kv_read_bytes: float = 0.0
    weight_read_bytes: float = 0.0
    fallback_ops: int = 0

    def as_dict(self) -> Dict[str, float]:
        return {
            "total_ms": self.total_ms,
            "attn_ms": self.attn_ms,
            "dense_gemm_ms": self.dense_gemm_ms,
            "moe_gemm_ms": self.moe_gemm_ms,
            "lm_head_ms": self.lm_head_ms,
            "comm_ms": self.comm_ms,
            "mtp_draft_ms": self.mtp_draft_ms,
            "kv_read_bytes": self.kv_read_bytes,
            "weight_read_bytes": self.weight_read_bytes,
            "fallback_ops": self.fallback_ops,
        }


class InferenceCostKernel:
    def __init__(
        self,
        model: ModelConfig,
        mesh: MeshConfig,
        engine: EngineConfig,
        system: SystemConfig,
    ) -> None:
        self.model = model
        self.mesh = mesh
        self.engine = engine
        self.system = system
        self.strategy = mesh.to_strategy(seq_len=max(1, engine.chunk_size))

        self.tp = max(1, mesh.tp_size)
        self.ep = max(1, mesh.ep_size)
        self.etp = max(1, mesh.etp_size)
        self.w_elem = _elem_size(engine.weight_dtype)
        self.act_elem = _elem_size(engine.act_dtype)
        self.kv_elem = _elem_size(engine.kv_cache_dtype)
        # A sub-byte weight dtype (fp4) quantizes only the MoE experts (the bulk of the
        # params); attention/dense/shared/router/LM-head weights stay at the base dtype
        # (activation precision, typically bf16). fp8/bf16 quantize the whole model.
        self.base_w_elem = self.w_elem if self.w_elem >= 1.0 else self.act_elem
        self.is_moe = (model.expert_num or 1) > 1
        self.moe_layers = max(0, (model.layer_num or 0) - (model.dense_layers or 0))
        self.dense_layers = model.dense_layers or 0

        self._fallback_ops = 0
        self._overrides = engine.decode_efficiency_overrides or {}
        # DSA active only if the model declares it AND the engine doesn't disable it
        self._dsa = bool(self.model.is_dsa and engine.model_sparse_attention)

        # cache per-device weight footprint (bytes) once
        self._weight_bytes = self._compute_weight_bytes()

    # ------------------------------------------------------------------ #
    # construction helpers                                               #
    # ------------------------------------------------------------------ #
    def _mlp_dense_elements(self) -> float:
        f = 3 if self.model.use_swiglu else 2
        return f * self.model.hidden_size * (self.model.intermediate_size or self.model.moe_ffn_hidden_size)

    def _shared_expert_elements(self) -> float:
        if not self.model.moe_shared_expert_intermediate_size:
            return 0.0
        f = 3 if self.model.use_swiglu else 2
        return f * self.model.hidden_size * self.model.moe_shared_expert_intermediate_size

    def _compute_weight_bytes(self) -> float:
        """Per-device weight bytes read once per decode iteration.

        Attention weights come from the same per-device projection shapes the GEMM
        model uses (``_attn_proj_gemms``), so MLA / DSV4 LoRA and GQA stay consistent
        and the *replicated* LoRA down-projections are NOT TP-sharded. Quantization is
        applied per component: experts at the (possibly sub-byte) weight dtype, the
        rest at the base dtype (see ``base_w_elem``)."""
        m = self.model
        # attention: per-device LoRA/GQA projection elements (down-projs replicated)
        attn_w = sum(k * n * count for (k, n, count) in self._attn_proj_gemms())
        dense_w = self.dense_layers * self._mlp_dense_elements() / self.tp
        shared_w = self.moe_layers * self._shared_expert_elements() / self.tp
        router_w = self.moe_layers * (m.hidden_size * (m.expert_num or 1)) if self.is_moe else 0
        lm_head_w = m.vocab_elements / self.tp
        base_bytes = (attn_w + dense_w + shared_w + router_w + lm_head_w) * self.base_w_elem
        # MoE experts: local experts per device, each sharded by expert-TP, at weight dtype
        local_experts = (m.expert_num / self.ep) if self.is_moe else 0
        expert_bytes = self.moe_layers * local_experts * m.mlp_elements / self.etp * self.w_elem
        return base_bytes + expert_bytes

    @property
    def model_info(self) -> Dict[str, float]:
        return {
            "weight_bytes_per_device": self._weight_bytes,
            "kv_bytes_per_token": self.model.kv_cache_bytes_per_token(
                tp_size=self.tp, kv_cache_dtype=self.engine.kv_cache_dtype
            ),
        }

    # ------------------------------------------------------------------ #
    # roofline / comm helpers                                            #
    # ------------------------------------------------------------------ #
    def _matmul_op(self, grouped: bool) -> str:
        ops = self.system.accelerator.op
        if self.engine.weight_dtype == "fp8":
            cand = "fp8_group_matmul" if grouped else "fp8_matmul"
            op = ops.get(cand)
            # only use the fp8 compute op if the system actually characterizes it
            # (some machine configs leave fp8 efficiency at 0); otherwise fall back
            # to bf16 compute efficiency — fp8's memory benefit still applies via w_elem.
            if op is not None and getattr(op, "efficient_factor", 0):
                return cand
        return "group_matmul" if grouped else "matmul"

    # --- shape_desc builders (match the formats the system's measured tables are keyed by) ---
    def _matmul_shape(self, m: int, k: int, n: int, b: int = 1) -> str:
        return (f"b={int(b)}, m={int(m)}, k={int(k)}, n={int(n)}, "
                f"layout=TN, accumulate=False, out_dtype=bf16")

    def _group_shape(self, ng: int, tokens_per_expert: int, n: int, k: int) -> str:
        dt = "fp8" if self.strategy.fp8 else "bf16"
        mg = "bf16" if self.strategy.grad_reduce_in_bf16 else "fp32"
        return (f"ng={int(ng)}, M={int(tokens_per_expert)}, N={int(n)}, K={int(k)}, "
                f"dtype={dt}, out_dtype=bf16, main_grad_dtype={mg}, "
                f"stage=fwd, grad=False, accumulate=False, use_split_accumulator=False, single_output=True")

    def _sdp_shape(self, batch: int, seq_len: int) -> str:
        m = self.model
        hn = int(m.head_num / self.tp)
        kvh = max(1, int(m.kv_head_num / self.tp))
        qk = int(m.head_size)
        vd = int(m.v_head_dim or m.head_size)
        contig = False if "s5000" in (self.system.sys_name or "") else True
        return (f"batch={int(batch)}, seq_len={int(seq_len)}, head_num={hn}, "
                f"kv_head_num={kvh}, qk_head_dim={qk}, v_head_dim={vd}, qkv_contiguous={contig}")

    def _op_time(self, op_name: str, flops: float, mem_bytes: float, shape_desc: str = "") -> float:
        """Roofline time (ms) for one (lumped) op: max(compute, memory)."""
        compute_t = 0.0
        if flops:
            if shape_desc and shape_desc in self._overrides:
                # honor a calibrated decode efficiency factor
                factor = self._overrides[shape_desc]
                op = self.system.accelerator.op.get(op_name)
                tflops = op.tflops if op is not None else 1.0
                compute_t = flops / (tflops * 1e12 * factor) * 1e3 if factor else 0.0
            else:
                self._fallback_ops += 1
                op = self.system.accelerator.op.get(op_name)
                # guard against uncharacterized ops (efficient_factor==0) -> memory-bound
                if op is not None and getattr(op, "efficient_factor", 0) and op.tflops:
                    compute_t = self.system.compute_op_accuracy_time(op_name, flops, shape_desc=shape_desc)
        mem_t = self.system.compute_mem_access_time("default", mem_bytes)
        return self.system.compute_end2end_time(compute_time=compute_t, mem_time=mem_t)

    def _resolve_net(self, net_field: str, group_size: int) -> Optional[str]:
        nets = self.system.networks
        if net_field and net_field != "auto" and net_field in nets:
            return net_field
        if group_size > self.system.num_per_node and "inter_node" in nets:
            return "inter_node"
        # intra-node: prefer a width-matched pcie net, then a high-bw intra net
        for cand in (f"intra_node_pcie_{group_size}x", "high_intra_node", "intra_node_pcie_8x", "low_intra_node"):
            if cand in nets:
                return cand
        for k in nets:
            if "intra" in k:
                return k
        return next(iter(nets), None)

    def _comm_call(self, op_name: str, size_bytes: float, group_size: int, net_field: str, stage: str) -> float:
        if group_size <= 1 or size_bytes <= 0:
            return 0.0
        net = self._resolve_net(net_field, group_size)
        if net is None:
            return 0.0
        return self.system.compute_net_op_time(
            op_name, size_bytes, comm_num=group_size, net=net, comm_stage=stage, strategy=self.strategy
        )

    # ------------------------------------------------------------------ #
    # attention (reuses the generalized leaf for FLOPs)                  #
    # ------------------------------------------------------------------ #
    def _attn_group(self, count: int, q_len: int, kv_len: int, is_decode: bool) -> Dict[str, float]:
        """Per-layer attention FLOPs + KV-read bytes for one (q_len,kv_len) group.

        Models MLA absorb (decode) vs non-absorb (prefill) and DSA sparse attention:
        - MLA decode = absorb: attend in latent space (kv_lora_rank contraction),
          read only the compressed latent.
        - MLA prefill = non-absorb: decompress latent -> full per-head K/V, dense
          attention (head_size contraction); materializes per-head K/V (large IO).
        - DSA: main attention only attends to top-`index_topk` (eff_kv capped); a
          lightning indexer scores the full context (cheap, fp8).
        """
        m = self.model
        hn = m.head_num / self.tp
        eff_kv = min(kv_len, m.dsa_index_topk) if self._dsa else kv_len
        # The triangular (causal) 0.5 discount applies ONLY to dense, uncapped prefill
        # self-attention. Decode (q_len=1) and sparse/capped attention (eff_kv < kv_len)
        # attend to the full per-query key set, so they get no 0.5 discount.
        if is_decode:
            causal_main = 1.0
        else:
            causal_main = 0.5 if eff_kv >= kv_len else 1.0
        causal_index = 1.0 if is_decode else 0.5  # the indexer scores the full (triangular) context

        if m.attention_type == "mla":
            latent = m.kv_lora_rank + (m.qk_pos_emb_head_dim or 0)
            if is_decode:  # absorb
                main_flops = causal_main * 2 * (2 * count * hn * latent * q_len * eff_kv)
                main_kv_read = count * eff_kv * latent * self.kv_elem
                absorb = True
            else:          # non-absorb (prefill)
                qk = m.qk_head_dim or m.head_size
                rope = m.qk_pos_emb_head_dim or 0
                # Decompress the CACHED context latent -> per-head K/V. The new q_len
                # tokens' latent->K/V up-projection is already priced as a projection
                # GEMM (_attn_proj_gemms), so only (eff_kv - q_len) cached positions are
                # decompressed here; the decompression is a per-token projection (not
                # triangular -> no causal discount).
                ctx = max(0, eff_kv - q_len)
                decompress = 2 * count * ctx * m.kv_lora_rank * hn * (qk + m.v_head_dim)
                # Q@K contracts over (qk + rope) decoupled-RoPE dim, P@V over v_head_dim
                score = causal_main * 2 * count * hn * q_len * eff_kv * ((qk + rope) + m.v_head_dim)
                main_flops = decompress + score
                main_kv_read = count * eff_kv * hn * (m.head_size + m.v_head_dim) * self.kv_elem
                absorb = False
        else:              # MHA / GQA
            main_flops = causal_main * 2 * (2 * count * hn * m.head_size * q_len * eff_kv)
            kv_heads = m.kv_head_num / self.tp
            main_kv_read = count * eff_kv * 2 * kv_heads * m.head_size * self.kv_elem
            absorb = False

        indexer_flops = indexer_read = 0.0
        if self._dsa:
            # lightning indexer scores ALL kv_len tokens (fp8, small head dim); its heads
            # are TP-sharded like the main attention heads.
            idx_heads = m.dsa_index_n_heads / self.tp
            indexer_flops = causal_index * 2 * count * idx_heads * m.dsa_index_head_dim * q_len * kv_len
            indexer_read = count * kv_len * m.dsa_index_head_dim * 1  # fp8 index keys
        return {
            "eff_kv": eff_kv, "absorb": absorb,
            "main_flops": main_flops, "main_kv_read": main_kv_read,
            "indexer_flops": indexer_flops, "indexer_read": indexer_read,
        }

    def _attn_v4_layer(self, count: int, q_len: int, kv_len: int,
                       compress_ratio: int, is_decode: bool) -> Dict[str, float]:
        """One DeepSeek-V4 attention layer (compressed MQA KV head, head_dim=512).

        compress_ratio selects the mode:
          0   -> sliding-window only (keys = window)
          4   -> CSA: gated-pool /4, lightning indexer selects top-index_topk of the
                 compressed entries, + sliding window
          128 -> HCA: gated-pool /128, dense over compressed entries + sliding window
        """
        m = self.model
        D = m.head_size                 # 512, the single compressed KV-head dim
        H = m.head_num / self.tp        # query heads on this device (1 replicated KV head)
        win = m.dsv4_sliding_window
        R = compress_ratio
        indexer_flops = indexer_read = 0.0
        capped = True   # window-only / CSA attend to a fixed per-query budget (not triangular)
        if not R:                                   # window-only
            keys = min(win, kv_len)
        elif R == 4:                                # CSA
            comp_len = math.ceil(kv_len / R)
            selected = min(m.dsv4_index_topk, comp_len)
            keys = min(win, kv_len) + selected
            idx_heads = m.dsv4_index_n_heads / self.tp   # indexer heads are TP-sharded
            indexer_flops = 2 * count * idx_heads * m.dsv4_index_head_dim * q_len * comp_len
            indexer_read = count * comp_len * m.dsv4_index_head_dim * 1  # fp8 index keys
        else:                                       # HCA (dense over the growing compressed stream)
            comp_len = math.ceil(kv_len / R)
            keys = min(win, kv_len) + comp_len
            capped = False
        # causal 0.5 only for the dense (HCA) prefill mode; window-only/CSA are capped,
        # decode attends to the full key set.
        causal_main = 1.0 if (is_decode or capped) else 0.5
        causal_index = 1.0 if is_decode else 0.5
        main_flops = causal_main * 2 * (2 * count * H * D * q_len * keys)   # MQA: H query heads, two bmm
        main_kv_read = count * keys * D * self.kv_elem
        return {"keys": keys, "main_flops": main_flops, "main_kv_read": main_kv_read,
                "indexer_flops": indexer_flops * causal_index, "indexer_read": indexer_read}

    def _attn_time_v4(self, batch: IterationBatch) -> float:
        """DeepSeek-V4: attention is per-layer heterogeneous, so sum over compress_ratios
        (one entry per layer). Within each layer-mode, prefill chunks are priced per
        group while the decode batch is a single varlen kernel — its per-context work is
        aggregated and the roofline + launch floor is paid once per layer (not once per
        distinct context)."""
        m = self.model
        head_num_pd = m.head_num / self.tp
        pf_groups: Dict[Tuple[int, int], int] = {}
        for q_len, kv_len in batch.prefill_groups:
            pf_groups[(q_len, kv_len)] = pf_groups.get((q_len, kv_len), 0) + 1
        dec_groups: Dict[int, int] = {}
        for kv_len in batch.decode_kv_lens:
            dec_groups[kv_len] = dec_groups.get(kv_len, 0) + 1
        dec_q = batch.decode_q_len

        total_ms = 0.0
        kv_read_total = 0.0
        for r in m.dsv4_compress_ratios:
            # prefill chunks: per group for this layer-mode
            for (q_len, kv_len), count in pf_groups.items():
                g = self._attn_v4_layer(count, q_len, kv_len, r, is_decode=False)
                act_bytes = 2 * count * head_num_pd * q_len * m.head_size * self.act_elem
                total_ms += self._op_time("sdp_fwd", g["main_flops"], act_bytes + g["main_kv_read"],
                                          shape_desc=self._sdp_shape(count, g["keys"]))
                if g["indexer_flops"]:
                    total_ms += self._op_time(self._matmul_op(grouped=False),
                                              g["indexer_flops"], g["indexer_read"])
                kv_read_total += g["main_kv_read"] + g["indexer_read"]
            # decode batch: aggregate per-context work into one kernel for this layer-mode
            if dec_groups:
                tot_flops = tot_kv = tot_idx_flops = tot_idx_read = 0.0
                total_count = 0
                rep_keys = 0
                for kv_len, count in dec_groups.items():
                    g = self._attn_v4_layer(count, dec_q, kv_len, r, is_decode=True)
                    tot_flops += g["main_flops"]
                    tot_kv += g["main_kv_read"]
                    tot_idx_flops += g["indexer_flops"]
                    tot_idx_read += g["indexer_read"]
                    total_count += count
                    rep_keys = max(rep_keys, int(g["keys"]))
                    kv_read_total += g["main_kv_read"] + g["indexer_read"]
                act_bytes = 2 * total_count * head_num_pd * dec_q * m.head_size * self.act_elem
                total_ms += self._op_time("sdp_fwd", tot_flops, act_bytes + tot_kv,
                                          shape_desc=self._sdp_shape(total_count, rep_keys))
                if tot_idx_flops:
                    total_ms += self._op_time(self._matmul_op(grouped=False),
                                              tot_idx_flops, tot_idx_read)
        self._last_kv_read = kv_read_total
        return total_ms

    def _attn_time(self, batch: IterationBatch) -> float:
        """Per-iteration attention time = per-layer roofline x layers.

        Prefill chunks are priced per (q_len, kv_len) group (few groups, compute-bound).
        Decode sequences — even with *different* context lengths — are a single varlen
        flash-decode / paged-attention kernel per layer, so their per-context work is
        AGGREGATED and the roofline + launch floor is paid ONCE per layer (not once per
        distinct context, which would multiply the floor by the batch size)."""
        if self.model.is_dsv4:
            return self._attn_time_v4(batch)
        m = self.model
        head_num_pd = m.head_num / self.tp
        per_layer_ms = 0.0
        kv_read_total = 0.0

        # prefill: one priced op per (q_len, kv_len) group
        pf_groups: Dict[Tuple[int, int], int] = {}
        for q_len, kv_len in batch.prefill_groups:
            pf_groups[(q_len, kv_len)] = pf_groups.get((q_len, kv_len), 0) + 1
        for (q_len, kv_len), count in pf_groups.items():
            g = self._attn_group(count, q_len, kv_len, is_decode=False)
            act_bytes = 2 * count * head_num_pd * q_len * m.head_size * self.act_elem
            per_layer_ms += self._op_time("sdp_fwd", g["main_flops"],
                                          act_bytes + g["main_kv_read"],
                                          shape_desc=self._sdp_shape(count, g["eff_kv"]))
            if g["indexer_flops"]:
                per_layer_ms += self._op_time(self._matmul_op(grouped=False),
                                              g["indexer_flops"], g["indexer_read"])
            kv_read_total += (g["main_kv_read"] + g["indexer_read"]) * m.layer_num

        # decode: aggregate per-context work into ONE kernel per layer
        dec_groups: Dict[int, int] = {}
        for kv_len in batch.decode_kv_lens:
            dec_groups[kv_len] = dec_groups.get(kv_len, 0) + 1
        if dec_groups:
            q_len = batch.decode_q_len
            tot_flops = tot_kv = tot_idx_flops = tot_idx_read = 0.0
            total_count = 0
            rep_kv = 0
            for kv_len, count in dec_groups.items():
                g = self._attn_group(count, q_len, kv_len, is_decode=True)
                tot_flops += g["main_flops"]
                tot_kv += g["main_kv_read"]
                tot_idx_flops += g["indexer_flops"]
                tot_idx_read += g["indexer_read"]
                total_count += count
                rep_kv = max(rep_kv, int(g["eff_kv"]))
                kv_read_total += (g["main_kv_read"] + g["indexer_read"]) * m.layer_num
            act_bytes = 2 * total_count * head_num_pd * q_len * m.head_size * self.act_elem
            per_layer_ms += self._op_time("sdp_fwd", tot_flops, act_bytes + tot_kv,
                                          shape_desc=self._sdp_shape(total_count, rep_kv))
            if tot_idx_flops:
                per_layer_ms += self._op_time(self._matmul_op(grouped=False),
                                              tot_idx_flops, tot_idx_read)
        self._last_kv_read = kv_read_total
        return per_layer_ms * m.layer_num

    # ------------------------------------------------------------------ #
    # GEMM (projections, MLP, experts, LM head)                          #
    # ------------------------------------------------------------------ #
    def _attn_proj_gemms(self):
        """Per-device attention projection GEMMs as (K, N, num_layers) tuples."""
        m = self.model
        H = m.hidden_size
        tp = self.tp
        L = m.layer_num
        if m.attention_type == "mla":
            qk = m.qk_head_dim or m.head_size
            rope = m.qk_pos_emb_head_dim or 0
            vd = m.v_head_dim or m.head_size
            comps = []
            if m.q_lora_rank:
                comps += [(H, m.q_lora_rank, L), (m.q_lora_rank, m.head_num * (qk + rope) / tp, L)]
            else:
                comps += [(H, m.head_num * (qk + rope) / tp, L)]
            comps += [(H, m.kv_lora_rank + rope, L),
                      (m.kv_lora_rank, m.head_num * (qk + vd) / tp, L),
                      (m.head_num * vd / tp, H, L)]
            return comps
        if m.attention_type == "deepseek_v4":
            D = m.head_size
            return [(H, m.q_lora_rank, L), (m.q_lora_rank, m.head_num * D / tp, L),
                    (H, D, L),  # wkv: single compressed KV head
                    (m.head_num * D / tp, m.o_lora_rank or H, L),
                    (m.o_lora_rank or H, H, L)]  # output LoRA
        # MHA / GQA: fused QKV + output projection
        qkv_n = (m.head_num * m.head_size + 2 * m.kv_head_num * m.head_size) / tp
        return [(H, qkv_n, L), (m.head_num * m.head_size / tp, H, L)]

    def _mlp_gemms(self, kind: str):
        """Per-device dense/shared-MLP GEMMs as (K, N, count) tuples. kind in {dense, shared}."""
        m = self.model
        H = m.hidden_size
        f = 2 if m.use_swiglu else 1
        if kind == "dense":
            if not self.dense_layers:
                return []
            inter, count = (m.intermediate_size or m.moe_ffn_hidden_size), self.dense_layers
        else:  # shared expert
            if not (self.is_moe and m.moe_shared_expert_intermediate_size):
                return []
            inter, count = m.moe_shared_expert_intermediate_size, self.moe_layers
        return [(H, f * inter / self.tp, count), (inter / self.tp, H, count)]

    def _gemm_time(self, batch: IterationBatch) -> Tuple[float, float, float]:
        m = self.model
        H = m.hidden_size
        tokens = batch.total_tokens
        w = self.w_elem
        self._gemm_weight_bytes = 0.0

        def matmul_comp(mm, k, n, count):
            # non-expert (attention/dense/shared/router/LM-head) weights at the base dtype
            if min(mm, k, n, count) <= 0:
                return 0.0
            flops = count * 2 * mm * n * k
            weight = count * n * k * self.base_w_elem
            act = count * mm * (k + n) * self.act_elem
            self._gemm_weight_bytes += weight
            return self._op_time(self._matmul_op(grouped=False), flops, weight + act,
                                 shape_desc=self._matmul_shape(mm, k, n))

        dense_ms = 0.0
        # attention projections + dense/shared MLP (all matmul, lumped only over identical shapes)
        for (k, n, count) in self._attn_proj_gemms() + self._mlp_gemms("dense") + self._mlp_gemms("shared"):
            dense_ms += matmul_comp(tokens, k, n, count)
        # MoE router
        if self.is_moe and self.moe_layers > 0:
            dense_ms += matmul_comp(tokens, H, m.expert_num, self.moe_layers)
        # LM head (only output positions produce logits)
        lm_ms = matmul_comp(batch.num_output_positions, H, math.ceil(m.vocab_size / self.tp), 1)

        # MoE expert grouped GEMM (gate/up + down)
        moe_ms = 0.0
        if self.is_moe and self.moe_layers > 0:
            ng = m.expert_num / self.ep
            tpe = tokens * (m.topk or 1) / m.expert_num   # tokens per expert
            f = 2 if m.use_swiglu else 1
            moe_ffn = m.moe_ffn_hidden_size
            for (k, n) in [(H, f * moe_ffn / self.etp), (moe_ffn / self.etp, H)]:
                if min(ng, tpe, k, n) <= 0:
                    continue
                flops = self.moe_layers * 2 * ng * tpe * n * k
                weight = self.moe_layers * ng * n * k * w
                act = self.moe_layers * ng * tpe * (k + n) * self.act_elem
                self._gemm_weight_bytes += weight
                moe_ms += self._op_time(self._matmul_op(grouped=True), flops, weight + act,
                                        shape_desc=self._group_shape(ng, tpe, n, k))
        self._last_weight_bytes = self._gemm_weight_bytes
        return dense_ms, moe_ms, lm_ms

    # ------------------------------------------------------------------ #
    # communication (TP all-reduce, EP all2all)                         #
    # ------------------------------------------------------------------ #
    def _ep_within_node(self) -> bool:
        return (self.ep * self.etp) <= self.system.num_per_node

    def _ep_comm_time(self, batch: IterationBatch) -> float:
        """MoE expert-parallel (dispatch+combine) time, via DeepEP or naive all2all."""
        m = self.model
        if not (self.is_moe and self.ep > 1 and self.moe_layers > 0):
            return 0.0
        topk = m.topk or 1
        e = self.engine

        def bytes_for(tok):
            # Per-GPU all-to-all volume on the critical path, per MoE layer: an EP
            # dispatch/combine is sharded across the ``ep`` ranks, so each GPU's NIC
            # carries only ~tok/ep of the routed token-copies (fp8 dispatch + bf16
            # combine). Omitting the /ep factor over-charges prefill EP comm ~ep-x.
            return topk * (tok / self.ep) * m.hidden_size * (1 + 2)

        if getattr(e, "moe_comm_backend", "deepep") == "deepep":
            t = 0.0
            # prefill -> normal high-throughput kernels (bandwidth-bound)
            if batch.prefill_tokens:
                bw = e.deepep_intra_bw_gbps if self._ep_within_node() else e.deepep_rdma_bw_gbps
                t += self.moe_layers * bytes_for(batch.prefill_tokens) / (bw * 1e9) * 1e3
            # decode -> low-latency pure-RDMA kernels, overlapped with compute (hook)
            if batch.decode_tokens:
                lat_ms = e.deepep_ll_latency_us / 1e3
                per_layer = 2 * lat_ms + bytes_for(batch.decode_tokens) / (e.deepep_rdma_bw_gbps * 1e9) * 1e3
                t += self.moe_layers * per_layer * (1.0 - e.deepep_overlap_frac)
            return t

        # legacy: naive all2all collective
        a2a = topk * batch.total_tokens * m.hidden_size * self.act_elem
        return self.moe_layers * 2 * self._comm_call("all2all", a2a, self.ep, self.mesh.ep_net, "ep")

    def _tp_allreduce_once(self, size_bytes: float) -> float:
        """One TP all-reduce time (ms) with a decode-aware latency model.

        The transfer term is the ring algorithmic-bandwidth volume
        (``2*(n-1)/n * size``) — identical to ``compute_net_op_time``. Only the
        latency term differs by backend:
          - "collective" (legacy): delegate to ``compute_net_op_time`` (naive ring
            ``base_latency*2(n-1)`` hops + eager kernel-launch ``fixed_latency``).
          - "low_latency" (default): ``ceil(log2 n)*base_latency`` — NVLS / tree
            in-network reduction depth — with NO eager launch cost (decode is
            CUDA-graph-captured). Calibratable via ``tp_allreduce_latency_us``.
        """
        if self.tp <= 1 or size_bytes <= 0:
            return 0.0
        net = self._resolve_net(self.mesh.tp_net, self.tp)
        if net is None:
            return 0.0
        if getattr(self.engine, "tp_comm_backend", "low_latency") != "low_latency":
            return self.system.compute_net_op_time(
                "all_reduce", size_bytes, comm_num=self.tp, net=net,
                comm_stage="tp", strategy=self.strategy)
        nd = self.system.networks[net]
        op = nd.op.get("all_reduce")
        scale = op.scale if op is not None else 2
        offset = op.offset if op is not None else -1
        eff = op.efficient_factor if (op is not None and op.efficient_factor is not None) \
            else nd.bandwidth.efficient_factor
        base_lat = (op.latency_us if (op is not None and op.latency_us is not None)
                    else nd.bandwidth.latency_us) or 0.0
        n = self.tp
        actual_size = size_bytes * scale * (1 + offset / n)  # = 2*(n-1)/n*size for all_reduce
        bw = nd.bandwidth.gbps
        transfer_ms = actual_size / (bw * 1024 ** 3 * max(eff, 1e-9)) * 1e3
        lat_us = self.engine.tp_allreduce_latency_us
        if lat_us is None:
            lat_us = base_lat * max(1, math.ceil(math.log2(n)))
        return transfer_ms + lat_us / 1e3

    def _tp_comm_time(self, batch: IterationBatch) -> float:
        """Per-iteration TP all-reduce time: 2 per layer (attn out + mlp out)."""
        if self.tp <= 1:
            return 0.0
        ar_size = batch.total_tokens * self.model.hidden_size * self.act_elem
        return self.model.layer_num * 2 * self._tp_allreduce_once(ar_size)

    def _total_comm_time(self, batch: IterationBatch) -> float:
        total = self._tp_comm_time(batch)        # TP all-reduce (decode-aware)
        total += self._ep_comm_time(batch)       # MoE expert-parallel (DeepEP / naive)
        return total * getattr(self.engine, "comm_latency_scale", 1.0)

    # ------------------------------------------------------------------ #
    # public entry                                                       #
    # ------------------------------------------------------------------ #
    def _mtp_draft_ms(self, batch: IterationBatch) -> float:
        """MTP / speculative draft-generation cost for the decoding sequences.

        The model's MTP module (``mtp_layer_num`` transformer layers) is run
        ``draft_depth`` times (one proposed token each, q_len=1) before the verify
        pass. We price it as a q_len=1 decode of the whole model scaled to the MTP
        module's layer fraction, repeated draft_depth times — i.e. ~draft_depth
        extra transformer layers of decode work (small vs the layer_num verify pass).
        """
        e = self.engine
        if not (e.enable_mtp and batch.decode_kv_lens):
            return 0.0
        m = self.model
        layers_frac = max(1, (m.mtp_layer_num or 1)) / max(1, m.layer_num)
        q1 = IterationBatch(decode_kv_lens=list(batch.decode_kv_lens), decode_q_len=1,
                            num_output_positions=len(batch.decode_kv_lens))
        base = self._attn_time(q1) + sum(self._gemm_time(q1)) + self._total_comm_time(q1)
        return base * layers_frac * e.draft_depth

    def iteration_cost(self, batch: IterationBatch) -> CostBreakdown:
        bd = CostBreakdown()
        if batch.is_empty:
            return bd
        self._last_kv_read = 0.0
        self._last_weight_bytes = 0.0
        self._fallback_ops = 0

        bd.attn_ms = self._attn_time(batch)
        bd.dense_gemm_ms, bd.moe_gemm_ms, bd.lm_head_ms = self._gemm_time(batch)
        bd.comm_ms = self._total_comm_time(batch)
        # capture main-pass telemetry before the draft pass overwrites the scratch fields
        bd.kv_read_bytes = getattr(self, "_last_kv_read", 0.0)
        bd.weight_read_bytes = getattr(self, "_last_weight_bytes", 0.0)
        bd.mtp_draft_ms = self._mtp_draft_ms(batch)
        bd.fallback_ops = self._fallback_ops
        bd.total_ms = (bd.attn_ms + bd.dense_gemm_ms + bd.moe_gemm_ms
                       + bd.lm_head_ms + bd.comm_ms + bd.mtp_draft_ms)
        return bd
