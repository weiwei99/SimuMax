# 推理服务模拟（Inference Serving Simulation）

除训练外，SimuMax 现在可以模拟 **LLM 推理服务**：以请求级、continuous-batching
的方式建模推理引擎——请求到达、调度、批组成随时间变化、paged KV cache、准入/抢占——
并输出服务关心的指标：**TTFT、TPOT/ITL、吞吐（含 goodput）、KV 预算下的最大并发/容量**
（以及 MBU/MFU）。

它复用 SimuMax 既有的逐算子代价引擎作为 "cost kernel"，因此硬件 roofline、MLA/MoE
注意力、通信模型都与训练路径共享。**训练路径保持不变（字节级一致）。**

## 快速开始

```bash
PYTHONPATH=. python examples/infer_feature_compare.py   # 对比所有 feature
PYTHONPATH=. python examples/infer_dsv4_chunked_cb.py   # 单配置完整报告 + trace
```

```python
from simumax.inference import InferLLM
from simumax.utils import get_simu_model_config, get_simu_system_config, get_simu_inference_config

infer = InferLLM().configure(
    get_simu_model_config("deepseekv4"),
    get_simu_system_config("b200_bf16_ceperm"),
    get_simu_inference_config("dsv4_chunked_cb"),
)
metrics = infer.run().analysis()   # TTFT/TPOT/吞吐/MBU/最大并发 等
infer.simulate("tmp/dsv4")         # Chrome trace 时间线
```

## 三个输入

推理沿用 `model` 与 `system` 配置，新增 **`inference`** 配置（位于 `configs/inference/`）。
它不复用训练的 `strategy`（recompute/ZeRO/梯度累积等约束在推理无意义），而是携带一个
可复用的并行 `mesh`：`mesh / workload / engine / slo` 四块 + `kv_cache_mem_fraction`、
`max_model_len`。`MeshConfig.to_strategy()` 会构造一个推理安全的影子 `StrategyConfig`
（关闭 recompute/ZeRO/SP，`micro_batch_num=1`），从而让既有算子模块原样运行。

## 引擎 feature（均可开关、可对比）

- **Chunked prefill + continuous batching**：长 prefill 按 `chunk_size` 分块，与 decode
  token 混合到每次迭代的 `max_num_batched_tokens` 预算内；decode 优先以保护 TPOT。
- **PD 分离（prefill/decode disaggregation）**：`prefill_mesh` 与 `decode_mesh` 两个池；
  TTFT 在 prefill 池度量并加上经 `kv_transfer_link` 的 KV 传输代价，TPOT 在 decode 池度量。
- **MTP / 投机解码**：一次 verify 提议并校验 `draft_depth` 个 token；按几何接受率
  `acceptance_rate` 得到每次迭代有效 token 数 `1 + E[accepted]`，从而降低有效 TPOT。
- **量化**：`weight_dtype` 与 `kv_cache_dtype` ∈ {bf16, fp8, int8}。FP8/INT8 权重降低
  访存受限的 decode 时间；FP8/INT KV 减半每 token 的 KV 字节，提升 HBM 预算下的最大并发。

## 代价模型要点

- **注意力 `q_len ≠ kv_len`**：将训练注意力叶子从 `q_len==kv_len==seq_len` 推广为任意
  `(q_len, kv_len)`；当推理标注缺省（训练路径）时公式**字节级一致**（由
  `test_attention_qlen_kvlen.py`、`test_training_unchanged.py` 锁定）。
- **KV 显存**（`ModelConfig.kv_cache_bytes_per_token`，唯一真源）：MHA/GQA 为
  `2·kv_head_num/tp·head_size·layers·elem`；**MLA** 仅缓存压缩 latent +
  RoPE key：`(kv_lora_rank + qk_pos_emb_head_dim)·layers·elem`。
- **KV 容量/最大批**：`total_kv_bytes = mem_gbs·kv_cache_mem_fraction − 每卡权重字节`，
  按 `page_size` 分页，驱动准入/抢占与最大并发指标。MoE 需要专家并行才能放下，DSv4 模板用
  `ep_size=32`（DeepSeek-V4 约 671B）。
- **通信（decode 感知）**：TP all-reduce 用 `engine.tp_comm_backend`（默认 `low_latency`）：
  传输项为环算法带宽量 `2·(n−1)/n·size`，延迟项为 `⌈log₂ n⌉·base_latency`（NVLS/树状网内归约
  深度），且**不计**每次集合通信的 eager kernel 启动开销（decode 已被 CUDA Graph 捕获）。旧的
  `collective` 后端（朴素环 `2(n−1)` 跳 + eager 启动 `fixed_latency`）对极小 decode 消息高估约 6×，
  保留作保守估计；可用 `tp_allreduce_latency_us` 直接标定。MoE 专家并行通信用 DeepEP 模型
  （`engine.moe_comm_backend`，默认 `deepep`）：decode 用低延迟 RDMA 核与计算重叠
  （`deepep_overlap_frac`，默认 0.8），prefill 用高吞吐核（带宽受限，fp8 dispatch + bf16 combine），
  把 DSv4-Pro decode EP 通信从约 150ms 收到约 17ms。

## 标定（重要）

SimuMax 的逐 shape GEMM 效率表是按**训练** shape（大 batch、整序列）标定的；decode shape
（q_len=1、每专家极小 M）不在表内，回退到标量效率。两个集合通信模型现已 decode 感知（TP
all-reduce 的 `low_latency`、MoE EP 的 DeepEP），decode 通信不再被训练标定的集合延迟主导；
大 batch / 跨节点 EP 下 decode 通信是**带宽**受限（真实 dispatch 量），而非延迟受限。标定钩子：
`engine.tp_comm_backend`/`tp_allreduce_latency_us`（TP all-reduce 延迟）、
`engine.moe_comm_backend`+`deepep_*`（MoE EP 通信）、`engine.decode_efficiency_overrides`
（按 shape 注入实测 GEMM/注意力效率）、`engine.comm_latency_scale`（缩放每次迭代通信时间）。
在用真实 vLLM/SGLang/TRT-LLM 数据标定前，请相信**相对**对比，而非绝对数值。

详见英文版 [docs/inference.md](inference.md)。
