# KV Cache Compression for 1M-Token Agent Workloads on Ascend

**The proposed extension of TurboQuant integrates E8 vector quantization with FlashKV for sparse attention.** The first priority is to restore task accuracy and agent completion rates within the memory budget. Decode optimization follows quality validation. Prefill optimization can proceed in parallel.

The original assignment covered scalar Lloyd–Max quantization. Beyond that scope, the author independently compared two lattice quantizers with scalar quantization, implemented an E8 prototype and evaluated it on selected LongBench v1 tasks. E8 preserved single-passage retrieval accuracy but lost 2.73 F1 points on multi-hop questions.

![Proposed KV cache architecture for prefill and sparse decoding](figures/EN/01-system.svg)

*Figure 1. TurboQuant provides rotation and paged storage. E8 reduces the encoded payload, leaving capacity for FlashKV to prepare pages before use. The sparse indexer determines the final attention set.*

### Deployment Objectives

At **1,048,576 tokens**, a single configuration must achieve **at least 4× compression** (peak KV memory **at most 25% of FP16**), retain **at least 99% of FP16 accuracy** on LongBench v2 and increase **full-model decode throughput by at least 10%**. No tested configuration has met all three targets together.

The preferred outcome is FP16 parity on both LongBench v2 and agent task completion. A missed constraint can cause an agent to modify the wrong file and validate an incorrect repository state. Aggregate benchmark accuracy alone cannot establish operational reliability.

---

## Retrieval Accuracy and Storage Efficiency

Fourfold compression allows four bits per coordinate, including metadata. The four-bit Lloyd–Max format (LM4) consumes this allowance before scales or buffers. LM3 accommodates scales, but phase error increases from 5.24° to 9.92°. At two bits, scalar Recall@128 falls to 43.75%.

![Nominal precision, effective storage and retrieval results for nine quantizer configurations](figures/EN/02-retrieval.svg)

*Figure 2. The 1M-token synthetic benchmark measures retrieval accuracy, phase error and mean rank. Storage ranges are estimates for GLM grouped-query attention with 128 coordinates per head. Lower phase error and rank indicate better performance.*

### Selection of the Gosset E8 Lattice

At two bits, E8 improves Recall@128 by **25 percentage points** over LM2 and matches LM3 with one-third fewer payload bits. Estimated storage including metadata is 2.50–3.00 bits per coordinate for E8 and 3.25–3.50 for LM3. Physical packing determines the realized savings.

The two-bit Leech L24 lattice achieves 75% recall. A 128-coordinate head accommodates 16 E8 blocks exactly, whereas five L24 blocks leave eight coordinates requiring separate handling. This layout favors E8 for the initial integration. Three-bit E8 provides a useful control because it matches LM4 recall, although the upper storage estimate leaves no capacity for a page pool.

**Source.** TurboQuant Deferred & Hybrid Paged KV-Cache Acceleration, §2.2. The comparison uses the primary Recall@128 values for all configurations.

---

## Quality Degradation in Multi-Hop QA

FP16, LM4 and E8 each answered all 200 English passage-retrieval items correctly on LongBench v1. Across three multi-hop subsets of 200 questions each, mean F1 reached **63.77 for FP16, 64.03 for LM4 and 61.04 for E8**.

![Multi-hop F1 scores and the effect of logit separation on softmax weights](figures/EN/03-quality.svg)

*Figure 3. MuSiQue and 2WikiMQA account for 89% of the total F1 loss. The lower panel illustrates the effect of the logit difference Δ on the leading softmax weight, 1 / (1 + exp(−Δ)).*

Across four English QA subsets, LM4 and FP16 both averaged approximately 61.74 F1. LM4 therefore provides a quality reference despite its storage overhead.

### Diagnostic Evaluation

Synthetic Spearman correlations of 0.993521 for E8 and 0.992616 for LM4 indicate similar ranking fidelity. Changes in attention weights or errors in reconstructed values may still affect multi-hop reasoning. The evaluation will compare logit differences, total attention weight on supporting passages and attention outputs under identical prefixes.

A separate Qwen3.5-9B experiment on five held-out documents illustrates the need for multiple metrics. With only keys quantized, Dense Cayley reduced logit MSE by 24.86% relative to Full Hadamard but increased attention-output MSE by 25.32%. This single-layer scalar INT2 result does not establish the cause of the E8 regression.

**Test conditions.** Report §2.1 covers Qwen3.5-27B-w8a8-mtp on Ascend 950PR with ACLGraph, 128-token pages and a 65,536-token window. LongBench v2 at 1M tokens and agent task completion require separate validation.

---

## Key and Value Precision Strategies

The proposed vLLM Ascend integration allows independent precision settings for keys and values. A fused kernel would combine rotation, encoding and page writes. Validation covers packed bytes and reconstructed vectors against a reference, followed by device memory measurements.

![Precision configurations, calibration requirements and quality evaluation](figures/EN/04-recovery.svg)

*Figure 4. Estimated storage per coordinate assumes equal key and value tensor sizes. K4V2 retains higher key precision. K2V2 provides more capacity for FlashKV, subject to quality recovery.*

The standalone implementation stores 64 rows of 256 coordinates in 4,352 bytes per tensor, or 2.125 bits per coordinate including the scale. The proposed 128-coordinate layout requires independent verification of metadata and allocation costs.

### Quality Recovery Sequence

**Precision selection.** K4V2 is the first candidate. The evaluation compares both configurations with FP16, LM4 and LM3 on MuSiQue and 2WikiMQA. Comparing K4V2 with K2V2 isolates the effect of key precision. Comparing K2V4 with K2V2 isolates the effect of value precision. HotpotQA provides confirmation. LSHT warrants a separate check given the decline from 53% to 50% with E8.

**Calibration requirements.** [KVarN](https://arxiv.org/abs/2606.03458) takes priority because it normalizes across tokens and channels without offline calibration. Its evaluation includes coefficient storage and runtime cost. A persistent quality gap would justify testing [OSCAR](https://arxiv.org/abs/2605.17757) on values with layer-specific calibration for each checkpoint. The quality benefit of either method on this E8 workload remains unverified.

---

## FlashKV for Sparse Decoding

FlashKV would predict page IDs for layer n from its previous token and a neighboring layer’s current selection. Shared IDs take priority. The scheduler skips resident pages and those already in flight. All key and value data come from layer n.

![NPU execution streams for direct reconstruction, page reuse and predictive prefetching](figures/EN/05-flashkv.svg)

*Figure 5. Downward arrows mark dispatch after selection. Upward arrows indicate readiness. Prefetching prepares C and unnecessarily processes X. Attention waits for D and uses exactly the selected pages A–D.*

### Evidence for Predictive Prefetching

Across 1,533 production traces, [MFlashKV §6](https://arxiv.org/html/2612.09588v1) found that consecutive steps reused about two-thirds of distinct blocks. [MSA2 §3.3](https://arxiv.org/html/2612.07395v1) measured over 60% adjacent-layer overlap with a 32K-token history, yet substituting another layer’s selection sharply reduced retrieval accuracy. This supports exact final selection. E8 latency on Ascend requires separate measurement.

Attention waits for pending writes and triggers reconstruction of missing pages. Comparison with direct reconstruction detects stale data and synchronization errors.

**Decode evaluation.** Tests compare prefetching 1, 2 and 4 layers ahead with direct reconstruction and reuse alone. Metrics cover readiness, stalls, wasted work, HBM traffic and peak memory. If perfect prediction misses 1.10× full-model throughput within budget, other operations require optimization.

---

## Memory Budget for Dequantized Pages

At 1M tokens, the GLM layout with equal K and V sizes contains 8,192 pages of 128 tokens per layer. One KV head with 128 coordinates per tensor occupies 512 MiB in FP16. Each effective bit per coordinate costs 32 MiB, yielding a total working memory limit of 128 MiB per head per layer.

![Estimated memory allocation and capacity for dequantized pages](figures/EN/06-memory.svg)

*Figure 6. The upper bars assume the higher metadata cost. Dark orange below indicates the remaining capacity under that assumption. Light orange indicates additional capacity at the lower cost. All values are analytical estimates.*

### Allocation Overhead and Capacity Constraints

Estimated compression before buffer allocation is **4.27–4.74× for K4V2** and **5.33–6.40× for K2V2**. An FP16 value page occupies 32 KiB and a complete KV pair occupies 64 KiB. K4V2 retains compressed keys. The pool holds additional copies of data already present in compressed history.

Pool sizing accounts for staging buffers, protected FP16 regions, alignment, allocator overhead, scratch space and normalization state. The example reserves a full-precision copy. Peak memory accounting includes page rounding and counts shared allocations once.

In the preliminary Qwen hybrid benchmark at batch size two, read volume fell from 2 GiB to 640 MiB, a 3.2× reduction in traffic. Peak allocation for the GLM layout requires direct measurement on the target device for both formats.

---

## Deferred KV Encoding During Prefill

FlashKV reduces repeated page reconstruction during decode. New context from tool calls still requires encoding during prefill. Optimizing this path is a separate engineering objective that can proceed alongside quality recovery.

**Feasibility.** For a fresh prompt, LM4 writes the cache before attention consumes the original K and V tensors. This independence permits evaluation of a separate NPU stream for rotation, quantization, packing and persistent writes. Potential overlap includes attention, projections, MLP execution and recurrent layers.

![Immediate and deferred writes under different resource constraints](figures/EN/07-prefill.svg)

*Figure 7. The first read depends on page completion. In B, independent computation covers the write. In C, contention leaves a residual wait. The schedules illustrate dependencies without a measured time scale.*

### Resource Contention and Execution Risks

The initial design uses page-aligned chunks, bounded full-precision staging and completion events for each write group. Later chunks, prefix reuse and incremental extensions may require immediate access to the new rows. These paths retain ordered writes, as does standalone E8 prefill, which reads encoded pages.

**Available compute and bandwidth limit overlap.** The native batch writer uses both Cube and Vector cores. Competition for these cores or HBM bandwidth can slow model execution, increase the write backlog and delay concurrent requests. Profiling must quantify residual waits at chunk boundaries and the transition to decode. Kernel fusion, layout improvements and graph replay remain independent options if overlap is limited.

---

## Validation and Acceptance Criteria

Deployment requires one configuration to meet all targets against FP16 with the same model, build, workload, visible context and generation settings. Recurring violations of task constraints or tool-use errors require further quality recovery before performance optimization.

**LongBench v2.** Paired runs use identical tokenization and truncation on the same [questions](https://github.com/THUDM/LongBench). The maximum relative loss is 1% (score ratio ≥ 0.99), with parity as the preferred outcome. Separate reporting of sample count and accuracy for inputs near 1M tokens distinguishes actual input length from the configured window.

**Agent tasks.** Paired runs start from identical repository states with the same tools and step budgets. Evaluation covers patch correctness, test results, compliance and completion rates. For tasks completed only by FP16, the analysis identifies the first divergent action. Latency metrics include time to first token (TTFT) after tool responses and total task duration.

### Ascend 950PR Performance Measurements

| Operation and workload | FP16 | TurboQuant |
|---|---:|---:|
| 9B attention kernel, 1M tokens, batch size 1 | 3,431.77 µs | 2,957.62 µs |
| Hybrid pipeline, 1M tokens, batch size 2 | 7,154.20 µs | 7,168.74 µs |
| 27B English retrieval, time per output token | 24.3 ms | 24.4 ms |
| 27B English retrieval, time to first token | 1.60 s | 75.46 s |

*Report §§3.1, A.2 and C.3. The attention kernel achieved a 1.16× speedup. The hybrid pipeline at batch size two was near parity. The 27B test comprised 200 sequential requests averaging 12,873 input tokens.*

### Prefill Performance and Mitigation

The **47.1× increase in mean TTFT** on English retrieval warrants immediate investigation. TurboQuant prefill attention runs outside full ACLGraph capture. Qwen3.5 recurrent layers can also restrict baseline capture. With only scatter and decode enabled, multi-token LM4 writes use the PyTorch reference path. Supported configurations have a native batch writer. The timings do not isolate graph overhead, writer selection or intrinsic quantization cost.

Profiling will compare eager and piecewise execution on identical chunks, then compare writers under fixed graph conditions. Deferred writes require comparison with the fastest immediate path, including cache and output verification, TTFT, prefill throughput, peak memory and interference under concurrency. Baseline measurements will inform quantitative prefill targets.
