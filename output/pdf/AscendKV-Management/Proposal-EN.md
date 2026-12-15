# KV Cache Compression for 1M-Token Agent Workloads on Ascend

The objective is to serve longer agent sessions and more concurrent requests within fixed HBM capacity while preserving multi-step reasoning, reliable tool use and compliance with earlier instructions.

**At 1,048,576 tokens**, one configuration must deliver **at least 4× KV compression** (peak usage ≤25% of FP16), **at least 99% of FP16 accuracy on LongBench v2** and **at least 10% higher full-model decode throughput** than FP16.

Scalar TurboQuant misses the memory target because the LM4 payload consumes all four bits before scales, alignment and padding. Work on LM3 ended before completion because three-bit packing and alignment complicated implementation and risked slowing inference.

Beyond the original scalar assignment, the author independently evaluated lattice quantization and built an E8 prototype. On LongBench v1 it matched passage retrieval accuracy but lost 2.73 F1 points on multi-hop questions.

**Extend TurboQuant with E8 VQ, KVarN and FlashKV.** Two-bit E8 could free space for reconstructed pages. KVarN may recover reasoning quality without offline calibration, while FlashKV could raise decode throughput by reusing pages and preparing them ahead of demand.

![Proposed KV cache architecture for prefill and sparse decoding](figures/EN/01-system.svg)

*Figure 1. Proposed K2V2 architecture. The indexer retains final control of page selection. The proposed integration uses memory saved by compression to reduce the time spent waiting for page reconstruction.*

---

## Retrieval Accuracy and Storage Efficiency

The synthetic study compared scalar Lloyd–Max quantization with Gosset E8 and Leech L24 vector quantization at **2, 3 and 4 nominal bits per coordinate**. For an eight-dimensional E8 vector, the corresponding codeword sizes are **16, 24 and 32 bits**, excluding scales and alignment.

![Nominal precision, effective storage and retrieval results for nine quantizer configurations](figures/EN/02-retrieval.svg)

*Figure 2. DSV4 MLA results at 1M tokens only. Rank starts at zero. Phase error estimates the effect of quantizing the rotary coordinates, which retained their original precision during retrieval.*

### Retrieval Depth and Sparse Attention

**Recall@128** measures the fraction of 16 planted targets ranked in the top 128 compressed slots for their respective queries. The 512-token selection budget at 4:1 compression sets this cutoff independently of the 128-token vLLM Ascend cache block. Because excluded positions cannot contribute to sparse attention, recall signals selection risk without measuring end-to-end accuracy.

**Vector quantization showed its largest advantage at two bits.** E8 recovered 11 of 16 targets and L24 recovered 12, compared with 7 for LM2. At three bits, both lattices recovered 12 targets versus 11 for the synthetic LM3 baseline. At four bits, all three methods recovered 12.

Two-bit E8 matched three-bit LM3 and exceeded LM2 by **25 percentage points**. This makes E8 a priority for validation with packed codewords. The GLM estimates include metadata and require separate checks of allocation and retrieval quality.

---

## Quality Degradation in Multi-Hop QA

FP16, LM4 and E8 each answered all 200 English passage-retrieval items correctly on LongBench v1. Across three multi-hop subsets of 200 questions each, mean F1 reached **63.77 for FP16, 64.03 for LM4 and 61.04 for E8**.

![Multi-hop F1 scores and the effect of logit separation on softmax weights](figures/EN/03-quality.svg)

*Figure 3. MuSiQue and 2WikiMQA account for 89% of the total F1 loss. The lower panel illustrates the effect of the logit difference Δ on the leading softmax weight, 1 / (1 + exp(−Δ)).*

Across four English QA subsets, LM4 and FP16 both averaged approximately 61.74 F1. LM4 therefore provides a quality reference despite its storage overhead.

### Diagnostic Evaluation

**First isolate the prefill path.** For fresh prompts LM4 attention reads original K/V, while standalone E8 reads reconstructed K/V. This difference could contribute to the loss. Before changing the codec, repeat paired runs with original BF16 K/V for fresh attention only, keeping E8 storage and decode unchanged.

At 1M tokens, Spearman’s rank correlation was 0.993618 for nominal two-bit E8 and 0.992704 for LM4. These synthetic rankings cannot predict prototype F1. Comparing logit gaps, attention mass on supporting passages and attention outputs on identical prefixes can help locate the first divergence.

**Test conditions.** Report §2.1 covers Qwen3.5-27B-w8a8-mtp on Ascend 950PR with ACLGraph, 128-token pages and a 65,536-token window. LongBench v2 at 1M tokens and agent task completion require separate validation.

---

## Implementation and Quality Recovery

After the BF16 prefill test, validate the packed codec against a reference. The proposed fused kernel rotates K and V, encodes them independently and writes pages. Check bytes, reconstructed vectors and allocated memory.

![Precision configurations, calibration requirements and quality evaluation](figures/EN/04-recovery.svg)

*Figure 4. K4V2 is an intermediate quality control. The preferred K2V2 design adds KVarN before encoding and FlashKV at decode. Estimates assume equal K and V sizes and exclude extra buffers.*

**Storage accounting.** Intermediate tensor types do not determine codeword size. Standalone E8 uses a 16-bit codeword per eight coordinates and an FP32 scale per 256-coordinate row, or 2.125 bits per coordinate. GLM assumes 4–8 metadata bits per codeword, yielding 2.50–3.00 bits per coordinate before alignment and padding.

### Validation Sequence

**Precision controls.** K4V2 combines LM4 keys with E8 values. Compare K2V2 with K4V2 to isolate the key codec and with K2V4 to isolate the value codec. Use FP16 and LM4 as baselines on MuSiQue, 2WikiMQA and HotpotQA. Retest LSHT, where E8 accuracy fell from 53% to 50%.

**Two-bit quality recovery.** [KVarN](https://arxiv.org/abs/2606.03458) normalizes variance across tokens and channels without offline calibration. Tests will assess error accumulation during autoregressive generation with E8, coefficient storage and runtime cost. Only a residual quality gap would justify testing [OSCAR](https://arxiv.org/abs/2605.17757) on values with layer-specific calibration for each checkpoint.

---

## FlashKV for Sparse Decoding

FlashKV would reuse reconstructed pages and predict demand from prior selections or an early run of the target layer’s indexer. It would request only missing pages from that layer, skipping pending reads.

![NPU execution streams for direct reconstruction, page reuse and predictive prefetching](figures/EN/05-flashkv.svg)

*Figure 5. Downward arrows mark dispatch after selection. Upward arrows indicate readiness. Prefetching prepares C and unnecessarily processes X. Attention waits for D and uses exactly the selected pages A–D.*

### Evidence for Predictive Prefetching

[MFlashKV §6](https://arxiv.org/html/2612.09588v1) found about two-thirds block reuse between steps across 1,533 production traces. In [MSA2 §3.3](https://arxiv.org/html/2612.07395v1), the target layer’s indexer applied to earlier hidden states achieved **over 80% Top-k overlap across most layers**. This supports early page preparation. The net benefit on Ascend remains unmeasured.

The exact final selection governs attention. Misses trigger reconstruction, and reads wait for completion. Compare outputs with direct reconstruction to detect stale pages or synchronization errors.

**Decode evaluation.** Compare direct reconstruction, reuse alone and prefetching 1, 2 and 4 layers ahead. Measure stalls, wasted work, HBM traffic and peak memory. Test the 1.10× throughput target under ideal prediction.

---

## Memory Budget for Dequantized Pages

At 1M tokens, the GLM layout with equal K and V sizes contains 8,192 pages of 128 tokens per layer. One KV head with 128 coordinates per tensor occupies 512 MiB in FP16. Each effective bit per coordinate costs 32 MiB, yielding a total working memory limit of 128 MiB per head per layer.

![Estimated memory allocation and capacity for dequantized pages](figures/EN/06-memory.svg)

*Figure 6. The upper bars assume the higher metadata cost. Dark orange below indicates the remaining capacity under that assumption. Light orange indicates additional capacity at the lower cost. All values are analytical estimates.*

### Serving Capacity and HBM Traffic

Before buffers, K4V2 offers **4.27–4.74×** estimated compression and K2V2 **5.33–6.40×**. Within the cap, K4V2 leaves 8–20 MiB for FP16 values at 32 KiB per page. K2V2 leaves 32–48 MiB for complete KV pairs at 64 KiB each. Both pools duplicate compressed history.

Smaller caches could support longer sessions or more simultaneous requests at fixed HBM capacity. Concurrency also depends on weights, workspace and compute limits. Peak KV accounting includes staging, protected FP16 regions, alignment, allocator overhead, scratch, normalization and page rounding, with shared storage counted once.

In the Qwen hybrid test at batch size two, **KV read volume fell by a factor of 3.2** (2 GiB to 640 MiB). For GLM, the throughput gain depends on whether FlashKV reuse and prefetching offset vector reconstruction and pool traffic. Both memory and throughput require device measurements.

---

## Deferred KV Encoding During Prefill

FlashKV addresses repeated reads during decode. New context, including tool responses, must still be encoded. Reducing this prefill cost is a separate workstream that can begin immediately on LM4.

**Dependency on the attention input.** Fresh LM4 attention uses original K/V even though the cache write runs first. Standalone E8 must wait for encoding because it reads the resulting pages. Using original BF16 K/V for fresh E8 attention would remove that dependency and make the schedule below applicable to both paths.

![Immediate and deferred writes under different resource constraints](figures/EN/07-prefill.svg)

*Figure 7. The first read depends on page completion. In B, independent computation covers the write. In C, contention leaves a residual wait. The schedules illustrate dependencies without a measured time scale.*

### Scheduling and Resource Constraints

First test the quality change with immediate writes. Then move rotation, quantization, packing and writes to a separate NPU stream. Limit temporary storage by staging page-aligned chunks and retain source tensors until completion events permit reuse. Synchronize before the first dependent read, including reads by later chunks, prefix reuse or decode.

**Resource contention can offset the gain.** The native batch writer competes with model execution for Cube and Vector cores and HBM bandwidth. Profiling must quantify queue growth, interference with concurrent requests and residual waits at chunk boundaries and before decode. Kernel fusion, data layout and graph replay remain independent optimization options.

---

## Validation and Acceptance Criteria

**Acceptance at 1,048,576 tokens** requires one configuration to deliver **≥4× KV compression** (peak ≤25% of FP16), **≥99% of FP16 accuracy on LongBench v2** and **≥10% higher full-model decode throughput** than FP16. Agents must maintain task completion, correct tool use and compliance with instructions.

**LongBench v2.** Match the model, build, [questions](https://github.com/THUDM/LongBench), tokenization, visible context and generation settings. Report sample size and accuracy separately for inputs near 1M tokens.

**Agent tasks.** Use identical repository snapshots, tools and step budgets. Verify patches and tests, trace the first divergence on failures relative to FP16 and measure time to first token (TTFT) after tool responses and total task time.

### Ascend 950PR Performance Measurements

| Operation and workload | FP16 | TurboQuant |
|---|---:|---:|
| 9B attention kernel, 1M tokens, batch size 1 | 3,431.77 µs | 2,957.62 µs |
| Hybrid pipeline, 1M tokens, batch size 2 | 7,154.20 µs | 7,168.74 µs |
| 27B English retrieval, time per output token | 24.3 ms | 24.4 ms |
| 27B English retrieval, time to first token | 1.60 s | 75.46 s |

*Report §§3.1, A.2 and C.3. The attention kernel achieved a 1.16× speedup. The hybrid pipeline at batch size two was near parity. The 27B test comprised 200 sequential requests averaging 12,873 input tokens.*

### Prefill Performance and Mitigation

The **47.1× rise in mean TTFT** has no established single cause. TurboQuant prefill attention runs outside full ACLGraph capture. Qwen3.5 recurrent layers can also limit baseline capture. With only scatter and decode enabled, multi-token LM4 writes use the PyTorch reference path despite native support for some configurations.

Compare eager and piecewise execution on identical chunks, then vary the writer at fixed graph mode. Verify deferred bytes and outputs against immediate writes. Measure TTFT, prefill throughput, peak memory and interference under load.

**Recommendation.** Proceed with staged E8 + KVarN + FlashKV research and development. Verify fresh prefill quality, packed storage and agent reliability before assessing full-model throughput. Begin prefill optimization in parallel.
