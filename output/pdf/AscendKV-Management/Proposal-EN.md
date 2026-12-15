# KV Cache Compression for 1M-Token Agent Workloads on Ascend

The project aims to reduce HBM requirements so the target model can run on the available Ascend hardware across its supported context window of up to **1M tokens**. Agents must retain multi-step reasoning, reliable tool use and compliance with earlier instructions.

**At 1,048,576 tokens**, one configuration must deliver **at least 4× KV compression** (peak usage ≤25% of FP16), **at least 99% of FP16 accuracy on LongBench v2** and **at least 10% higher full-model decode throughput** than FP16.

Scalar TurboQuant misses the memory target because the LM4 payload consumes all four bits before scales, alignment and padding. Work on LM3 ended before completion because three-bit packing and alignment complicated implementation and risked slowing inference.

Beyond the original scalar assignment, the author independently evaluated lattice quantization and built an E8 prototype. On LongBench v1 it matched passage retrieval accuracy but lost 2.73 F1 points on multi-hop questions.

**The proposed extension combines E8 VQ, KVarN and FlashKV within TurboQuant.** Two-bit E8 could free space for reconstructed pages. KVarN may recover reasoning quality without offline calibration, while FlashKV could raise decode throughput by reusing pages and preparing them ahead of demand.

![Proposed KV cache architecture for prefill and sparse decoding](figures/EN/01-system.svg)

*Figure 1. Proposed K2V2 architecture. The indexer retains final control of page selection. The proposed integration uses memory saved by compression to reduce the time spent waiting for page reconstruction.*

---

## Retrieval Accuracy and Storage Efficiency

The synthetic study compared scalar Lloyd–Max quantization with Gosset E8 and Leech L24 vector quantization at **2, 3 and 4 nominal bits per coordinate**. For an eight-dimensional E8 vector, the corresponding codeword sizes are **16, 24 and 32 bits**, excluding scales and alignment.

![Nominal precision, effective storage and retrieval results for nine quantizer configurations](figures/EN/02-retrieval.svg)

*Figure 2. As in the original DSV4 MLA study, Recall@128 is reported at 1M tokens. Zero-based rank and estimated phase error are means across four context lengths. Rotary coordinates retained their original precision during retrieval.*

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

**Effect of initial prefill.** For fresh prompts LM4 attention reads original K/V, while standalone E8 reads reconstructed K/V. This difference could contribute to the loss. Before any codec changes, paired trials will vary only the input to fresh attention, substituting original BF16 K/V while retaining E8 storage and decode.

Across the four context lengths, mean Spearman rank correlation was **0.993521 for two-bit E8** and **0.992616 for LM4**. Similar synthetic rankings can coexist with different F1 scores. The analysis will trace differences in logit gaps, attention weights on supporting passages and attention outputs for identical prefixes.

**Test conditions.** Report §2.1 covers Qwen3.5-27B-w8a8-mtp on Ascend 950PR with ACLGraph, 128-token pages and a 65,536-token window. LongBench v2 at 1M tokens and agent task completion require separate validation.

---

## Implementation and Quality Recovery

After the BF16 prefill trial, the proposed kernel will combine rotation, separate encoding of K and V, and page writes. Validation will measure memory use and compare stored bytes and reconstructed vectors with a reference implementation.

![Precision configurations, calibration requirements and quality evaluation](figures/EN/04-recovery.svg)

*Figure 4. K4V2 is an intermediate step toward K2V2 with KVarN and FlashKV. Estimates assume equal K and V sizes and exclude buffers.*

**Storage.** Standalone E8 uses 16 bits per eight coordinates plus one FP32 scale per 256 coordinates, or 2.125 bits each. GLM assumes 4–8 metadata bits per codeword, yielding 2.50–3.00 bits per coordinate before alignment and padding.

### Validation Sequence

**Precision controls.** Comparisons of K2V2 with K4V2 and K2V4 isolate key and value precision, respectively. FP16 and LM4 provide baselines on MuSiQue, 2WikiMQA and HotpotQA. LSHT merits retesting after E8 accuracy fell from 53% to 50%.

**Reasoning quality.** After Hadamard rotation, [KVarN](https://arxiv.org/html/2606.03458v1) normalizes variance across tokens and channels. This helps preserve vector magnitudes and limits the accumulation of scaling errors during generation. On Qwen3-4B, two-bit KVarN achieved 60.0% accuracy on AIME24 versus 61.1% for FP16. Integration with E8 could preserve reasoning quality without offline calibration for each model. Trials will quantify accuracy, scale storage and latency. A persistent gap would justify testing [OSCAR](https://arxiv.org/abs/2605.17757) on values with layer-specific calibration for each checkpoint.

---

## FlashKV for Sparse Decoding

FlashKV would reuse reconstructed pages and predict demand from prior selections or an early run of the target layer’s indexer. It would request only missing pages from that layer, skipping pending reads.

![NPU execution streams for direct reconstruction, page reuse and predictive prefetching](figures/EN/05-flashkv.svg)

*Figure 5. Downward arrows mark dispatch after selection. Upward arrows indicate readiness. Prefetching prepares C and unnecessarily processes X. Attention waits for D and uses exactly the selected pages A–D.*

### Evidence for Predictive Prefetching

[MFlashKV §6](https://arxiv.org/html/2612.09588v1) found about two-thirds block reuse between steps across 1,533 production traces. In [MSA2 §3.3](https://arxiv.org/html/2612.07395v1), the target layer’s indexer applied to earlier hidden states achieved **over 80% Top-k overlap across most layers**. This supports early page preparation. The net benefit on Ascend remains unmeasured.

Attention uses the exact final selection once all required pages are ready. Direct reconstruction provides a reference for detecting stale data and synchronization errors.

**Decode evaluation.** Trials of direct reconstruction, reuse and prefetching 1, 2 and 4 layers ahead will measure stalls, wasted work, HBM traffic and peak memory. Ideal prediction provides an upper bound for assessing the 1.10× throughput target.

---

## Memory Budget for Dequantized Pages

The target model must fit in the available Ascend HBM at its supported limit of 1M tokens. GLM uses 8,192 pages of 128 tokens per layer. With 128 coordinates each for K and V, one KV head per layer occupies 512 MiB in FP16. Each bit per coordinate costs 32 MiB, giving a 128 MiB budget for fourfold compression.

![Estimated memory allocation and capacity for dequantized pages](figures/EN/06-memory.svg)

*Figure 6. Analytical estimates. Upper bars assume higher metadata costs. Dark orange shows the remaining budget in that case, light orange the additional capacity at lower cost.*

### Allocation of the HBM Budget

K4V2 offers an estimated 4.27–4.74× compression and leaves 8–20 MiB for FP16 value pages of 32 KiB. At 5.33–6.40×, **K2V2 leaves 32–48 MiB, or 25–37.5% of the fourfold-compression budget**, before implementation overhead. This space can accommodate KVarN scales and a FlashKV pool of reconstructed KV pages at 64 KiB each.

Both pools duplicate compressed data. Peak KV usage includes staging, protected FP16 regions, scratch space, alignment, allocator overhead and page rounding. The full model must also fit alongside weights and workspace, with shared memory counted once.

In the Qwen hybrid test at batch size two, **KV reads fell by a factor of 3.2** (2 GiB to 640 MiB). Device tests will establish whether FlashKV offsets reconstruction costs and pool traffic on GLM.

---

## Deferred KV Encoding During Prefill

FlashKV addresses repeated reads during decode. New context, including tool responses, must still be encoded. Reducing this prefill cost is a separate workstream that can begin immediately on LM4.

**Dependency on the attention input.** Fresh LM4 attention uses original K/V even though the cache write runs first. Standalone E8 must wait for encoding because it reads the resulting pages. Using original BF16 K/V for fresh E8 attention would remove that dependency and make the schedule below applicable to both paths.

![Immediate and deferred writes under different resource constraints](figures/EN/07-prefill.svg)

*Figure 7. The first read depends on page completion. In B, independent computation covers the write. In C, contention leaves a residual wait. The schedules illustrate dependencies without a measured time scale.*

### Scheduling and Resource Constraints

Initial quality tests will retain immediate writes. A second trial will move rotation, quantization, packing and writes to a separate NPU stream. Page-aligned chunks bound temporary storage. Completion events protect source tensors until writes finish and synchronize the first dependent read by later chunks, prefix reuse or decode.

**Resource contention can offset the gain.** The native batch writer competes with model execution for Cube and Vector cores and HBM bandwidth. Profiling will quantify queue growth, interference with concurrent requests and residual waits at chunk boundaries and before decode. Kernel fusion, data layout and graph replay remain independent optimization options.

---

## Validation and Acceptance Criteria

**Acceptance at 1,048,576 tokens** requires **≥4× KV compression** (peak ≤25% of FP16), **≥99% of FP16 accuracy on LongBench v2** and **≥10% higher full-model decode throughput** than FP16 in one configuration. Agents must preserve task completion, tool reliability and instruction compliance.

**LongBench v2.** Paired runs share the model, build, [questions](https://github.com/THUDM/LongBench), tokenization, visible context and generation settings. Results near 1M tokens include separate counts and accuracy.

**Agent tasks.** Trials use identical repositories, tools and step limits. Reviews cover patches, tests, first divergence from successful FP16 runs, time to first token (TTFT) after tool responses and total duration.

**If FP16 exceeds available HBM at 1M tokens**, the target system will yield absolute throughput and peak memory at that length, with paired tests at shorter lengths. A separate 1M comparison on a larger system with matched batch size and parallelism cannot confirm speedup on the target hardware.

### Ascend 950PR Performance Measurements

| Operation and workload | FP16 | TurboQuant |
|---|---:|---:|
| 9B attention kernel, 1M tokens, batch size 1 | 3,431.77 µs | 2,957.62 µs |
| Hybrid pipeline, 1M tokens, batch size 2 | 7,154.20 µs | 7,168.74 µs |
| 27B English retrieval, time per output token | 24.3 ms | 24.4 ms |
| 27B English retrieval, time to first token | 1.60 s | 75.46 s |

*Report §§3.1, A.2 and C.3. The kernel ran 1.16× faster. At batch size two the hybrid pipeline was near parity. The 27B test used 200 sequential requests averaging 12,873 input tokens.*

### Prefill Performance and Mitigation

The **47.1× rise in mean TTFT** has no single confirmed cause. TurboQuant prefill attention runs outside full ACLGraph capture. Qwen3.5 recurrent layers may also restrict baseline capture. With only scatter and decode enabled, multi-token LM4 writes use PyTorch despite native support for some configurations.

Profiling will isolate graph mode (eager or piecewise) and writer choice on matched chunks. Trials will compare immediate and deferred cache bytes, outputs, TTFT, prefill throughput, peak memory and interference under load.

**Recommendation.** Staged development of E8, KVarN and FlashKV is recommended. Quality, memory and agent trials precede throughput testing. Prefill optimization can proceed in parallel.
