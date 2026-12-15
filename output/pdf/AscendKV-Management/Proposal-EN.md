# KV Cache Compression for 1M-Token Agent Workloads on Ascend

**The project aims to reduce KV cache memory so the target model can run within the available HBM on Ascend at its supported context length of up to 1M tokens.** The priority is to preserve multi-step reasoning and agent task completion rates. Agents must respect earlier constraints and use tools correctly.

With a 1,048,576-token window, one configuration must deliver **at least 4× KV cache compression** and **at least 10% higher full-model decode throughput** than the FP16 baseline. The maximum relative loss in LongBench v2 accuracy is **1%**.

Compressing FP16 by a factor of four leaves 4 bits per coordinate. TurboQuant's 4-bit Lloyd–Max payload (LM4) consumes this entire budget before scales and alignment. Work on LM3 stopped because packing and aligning 3-bit codes proved complex and posed a risk to inference speed.

Beyond the original scope of scalar quantization, the author independently evaluated lattice methods and developed an E8 prototype. On LongBench v1, the prototype matched FP16 on English passage retrieval but scored 2.73 F1 points lower on average across three multi-hop QA subsets.

**The proposed extension integrates E8 VQ, KVarN and FlashKV into TurboQuant.** Two-bit E8 encoding would free memory for a pool of dequantized pages. KVarN could limit error accumulation during generation, while FlashKV could reduce decode latency by reusing and prefetching pages.

![Proposed KV cache architecture for prefill and sparse decoding](figures/EN-refined/01-system.svg)

*Figure 1. The proposed K2V2 configuration uses nominal 2-bit precision for both keys and values. FlashKV prepares pages in advance. The indexer determines the final set of pages used for attention.*

---

## Retrieval Accuracy and Storage Efficiency

The synthetic study compared Lloyd–Max scalar quantization with vector quantization on the Gosset E8 and Leech L24 lattices. At nominal rates of **2, 3 and 4 bits per coordinate**, the corresponding E8 codewords contain **16, 24 and 32 bits** per eight-dimensional vector before metadata and alignment.

![Nominal precision, effective storage and retrieval results for nine quantizer configurations](figures/EN-refined/02-retrieval.svg)

*Figure 2. The DSV4 MLA study reports Recall@128 at 1M tokens. Zero-based rank and estimated phase error are averages over four context lengths. Rotary coordinates retained their original precision during retrieval. GLM storage is estimated separately. Data from the internal TurboQuant report, §2.2.*

### Retrieval Depth and Sparse Attention

**Recall@128** is the fraction of 16 targets that rank among the 128 highest-scoring positions for their respective queries. The cutoff follows from a 512-token selection budget at a 4:1 compression ratio. It is independent of the 128-token page size in vLLM Ascend. Lower recall indicates a higher risk of excluding relevant positions from sparse attention. Answer quality requires separate evaluation.

**The lattice methods showed their largest Recall@128 advantage at 2 bits.** E8 recovered 11 of 16 targets and L24 recovered 12, compared with 7 for LM2. At 3 bits, both lattices recovered 12 targets versus 11 for scalar LM3. At 4 bits, all three methods recovered 12.

In this test, nominal 2-bit E8 matched LM3 and exceeded LM2 by **25 percentage points**. Evaluating the proposed GLM format requires repeating the test with packed codewords and measuring actual storage, including metadata.

---

## Multi-Hop Question Answering

On LongBench v1, FP16, LM4 and E8 each answered all 200 English passage-retrieval questions correctly. Across three multi-hop subsets of 200 questions each, mean F1 was **63.77 for FP16, 64.03 for LM4 and 61.04 for E8**.

![Multi-hop F1 scores and the effect of logit separation on softmax weights](figures/EN-refined/03-quality.svg)

*Figure 3. MuSiQue and 2WikiMQA account for 89% of the total E8 F1 loss relative to FP16. For two competing passages with a logit gap Δ, the leading softmax weight is 1 / (1 + exp(−Δ)). The weights can change substantially while the ranking stays the same.*

Across four English QA subsets, LM4 and FP16 both averaged approximately 61.74 F1. LM4 therefore provides a useful quality reference for evaluating more compact formats.

### Possible Causes of Quality Loss

**Prefill with an empty cache.** LM4 attention uses the original keys and values (K and V). The E8 prototype uses K and V reconstructed from the cache. A paired trial will compare the two inputs to attention during fresh prefill. The experimental configuration will use the original BF16 K and V while retaining the same E8 storage format and decode path.

In synthetic retrieval, mean Spearman rank correlation across four context lengths was **0.993521 for nominal 2-bit E8** and **0.992616 for LM4**. Similar correlations do not guarantee similar attention weights. Trials with identical prefixes will compare logit gaps, attention weights on supporting passages and attention output vectors.

**Test conditions.** The LongBench v1 evaluation used Qwen3.5-27B-w8a8-mtp on Ascend 950PR with ACLGraph enabled, 128-token pages and a 65,536-token window. The next phase includes LongBench v2 with a 1M-token window and end-to-end agent tasks.

---

## Implementation and Quality Recovery

Following the BF16 prefill trial, the evaluation will cover a fused kernel that rotates K and V, encodes them separately and writes pages. Validation will compare page contents and reconstructed vectors with a reference implementation and measure device memory use.

![Precision configurations, calibration requirements and quality evaluation](figures/EN-refined/04-recovery.svg)

*Figure 4. K4V2 serves as an intermediate quality check. The preferred K2V2 design adds KVarN before encoding and FlashKV during decoding. Estimates assume equal K and V sizes and exclude working buffers.*

**Storage format.** The E8 prototype uses 16 bits per eight coordinates. One FP32 scale per 256 coordinates brings the cost to 2.125 bits per coordinate. The proposed GLM layout reserves 4–8 metadata bits per codeword, yielding 2.50–3.00 bits per coordinate before alignment and padding.

### Evaluation Plan

**Key and value formats.** K2V2 uses E8 for both tensors. K4V2 switches only the keys to LM4, and K2V4 switches only the values. The comparison will show how each change affects quality. FP16 and LM4 provide baselines on MuSiQue, 2WikiMQA and HotpotQA. A separate trial will revisit LSHT, where E8 achieved 50% accuracy versus 53% for FP16.

**Reasoning quality.** After a Hadamard rotation, [KVarN](https://arxiv.org/abs/2606.03458) normalizes variance across tokens and channels to limit the accumulation of scaling errors during generation. The authors report 60.0% accuracy for 2-bit KVarN versus 61.1% for FP16 on Qwen3-4B in thinking mode (AIME24, Avg@3). Trials combining KVarN and E8 without offline calibration will assess accuracy, storage for scales and latency. A persistent quality gap would warrant testing [OSCAR](https://arxiv.org/abs/2605.17757) on values with layer-specific calibration for each checkpoint.

---

## FlashKV for Sparse Decoding

Reusing dequantized pages avoids repeated work. Prefetching allows missing pages to be prepared while the NPU executes earlier layers. FlashKV would predict demand from prior selections or an early run of the target layer's indexer and skip pages already in flight.

![NPU execution streams for direct reconstruction, page reuse and predictive prefetching](figures/EN-refined/05-flashkv.svg)

*Figure 5. Downward arrows mark dispatch after selection. Upward arrows indicate readiness. Prefetching prepares C early, while X goes unused. Attention waits for D and uses only pages A–D.*

### Evidence for Predictive Prefetching

Across 1,533 production traces, [MFlashKV §6](https://arxiv.org/html/2612.09588v1) found that the next decode step selected about two-thirds of the same blocks. In [MSA2 §3.3](https://arxiv.org/html/2612.07395v1), running the target layer's indexer early on hidden states from preceding layers yielded **over 80% top-k overlap across most layers**. The benefit on Ascend remains to be measured.

Once the indexer finalizes the selection, FlashKV reconstructs any missing pages. The reference path directly dequantizes the same pages. Comparing the resulting attention outputs will help detect stale data and synchronization errors.

**Decode evaluation.** Trials will compare direct dequantization, reuse without prediction and prefetching 1, 2 and 4 layers ahead. Measurements include stalls, unnecessary operations, HBM traffic and peak memory. A run with advance knowledge of the actual page list will test whether a 1.10× speedup is attainable under ideal prediction.

---

## Memory Budget for Dequantized Pages

At 1,048,576 tokens and 128 tokens per page, each layer holds 8,192 pages. In the proposed GLM layout with 128 coordinates each for K and V, one KV head occupies 512 MiB per layer in FP16. Each bit per coordinate costs 32 MiB. The 4× compression target allows 128 MiB per head per layer in total.

![Estimated memory allocation and capacity for dequantized pages](figures/EN-refined/06-memory.svg)

*Figure 6. The upper chart assumes the highest estimated metadata cost. In the lower chart, dark orange shows the remaining budget under that assumption and light orange shows the additional space available at lower metadata cost.*

### HBM Allocation

At an estimated 4.27–4.74× compression, K4V2 leaves 8–20 MiB for FP16 value pages of 32 KiB each. At 5.33–6.40× compression, **K2V2 leaves 32–48 MiB, or 25–37.5% of the budget**. This reserve must cover KVarN scales, working buffers and the FlashKV pool. Each reconstructed pair of FP16 key and value pages occupies 64 KiB.

FlashKV stores dequantized copies of selected pages. Peak KV cache memory also includes staging buffers, full-precision regions, alignment, page rounding and allocator overhead. To confirm that the model fits on Ascend, the evaluation will measure total HBM use, including weights and model workspace, with shared allocations counted once.

In the Qwen hybrid test at batch size two, **KV read volume fell by a factor of 3.2** (2 GiB to 640 MiB). Execution time changed little. On GLM, the evaluation will determine whether prefetching and reuse offset the costs of dequantization and page pool traffic.

---

## Deferred KV Cache Writes During Prefill

FlashKV reduces repeated dequantization during decoding. New tokens, including tool responses, still require encoding during prefill. Work on faster cache writes can begin with LM4 in parallel with E8 quality tests.

**Dependency on cache writes.** With an empty cache, LM4 submits the write before computing attention, even though attention uses the original K and V. In the E8 prototype, attention reads the cache and must wait for the write to finish. Using the original BF16 K and V for fresh, uncached prefill would remove this dependency and allow deferred writes to be tested with both formats.

![Immediate and deferred writes under different resource constraints](figures/EN-refined/07-prefill.svg)

*Figure 7. A page must be ready before its first read. In B, independent computation covers the entire write. In C, contention leaves a residual wait. The schedules illustrate dependencies without a measured time scale.*

### Synchronization and Resource Contention

Initial quality tests will retain immediate writes. A second trial will move rotation, quantization, packing and writes to a separate NPU stream. Bounded, page-aligned chunks limit temporary storage. Source tensors must remain available until the write completes. The first dependent read must wait for completion, whether during a later chunk, prefix reuse or decoding.

**Limited spare capacity could eliminate the gain.** The native batch writer competes with the model for Cube and Vector cores and HBM bandwidth. Profiling will cover queue depth, latency for concurrent requests and stalls at chunk boundaries and before decoding. Additional options include kernel fusion, data layout changes and graph replay.

---

## Evaluation and Acceptance Criteria

At **1,048,576 tokens**, the model and all working buffers must fit in the available HBM. The same configuration must reduce peak KV cache memory **to 25% of FP16 or less**, retain **at least 99% of FP16 accuracy on LongBench v2** and raise full-model decode throughput in tokens per second by **at least 10%**. The priority is to match the FP16 agent task completion rate.

**LongBench v2.** Paired runs use the same model, build, [questions](https://github.com/THUDM/LongBench), tokenization, visible context and generation settings. Results for inputs near 1M tokens include separate sample counts and accuracy.

**Agent tasks.** Paired runs use identical repository snapshots, tools and step budgets. Evaluation covers code changes, tool use, test outcomes and instruction compliance. If only FP16 succeeds, the review identifies the first divergent action. Timing includes time to first token (TTFT) after tool responses and total task time.

**If the FP16 baseline exceeds HBM capacity at 1M tokens**, the evaluation will report throughput and peak memory for the compressed configuration on the target hardware. Paired tests at shorter lengths and 1M tests on a larger system with matched batch size and parallelism provide supporting evidence. The 10% speedup at 1M remains unverified without a direct comparison on the target hardware.

### Ascend 950PR Performance Measurements

| Operation and workload | FP16 | TurboQuant |
|---|---:|---:|
| 9B attention kernel, 1M tokens, batch size 1 | 3,431.77 µs | 2,957.62 µs |
| Hybrid pipeline, 1M tokens, batch size 2 | 7,154.20 µs | 7,168.74 µs |
| 27B English retrieval, time per output token | 24.3 ms | 24.4 ms |
| 27B English retrieval, time to first token | 1.60 s | 75.46 s |

*Internal report TurboQuant Deferred & Hybrid Paged KV-Cache Acceleration, §§ 3.1, A.2 and C.3. The kernel achieved a 1.16× speedup. Hybrid pipeline timings were similar. The 27B test comprised 200 sequential requests averaging 12,873 input tokens.*

### Prefill Performance

The cause of the **47.1× rise in mean TTFT** remains unresolved. TurboQuant prefill attention runs outside full ACLGraph capture. Qwen3.5 recurrent layers can also restrict baseline capture. With only scatter and decode enabled, multi-token LM4 writes use PyTorch. Some configurations support a native kernel.

Separate comparisons will isolate the effects of graph mode (eager or piecewise) and writer choice. Trials of immediate and deferred writes will verify cache contents and model outputs and measure TTFT, prefill throughput, peak memory and interference under load.

**Recommendation.** The proposed TurboQuant extension combines E8, KVarN and FlashKV. Verification of quality, agent reliability and memory use should precede decode throughput testing. Prefill optimization can proceed in parallel.
