# KV Cache Compression for 1M-Token Agent Workloads on Ascend

**The objective is to reduce KV memory use so agents can work reliably with up to 1M tokens on Ascend.** The first deployment is a vLLM Ascend server. DeepSeek-V4-Flash is the most feasible candidate for mobile deployment, although quantizing its already compressed history may impair reasoning. The larger GLM-5.2 cache may offer greater savings at a precision that preserves quality.

**Original targets.** At 1,048,576 tokens, one configuration should achieve **≥4× KV compression**, retain **≥99% of FP16 accuracy on LongBench v2** and increase full-model decode throughput by **≥10%** over FP16.

The approved LM4 approach cannot meet the memory target. The code alone consumes all 4 bits available per coordinate before scales and alignment. The earlier LM3 effort ended because packing and alignment threatened performance and complicated implementation.

Beyond the original assignment, the author independently evaluated lattice quantization and built an E8 prototype. On LongBench v1 it matched FP16 on English passage retrieval but lost 2.73 F1 points on multi-hop questions.

**Approval is requested for three new TurboQuant objectives.** The proposal calls for reducing KV memory use with **VQ (E8)**, preserving reasoning quality without offline calibration through **KVarN**, and accelerating decoding by adapting **MFlashKV** for page reuse and prefetching. The work requires one full-time engineer for six months and an 8 × 128 GB Ascend system for GLM-5.2 trials.

![Proposed KV cache architecture for prefill and sparse decoding](figures/EN-refined/01-system.svg)

*Figure 1. The proposed K2V2 configuration uses nominal 2-bit precision for both keys and values. FlashKV prepares pages in advance. The indexer determines the final set of pages used for attention.*

[Glossary](#appendix-b-glossary)

---

## Retrieval Accuracy and Storage Efficiency

The synthetic study compared Lloyd–Max scalar quantization with vector quantization on the Gosset E8 and Leech L24 lattices. At nominal rates of **2, 3 and 4 bits per coordinate**, the corresponding E8 codewords contain **16, 24 and 32 bits** per eight-dimensional vector before metadata and alignment.

![Nominal precision, effective storage and retrieval results for nine quantizer configurations](figures/EN-refined/02-retrieval.svg)

*Figure 2. The DSV4 MLA study reports Recall@128 at 1M tokens. Zero-based rank and estimated phase error are averages over four context lengths. Rotary coordinates retained their original precision during retrieval. GLM storage is estimated separately. Data from the internal TurboQuant report, §2.2.*

### Retrieval Depth and Sparse Attention

**Recall@128** is the fraction of 16 targets that rank among the 128 highest-scoring positions for their respective queries. The cutoff follows from a 512-token selection budget at a 4:1 compression ratio. It is independent of the 128-token page size in vLLM Ascend. Lower recall indicates a higher risk of excluding relevant positions from sparse attention. Answer quality requires separate evaluation.

**The lattice methods showed their largest Recall@128 advantage at 2 bits.** E8 recovered 11 of 16 targets and L24 recovered 12, compared with 7 for LM2. At 3 bits, both lattices recovered 12 targets versus 11 for scalar LM3. At 4 bits, all three methods recovered 12.

Nominal 2-bit E8 matched LM3 and exceeded LM2 by **25 percentage points**. The GLM column estimates a symmetric test layout. Each target model requires its own packed retrieval and allocation tests.

---

## Multi-Hop Question Answering

On LongBench v1, FP16, LM4 and E8 each answered all 200 English passage-retrieval questions correctly. Across three multi-hop subsets of 200 questions each, mean F1 was **63.77 for FP16, 64.03 for LM4 and 61.04 for E8**.

![Multi-hop F1 scores and the effect of logit separation on softmax weights](figures/EN-refined/03-quality.svg)

*Figure 3. MuSiQue and 2WikiMQA account for 89% of the total E8 F1 loss relative to FP16. For two competing passages with a logit gap Δ, the leading softmax weight is 1 / (1 + exp(−Δ)). The weights can change substantially while the ranking stays the same.*

**Partial LongBench v1 results** ([Appendix A](#appendix-a-longbench-v1-results)). Across four English QA subsets, E8 averaged **59.30 F1** versus **61.74** for both FP16 and LM4. E8 gained 1.79 points on TriviaQA. No Step-2 collapse loops were reported in the TurboQuant runs.

### Prefill Policy and Quality

**Streaming prefill.** With 128 initial tokens and a 256-token window, E8 scored 22% on LSHT versus 50% without this mask and 53% for FP16. Passage counting reached 1.50%. The mask can hide examples and passages. On LCC (4.41) and RepoBench-P (2.67), conversational output may depress first-line scores. These runs cannot isolate codec error.

**First controlled trial.** Fresh LM4 attention uses original K/V. E8 uses reconstructed K/V. Paired trials will restore original BF16 K/V for fresh attention only, keeping E8 storage, decode, visibility and scoring fixed. Despite similar synthetic Spearman correlations (two-bit E8 **0.993521**, LM4 **0.992616**), logit gaps, attention weights and outputs may diverge on identical prefixes.

**Test conditions.** Qwen3.5-27B-w8a8-mtp ran on Ascend 950PR with ACLGraph, 128-token pages and a 65,536-token context limit. LongBench v2 at 1M tokens and agent tasks remain pending.

---

## Implementation and Quality Recovery

Following the BF16 prefill trial, the evaluation will cover a fused kernel that rotates K and V, encodes them separately and writes pages. Validation will compare page contents and reconstructed vectors with a reference implementation and measure device memory use.

![Precision configurations, calibration requirements and quality evaluation](figures/EN-refined/04-recovery.svg)

*Figure 4. K4V2 serves as an intermediate quality check. The preferred K2V2 design adds KVarN before encoding and FlashKV during decoding. Estimates assume equal K and V sizes and exclude working buffers.*

**Storage format.** The E8 prototype uses 16 bits per eight coordinates plus one FP32 scale per 256 coordinates, or 2.125 bits each. The illustrative layout adds 4–8 metadata bits per codeword, yielding 2.50–3.00 bits per coordinate before alignment and padding.

### Evaluation Plan

**Key and value formats.** Relative to K2V2, K4V2 changes only keys and K2V4 only values. FP16 and LM4 remain the baselines for MuSiQue, 2WikiMQA and HotpotQA. LSHT, counting and code trials will match prefill masks, templates and scoring across formats.

**Reasoning quality.** After a Hadamard rotation, [KVarN](https://arxiv.org/abs/2606.03458) normalizes variance across tokens and channels to limit the accumulation of scaling errors during generation. The authors report 60.0% accuracy for 2-bit KVarN versus 61.1% for FP16 on Qwen3-4B in thinking mode (AIME24, Avg@3). Trials combining KVarN and E8 without offline calibration will assess accuracy, storage for scales and latency. A persistent quality gap would warrant testing [OSCAR](https://arxiv.org/abs/2605.17757) on values with layer-specific calibration for each checkpoint.

---

## FlashKV for Sparse Decoding

**FlashKV** is the proposed TurboQuant module adapting **MFlashKV** page reuse to dequantization. It would predict demand from prior selections or an early run of the target layer’s indexer and queue only missing pages not already in flight.

![NPU execution streams for direct reconstruction, page reuse and predictive prefetching](figures/EN-refined/05-flashkv.svg)

*Figure 5. Downward arrows mark dispatch after selection. Upward arrows indicate readiness. Prefetching prepares C early, while X goes unused. Attention waits for D and uses only pages A–D.*

### Evidence for Predictive Prefetching

Across 1,533 production traces, [MFlashKV §6](https://arxiv.org/html/2612.09588v1) found that the next decode step selected about two-thirds of the same blocks. In [MSA2 §3.3](https://arxiv.org/html/2612.07395v1), running the target layer's indexer early on hidden states from preceding layers yielded **over 80% top-k overlap across most layers**. The benefit on Ascend remains to be measured.

Once the indexer finalizes the selection, FlashKV reconstructs any missing pages. The reference path directly dequantizes the same pages. Comparing the resulting attention outputs will help detect stale data and synchronization errors.

**Decode evaluation.** Trials will compare direct dequantization, reuse without prediction and prefetching 1, 2 and 4 layers ahead. Measurements include stalls, unnecessary operations, HBM traffic and peak memory. A run with advance knowledge of the actual page list will test whether a 1.10× speedup is attainable under ideal prediction.

---

## Memory Budget for Dequantized Pages

**Illustrative symmetric layout.** At 1,048,576 tokens, 8,192 pages hold 128 tokens each. With 128 coordinates each for K and V, one FP16 head occupies 512 MiB per layer. Each bit per coordinate costs 32 MiB. The 4× limit is 128 MiB. Model-specific estimates follow on page 9.

![Estimated memory allocation and capacity for dequantized pages](figures/EN-refined/06-memory.svg)

*Figure 6. The upper chart assumes the highest estimated metadata cost. In the lower chart, dark orange shows the remaining budget under that assumption and light orange shows the additional space available at lower metadata cost.*

### HBM Allocation

At an estimated 4.27–4.74× compression, K4V2 leaves 8–20 MiB for FP16 value pages of 32 KiB each. At 5.33–6.40× compression, **K2V2 leaves 32–48 MiB, or 25–37.5% of the budget**. This reserve must cover KVarN scales, working buffers and the FlashKV pool. Each reconstructed pair of FP16 key and value pages occupies 64 KiB.

**Three-bit E8 is the primary fallback if quality falls short.** With the same metadata, it uses 3.50–4.00 bits per coordinate and leaves only 0–12.5% for overhead. Pool sizing must account for staging, protected FP16 regions, page rounding, alignment and allocation overhead.

In the Qwen hybrid test at batch size two, **KV reads fell by a factor of 3.2** (2 GiB to 640 MiB) with little change in execution time. Device tests must establish whether page reuse offsets reconstruction and pool traffic.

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

**Original targets at 1,048,576 tokens.** One configuration should achieve **≥4× peak KV compression** (≤25% of FP16), **≥99% of FP16 accuracy on LongBench v2** and **≥10% higher full-model decode throughput** than FP16. Agent task completion, tool use and compliance with instructions will be assessed against the same baseline.

**LongBench v2.** Paired runs use the same model, build, [questions](https://github.com/THUDM/LongBench), tokenization, visible context and generation settings. Results for inputs near 1M tokens include separate sample counts and accuracy.

**Agent tasks.** Paired runs use identical repository snapshots, tools and step budgets. Evaluation covers code changes, tool use, test outcomes and instruction compliance. If only FP16 succeeds, the review identifies the first divergent action. Timing includes time to first token (TTFT) after tool responses and total task time.

**If the FP16 cache exceeds HBM at 1M**, the target run will report peak memory and absolute throughput. Paired runs at shorter lengths and matched 1M tests on a larger system provide supporting evidence. The target system needs a direct comparison at full length to verify either decode threshold.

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

**Proposed minimum for LM4.** Relative LongBench v2 accuracy loss ≤1%, full-model decode throughput loss ≤10% and prefill throughput at least equal to FP16. Meeting this minimum alone leaves the original compression and acceleration goals open.

---

## Model Roles and Hardware Requirements

The author recommends **DeepSeek-V4-Flash** for the mandatory server demonstration and subsequent mobile deployment with 8 × 64 GB of HBM. **GLM-5.2** offers a complementary test of how much KV memory can be saved while preserving reasoning quality. Each model is evaluated against its own FP16 cache baseline.

### Memory estimate for one 1M-token request

| Planning assumption | DeepSeek-V4-Flash | GLM-5.2 |
|---|---|---|
| Parameter count | 284 billion | 744 billion assumed |
| Weight format | Original checkpoint | W8A8 target, 8-bit weights and activations |
| Estimated weight size | ≈160 GB on disk | ≈744 GB at 1 byte/weight |
| Balance from 512 GB after weights | ≈352 GB available | ≈232 GB deficit |
| Main cache, 16 bits, one copy | 5.41 GiB | 87.75 GiB |
| Potential savings at 4× compression | 4.06 GiB | 65.81 GiB |

*GB are decimal and GiB are binary. File size approximates resident weights. Savings assume compression of the main cache alone. The estimates exclude the index, replication, runtime buffers and format conversion.*

**DeepSeek-V4-Flash.** The [published model](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) may fit with its [original weights](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/main). The [configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/config.json) and [reference code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py) specify 43 local windows of 128 tokens and 512 coordinates per vector. The model already compresses history by 4:1 in 21 layers and 128:1 in 20 layers. Further quantization carries a substantial risk of losing information needed for retrieval and reasoning.

**Index sensitivity.** With a 16-bit index of 1.31 GiB, the total is 6.72 GiB. The 4× target allows 1.68 GiB. Even an ideal two-bit main cache with the original index would occupy 1.99 GiB. Separate trials will measure index storage and test how quantizing it affects page selection and answer quality.

**GLM-5.2.** For the [78-layer architecture](https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json), the estimate includes 512 latent and 64 rotary coordinates per token per layer. The larger cache could yield substantial savings at higher precision. Paired LongBench v2 and agent trials will test whether this makes it easier to save memory without degrading reasoning quality.

**Required GLM test system.** Full trials without expert offloading require access to **8 nodes with 128 GB of HBM each**. With 1,024 GB in total, the W8A8 estimate leaves 280 GB after weights, or 271 GB using the [published count of 753 billion parameters](https://huggingface.co/zai-org/GLM-5.2). Peak HBM per node and sustained generation speed still require measurement.

**Expert offloading.** With 8 × 64 GB, the published parameter count implies a 241 GB weight deficit. Without further weight compression, GLM requires expert offloading. The author’s scope covers context processing only. A separate study would evaluate nonoverlapping expert pools in HBM and RAM, optional SSD storage, traffic and decode latency.

---

## Proposed Project Objectives and Delivery Plan

**The three new objectives require approval beyond the existing LM4 scope.** The author would work full time (100%) for six months with priority access to Ascend 950PR and 910B systems. **Full GLM-5.2 trials require an 8 × 128 GB HBM system.**

### Proposed 2027 schedule

| Period | Deliverable | Evidence for review |
|---|---|---|
| End of February | Completion of the approved Ascend 910B port | Correctness checks and reproducible LM4 runs on 910B and 950PR |
| End of March | Resolution of the prefill regression | Prefill throughput at least equal to FP16, paired TTFT and peak memory results |
| April–June | First integrated build within three months of the verified prefill fix | VQ (E8), KVarN and the FlashKV module based on MFlashKV, with page reuse only |
| July–September | Agent evaluation, predictive prefetching and kernel optimization | DeepSeek-V4-Flash at 1M, GLM-5.2 trials if the system is available, and upstream merge status |

*The first quarter covers existing commitments. The proposed six-month extension assumes that prefill throughput recovers by the end of March.*

### Validation and fallback options

The vLLM Ascend server will support sustained generation and tool use before local multi-agent deployment. Once the GLM-5.2 system is available, paired trials will compare FP16 and compressed caches with identical weights, parallelism, batch size and context, with all experts resident in HBM.

**Quality and speed.** The first quality trial uses the original BF16 keys and values for fresh prefill. If two-bit E8 with KVarN falls short, three-bit E8 is the preferred fallback. OSCAR remains an option. If ideal prefetching misses the speed target, profiling will guide further work on prediction.

### Upstream delivery and acceptance

The first pull requests to [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) will cover LM4 and a draft E8 path. Accuracy fixes follow, then speed improvements. Deliverables include native kernels, tests, launch configurations and reproducible benchmarks. **Completion requires upstream acceptance and merge of all changes into the main branch.** Review timing depends on the maintainers.

**Decision requested.** The author recommends approving three new TurboQuant objectives — implementation of VQ (E8), integration of KVarN and adaptation of MFlashKV. The original targets remain ≥4× compression, ≥99% LongBench v2 accuracy retention and ≥10% higher decode throughput in one configuration, with comparable agent task completion. Page 8 defines the separate LM4 minimum.

---

## Appendix A. LongBench v1 results

E8 results cover 18 of 21 subsets. The baseline uses FP16 with ACLGraph. Scores follow the reported metric for each row. Δ is E8 minus baseline in score points. A dash indicates missing data or an invalid comparison.

| Subset | Metric | n | FP16 | LM4 | E8 | Δ E8 | Run |
|---|---|---:|---:|---:|---:|---:|---|
| 2wikimqa | F1 | 200 | 68.06 | 68.07 | 64.71 | -3.35 |  |
| hotpotqa | F1 | 200 | 68.02 | 68.31 | 67.15 | -0.87 |  |
| musique | F1 | 200 | 55.22 | 55.70 | 51.26 | -3.96 |  |
| multifieldqa_en | F1 | 150 | 55.66 | 54.89 | 54.07 | -1.59 |  |
| multifieldqa_zh | F1 | 200 | 64.95 | 68.90 | 65.18 | +0.23 |  |
| dureader | F1 | 200 | 29.29 | 29.64 | 24.36 | -4.93 | SWA 768 |
| narrativeqa | F1 | ≤200 | 29.91 | — | 29.81 | -0.10 | ≤64K |
| qasper | F1 | 200 | 47.51 | — | 47.03 | -0.48 |  |
| triviaqa | F1 | 200 | 90.97 | — | 92.76 | +1.79 |  |
| gov_report | ROUGE-L | 200 | 19.78 | 19.75 | 16.82 | -2.96 | SWA 768 |
| qmsum | ROUGE-L | 200 | 16.75 | 16.80 | — | — | 768 |
| vcsum | ROUGE-L | 200 | 12.67 | 12.76 | — | — | 768 |
| multi_news | F1 | 200 | 31.43 | 31.33 | — | — | 768 |
| trec | Acc | 200 | 79.50 | — | 69.00 | -10.50 | SWA |
| lsht | Acc | 200 | 53.00 | — | 22.00 | -31.00 | SWA |
| samsum | ROUGE-L | 200 | 30.07 | — | 26.79 | -3.28 | SWA |
| passage_retrieval_en | Acc | 200 | 100.00 | 100.00 | 100.00 | 0.00 |  |
| passage_retrieval_zh | Acc | 200 | 37.50 | 39.00 | 100.00 | — | Parser |
| passage_count | Acc | 200 | 15.00 | 12.50 | 1.50 | -13.50 | SWA |
| lcc | Edit Sim / F1 | 500 | 14.22 | 13.94 | 4.41 | -9.81 | SWA |
| repobench-p | Edit Sim / F1 | 500 | 13.14 | 12.72 | 2.67 | -10.47 | SWA |

**QA averages.** The first four rows average 61.74 / 61.74 / 59.30 F1 for FP16 / LM4 / E8. Across nine QA subsets, mean F1 was 56.62 for FP16 and 55.15 for E8. The supplied summary lists 61.77 for four-row LM4 and 56.08 for nine-row FP16. These recalculations use equal weights. DuReader used streaming prefill, so the nine-row gap cannot isolate E8 quality.

**SWA** marks E8 runs with swa_sink_prefill, 128 sink tokens and a 256-token window. The mask can hide examples and passages. LSHT scored 50% without the mask and 22% with it. On LCC and RepoBench-P, conversational output averaging roughly 1,988 characters may reduce first-line edit similarity.

**Run conditions.** The four summarization tasks used a 768-token output limit instead of 128. E8 DuReader also used 768. NarrativeQA covers inputs up to 64K. Chinese retrieval used a newer parser and chat template for E8, so no delta is shown. No Step-2 collapse loops were reported (Bang(!) = 0).

**DuReader timing.** Under SWA, mean time to first token was 28,513.1 ms, prefill throughput was 353.7 tokens/s and median time per output token was 40.8 ms. The LSHT result was verified with vllm_api_general_chat.

---

## Appendix B. Glossary

### Model and memory

**Token and context.** A token is a unit of text. The context is the sequence of tokens available to the model. Here 1M means 1,048,576 tokens.

**KV cache (Key–Value cache).** Stores keys (K) and values (V) for earlier tokens. The model uses keys to determine attention weights and combines the values using those weights.

**Cache page.** A block of memory for a group of tokens. The example uses 128 tokens per page.

**DSV4, GLM and Qwen.** DeepSeek-V4 and GLM are deployment candidates. Qwen models supplied quality and timing results.

**HBM (High Bandwidth Memory).** Accelerator memory that holds model weights, the KV cache and working buffers.

**NPU (Neural Processing Unit).** A processor for neural networks. Ascend Cube units handle matrix operations and Vector units handle vector operations.

**FP16, BF16, FP32.** The number gives the bit width. BF16 (Brain Floating Point) has a wider range and lower precision than FP16 (Floating Point).

**KiB, MiB, GiB.** A kibibyte contains 1024 bytes, a mebibyte 1024 KiB and a gibibyte 1024 MiB.

### Compression and reconstruction

**TurboQuant.** After rotation of K and V, quantization replaces coordinates with short codes. Dequantization recovers approximate values from codes and scales.

**LM2, LM3, LM4 (Lloyd–Max).** Scalar quantization encodes each coordinate separately. The digit gives the number of bits per code before metadata.

**VQ (Vector Quantization).** One code represents a group of coordinates. The Gosset E8 lattice groups 8 coordinates and the Leech L24 lattice groups 24.

**K2V2, K4V2, K2V4.** The digits indicate bits per key and value coordinate. K4V2 uses 4 and 2 bits respectively. Scales and alignment require extra space.

**[KVarN](https://arxiv.org/abs/2606.03458) (KV cache variance normalization).** Normalizing variance across tokens and channels reduces scaling errors without offline calibration.

**[OSCAR](https://arxiv.org/abs/2605.17757) (Offline Spectral Covariance-Aware Rotation).** A method that uses layer statistics to select rotations. It requires offline model calibration.

### Attention and execution

**Prefill and decode.** During prefill the model processes the input context and fills the cache. During decode it uses the cache to generate the continuation.

**Sparse attention and top-k.** The indexer selects the k highest-scoring positions or blocks. Only the selected data contribute to attention.

**FlashKV.** Proposed TurboQuant module adapting MFlashKV page reuse to dequantization. It prepares likely pages in advance. The indexer makes the final selection.

**[MSA2](https://arxiv.org/abs/2612.07395) and [MFlashKV](https://arxiv.org/abs/2612.09588).** MiniMax Sparse Attention 2 describes early block selection. MFlashKV manages block reuse in HBM and retrieval from SSDs.

**SWA (Sliding Window Attention).** Attention over recent tokens. The swa_sink_prefill mode also retains access to the first prompt tokens.

**MLA and RoPE.** Multi-Head Latent Attention stores a compact representation of keys and values. Rotary Position Embedding encodes token positions by rotating vectors.

**ACLGraph.** Ascend can record and replay a graph of operations. Eager mode dispatches operations individually. Piecewise mode replays selected regions as graphs.

### Metrics and evaluation

**TTFT (Time to First Token).** Time from sending a request to receiving the first token. Decode throughput measures output tokens per second.

**Recall@128.** Fraction of queries whose target ranks in the top 128. Retrieval depth of 128 is independent of page size.

**Rank and Spearman correlation.** Rank gives a target’s position starting at zero. Correlation measures agreement with the reference ordering.

**LongBench and QA.** LongBench evaluates long-context performance. QA (Question Answering) tests answers to questions about the input text.

**Acc and F1.** Accuracy is the fraction of correct answers. F1 is the harmonic mean of precision and recall when matching an answer to a reference.

**ROUGE-L and Edit Sim.** These metrics measure similarity to a reference using the longest common subsequence and edit distance, respectively.

**n and Δ E8.** In Appendix A, n is the sample count. Δ E8 is the E8 score minus the baseline score in points.
