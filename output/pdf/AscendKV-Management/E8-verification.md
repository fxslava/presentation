# Technical audit of the E8 benchmark

**Experimental design.** The author and report classify the synthetic comparisons at 2, 3 and 4 nominal bits per coordinate. The intended E8 codewords contain 16, 24 and 32 bits per eight-dimensional vector. Scale metadata and physical alignment are separate costs.

## Scope of the implementation discrepancy

**Local reference path.** The checked DSV4 benchmark passes the bit-width parameter to the Lloyd–Max quantizer and also computes lattice corrections. The batch decoder consumes these intermediate arrays. The implementation reviewed does not demonstrate a round trip through the intended fixed-width E8 codewords. Its array sizes cannot establish deployed precision or allocation.

**CPU check.** In two 512-coordinate rows of ones, swapping the first pair (3, 1.5) preserved the scalar indices and scales but changed the reconstruction. This confirms that the local decoder uses the correction. It does not determine the size of a packed lattice codeword or identify the exact historical executable.

**Verification required.** Recover the original encoder revision and settings. Serialize each codeword at its specified width, decode using only the payload and declared metadata, then compare reconstructions, ranks and Recall@128 on the same inputs. Measure allocated bytes with padding separately.

**Storage examples.** Standalone Ascend stores 32 two-byte labels and one FP32 scale per 256 coordinates, or 2.125 bits per coordinate. The GLM estimate adds 4–8 metadata bits per 16-bit codeword, yielding 2.50–3.00 bits per coordinate before alignment. Neither figure verifies retrieval equivalence.

## How the published results were aggregated

The report paired 1M recall with unweighted averages across 8,192, 32,768, 262,144 and 1,048,576 tokens. Both editions follow the original table. The last column below isolates one length for comparison. Rank is zero-based. Phase error is counterfactual because the search retained full-precision rotary coordinates.

| E8 at two nominal bits per coordinate | Four lengths | 1M only |
|---|---:|---:|
| Recall@128 | 89.0625% | 68.75% |
| Mean rank | 346.7 | 135.1875 |
| Phase error | 8.13° | 8.06° |
| Spearman correlation | 0.993521 | 0.993618 |

## First quality experiment

Fresh LM4 uses original K/V. Standalone E8 reads encoded pages. Paired trials will use original BF16 Q/K/V in a common basis with prompts, masks, positions, writer and decode fixed. Validation covers packet equality for identical layer inputs and multi-hop F1 before deferred writes. The 2.73-point loss remains unexplained.

*Sources. ascend-moe-engine 21c8e01e, tests/research/ — dsv4_mla_niah_benchmark.py:565–609, extreme_niah_benchmark.py:413–490 and summarize_faithful_dsv4_ablations.py:107–128. See retrieval-sweep.csv, report-rows.txt:9 and probe_e8.py.*

*Sources. vllm-ascend fc0b89313, vllm_ascend/attention/ — turboquant_layout.py:59–75 and turboquant_v1.py:642–665, 799–836, 1128–1148. Local turboquant_v1.py blob d585091f confirms both paths at 750–815, 1321–1342 and 1422–1479. No NPU rerun.*
