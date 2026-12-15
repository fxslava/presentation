# Editorial and verification notes

See [E8 verification](E8-verification.md) for the benchmark implementation discrepancy and prefill controls.

The proposal preserves the author’s independent E8 work and separates the original assignment, prototype, proposed integration and acceptance tests. Seven vector figures replace repeated tables. Page eight pairs the decode target with measured prefill risk. All three original targets apply to one configuration. Agent parity remains an additional goal.

## Refined English edition

[Proposal-EN-refined.pdf](Proposal-EN-refined.pdf) preserves the supplied edition byte for byte. The current [English proposal](Proposal-EN.pdf) revises pages 3 and 4 for the partial LongBench v1 results. The Russian edition incorporates the same findings.

## Appendix B

The first page of each proposal links to the glossary on page 10. Its 28 entries are grouped by topic. The glossary text comes from the last section of each Markdown file. The PDF renderer in glossary.py preserves the links to the four papers.

## Partial LongBench v1 update

The project owner's latest table supplies the [21 subset rows](longbench-v1.csv), including 18 measured E8 results. Appendix A in the [English](Proposal-EN.pdf#page=9) and [Russian](Proposal-RU.pdf#page=9) editions flags the eight E8 runs using streaming prefill and the Chinese retrieval build change. Unmarked rows have no additional condition specified. The historical LSHT score in report-rows.txt is from the earlier unmasked run. The later masked result is 22%. No new device runs were performed.

The equal-weight mean of the nine displayed QA baseline scores is 56.62 F1, versus 56.08 in the submitted aggregate. E8 averages 55.15. The corresponding descriptive difference from unrounded means is −1.47 points, versus −0.93 in the aggregate. DuReader uses a different prefill policy. Comparisons mixing accuracy, ROUGE-L and F1 are excluded from the proposal averages.

**Figure 2 discrepancy.** The supplied English chart shows 4.60° for three-bit Leech L24. The research table in report-rows.txt, the four-length mean rounded to two decimals, and the Russian chart give 4.57°. The English PDF and its extracted figure preserve the supplied value. No new experiment was provided for this difference.

## Evidence and limitations

- **Retrieval definition.** C:/ascend-moe-engine at 21c8e01e368429a44363415d4ffd999dc0d9d142, tests/research/README.md:52–56 and niah_attention_regression.py:115–116,144–148 document the 512-token selection budget divided by four. The DSV4 MLA sweep fixes TOP_K at 128 and uses 16 targets (dsv4_mla_niah_benchmark.py:98–107,699–711,727–731,757–759). For each query it counts higher-scoring compressed slots plus tied slots with lower IDs. Zero-based ranks below 128 count as hits. At 1,048,576 tokens the search spans 262,144 compressed slots. These need not be adjacent or occupy one physical page. Independently, C:/vllm-ascend at fc0b89313, vllm_ascend/attention/turboquant_config.py:224 sets the kernel block to 128 tokens.
- **Published retrieval metrics.** The original bilingual reference follows report-rows.txt, rows 8–16. Recall uses the 1M-token run. Rank, Spearman correlation and counterfactual phase error use unweighted averages across the four lengths in retrieval-sweep.csv, as in summarize_faithful_dsv4_ablations.py:107–128. For two-bit E8 these are 346.7, 0.993521 and 8.13°. For LM4 they are 298.5, 0.992616 and 5.24°. The underlying rotary lanes remained unquantized.
- **KVarN.** [Table 1](https://arxiv.org/html/2606.03458v1) reports Qwen3-4B AIME24 mean accuracy of 60.0% with 2/2-bit KVarN (2.3 bits per element including overhead) and 61.1% with FP16. The published test did not evaluate this E8 integration.
- **Budget and performance.** The 128 MiB cap less 80–96 MiB of compressed K2V2 leaves 32–48 MiB before overhead. Any additional KVarN coefficients reduce space for FlashKV. When FP16 cannot run on the target at 1M, shorter paired tests and a larger reference system cannot establish the target hardware throughput ratio. Offload and extrapolation are excluded from acceptance evidence.
- **Nominal precision.** The author specifies 2, 3 and 4 bits per coordinate, corresponding to 16-, 24- and 32-bit E8 codewords. Validate packed retrieval and account for scales and physical alignment separately. LM3 implementation history comes from the project owner. The production capability table in C:/Ascend/turboquant-core/benchmarks/README.md:114 marks LM3 unsupported. No LM3 speed measurement is assumed.
- **Other primary results.** The supplied *TurboQuant Deferred & Hybrid Paged KV-Cache Acceleration* report, §§2.1–2.2, 3.1, A.2 and C.1–C.3 supplies the GLM estimates, QA scores and timings. Selected rows appear in report-rows.txt. No NPU experiments were rerun.
- **QA arithmetic.** Four English QA rows yield 61.7400 FP16 and 61.7425 LM4. The report gives 61.77 for LM4. The earlier probation presentation, slide 7, agrees with 61.74. The three multi-hop means and 2.73-point loss agree with the original proposal. The two largest drops account for 7.31 / 8.18 = 89.36%. Chinese retrieval used different parsers, and DuReader used a different prefill policy, so neither supports a clean comparison.
- **Storage.** The 3.2× batch-two read ratio cannot verify the draft’s roughly 3× allocation claim. The GLM model follows §2.2 table ranges, with equal K and V. Section 2.2 mentions a 16-bit scale over 128 lanes, which alone would add 0.125 bits, below its scalar table minimum of 0.25. The MLA lattice formula with one metadata bit gives 4.44 bits at two bits with BF16 RoPE, versus 3.58 tabulated. No MLA values enter the budget. The FP16 example borrows the 4 + 128 policy from Appendix B.2 and counts an extra copy before page rounding. The standalone layout comes from vllm-ascend/docs/source/developer_guide/turboquant_e8_standalone.md, with 64 × (32 × 2 + 4) bytes per plane.
- **Quality control.** control.json contains the first two results from C:/Research/key_reversal_reproduction.json, interpreted with KEY_REVERSAL_REPORT.md. Both use reference V at layer 3. The draft’s roughly 4% full OSCAR comparison was omitted because it does not isolate a V-only E8 effect. KVarN and OSCAR remain experiments.
- **Timing.** Batch two reports TQ / FP16 latency of 1.0020, rounded to 1.00. The single-request kernel comparison uses FP16 / TQ. Figure 5 shows dependencies only. The 47.1× TTFT increase applies to the reported English retrieval build. See [the prefill review](Prefill-review.md) for graph eligibility, writer selection, the host planner check and matched NPU experiments. No 1M whole-model throughput gain has been demonstrated here.

## Rebuild

The English build applies the revised paragraphs on pages 3 and 4 to the preserved PDF with PyMuPDF. Other published pages retain their original layout. Both EN and RU targets append the complete LongBench v1 table from longbench-v1.csv to the PDF and Markdown, on page 9 with a link on page 3. Page 10 contains the glossary in both formats. The optional EN-reference target renders the bilingual reference source. The optional RESULTS target creates stand-alone tables. Keep the Markdown files beside figures/. Russian labels are in labels-ru.txt. Run the following from the extracted directory with Python 3.11 or later. SVG generation and aggregate checks use only the standard library. The PDF uses Arial from Windows Fonts. Set FONT_DIR to an equivalent folder containing arial.ttf, arialbd.ttf, ariali.ttf and arialbi.ttf on other systems.

```sh
python verify.py
python figures.py
python -m pip install reportlab==5.1.3 pymupdf
python build.py EN
python build.py RU
python build.py NOTE
python check_pdf.py
```

The build regenerates figures/EN and figures/RU from figures.py. It leaves figures/EN-refined intact. The optional --proof flag and python check_pdf.py use PyMuPDF. Checks cover the supplied PDF checksum, each published PDF against its Markdown and figures, and the Russian numbers against the English reference. All chart text remains editable and the PDF contains vector shapes and embedded fonts. The source rows and scripts reproduce the charts and calculations, not the underlying NPU runs.
