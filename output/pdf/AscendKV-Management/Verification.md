# Editorial and verification notes

The proposal preserves the author’s independent E8 work and separates the original assignment, prototype, proposed integration and acceptance tests. Seven vector figures replace repeated tables. The final page pairs the decode target with measured prefill risk. All three original targets apply to one configuration. Agent parity remains an additional goal.

## Evidence and limitations

- **Primary results.** The supplied *TurboQuant Deferred & Hybrid Paged KV-Cache Acceleration* report, §§2.1–2.2, 3.1, A.2 and C.1–C.3, is the source for the benchmark tables. Selected rows appear in report-rows.txt. The checks use published aggregates. Individual predictions, synthetic trial counts and FlashKV traces were unavailable. No hardware experiments were rerun.
- **QA arithmetic.** Four English QA rows yield 61.7400 FP16 and 61.7425 LM4. The report gives 61.77 for LM4. The earlier probation presentation, slide 7, agrees with 61.74. The three multi-hop means and 2.73-point loss agree with the original proposal. The two largest drops account for 7.31 / 8.18 = 89.36%. Chinese retrieval used different parsers, and DuReader used a different prefill policy, so neither supports a clean comparison.
- **Storage.** The 3.2× batch-two read ratio cannot verify the draft’s roughly 3× allocation claim. The GLM model follows §2.2 table ranges, with equal K and V. Section 2.2 mentions a 16-bit scale over 128 lanes, which alone would add 0.125 bits, below its scalar table minimum of 0.25. The MLA lattice formula with one metadata bit gives 4.44 bits at two bits with BF16 RoPE, versus 3.58 tabulated. No MLA values enter the budget. The FP16 example borrows the 4 + 128 policy from Appendix B.2 and counts an extra copy before page rounding. The standalone layout comes from vllm-ascend/docs/source/developer_guide/turboquant_e8_standalone.md, with 64 × (32 × 2 + 4) bytes per plane.
- **Quality control.** control.json contains the first two results from C:/Research/key_reversal_reproduction.json, interpreted with KEY_REVERSAL_REPORT.md. Both use reference V at layer 3. The draft’s roughly 4% full OSCAR comparison was omitted because it does not isolate a V-only E8 effect. KVarN and OSCAR remain experiments.
- **Timing.** Batch two reports TQ / FP16 latency of 1.0020, rounded to 1.00. The single-request kernel comparison uses FP16 / TQ. Figure 5 shows dependencies only. The 47.1× TTFT increase applies to the reported English retrieval build. See [the prefill review](Prefill-review.md) for graph eligibility, writer selection, the host planner check and matched NPU experiments. No 1M whole-model throughput gain has been demonstrated here.

## Rebuild

Keep both Proposal-EN.md and Proposal-RU.md beside figures/. Russian labels are in labels-ru.txt. Run the following from the extracted directory with Python 3.11 or later. SVG generation and aggregate checks use only the standard library. The PDF uses Arial from Windows Fonts. Set FONT_DIR to an equivalent folder containing arial.ttf, arialbd.ttf, ariali.ttf and arialbi.ttf on other systems.

```sh
python verify.py
python figures.py
python -m pip install reportlab==5.1.3
python build.py EN
python build.py RU
```

The build regenerates the SVGs, so preserve manual changes in figures.py. The optional --proof flag and the cross-language comparison (python check_pdf.py) use PyMuPDF. All chart text remains editable and the PDF contains vector shapes and embedded fonts. The source rows and scripts reproduce the charts and calculations, not the underlying NPU runs.
