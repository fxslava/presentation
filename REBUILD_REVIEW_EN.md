# English technical review

Output: `OSCAR_KVarN_Technical_Review_EN.pptx`, 15 slides, seven embedded MP4s.
Source: `OSCAR_KVarN_Technical_Review_RU_3.pptx`. The source and Russian media
remain unchanged. English media and final posters live in `review_en_assets`.
Private data, previews and verification reports live in `review_build/en`.

## Rebuild

Use the bundled Node runtime and `@oai/artifact-tool` located by the desktop
`load_workspace_dependencies` tool. Link `review_build/en/node_modules` to that
runtime's Node packages. The Python environment needs the dependencies already
used by the existing animation scripts.

1. `python review_en_animations.py --prepare --all`
2. Copy `review_en_builder.mjs` into `review_build/en/build.mjs`, then run that
   copy with the bundled Node executable. It imports the original deck and
   authors editable English text, tables and the vertical memory diagram.
3. `python review_en_package.py` adds native media relationships and autoplay
   timing to the Artifact Tool draft, plus editable mathematical subscripts.
4. `python verify_review_en.py --videos --motion --text --deck review_build/en/english-media-candidate.pptx`
5. Finalize the candidate with the presentation skill's `finalizePresentation`
   helper, requiring 15 slides, 9144000 × 5143500 EMU, native tables on slides
   2, 9, 12, 13 and 14, and the source Calibri font policy. Render and inspect
   all 15 final slides before copying the verified output to the workspace root.

For a single video, use `python review_en_animations.py --name STEM`.
All stems appear in `SPECS` in that script. The manifest includes video hashes.

## Media behavior

- 1920 × 1080, H.264 / yuv420p, 20 fps, no audio.
- Exactly 50 static frames at the end of every video, a 2.5-second hold.
- The poster uses the final frame. There is no reverse/reset branch.
- Videos occupy the whole slide. The logo and `NN / 15` folio are baked into
  every frame, with no slide-level logo or number overlays.
- Logo placement matches measured bounds in the saved static template.
- OOXML `repeatCount="1000"` represents one playback. The literal value `1`
  can truncate playback in PowerPoint. See Microsoft's MS-OI29500,
  Part 1 Section 19.5.33:
  https://learn.microsoft.com/en-us/openspecs/office_standards/ms-oi29500/02b2312e-9700-42e0-8a19-b2af1ba83a20
- Native PowerPoint playback cannot be certified without opening the deck
  there. The automated checks decode every frame and inspect media timing XML.

## Scientific qualifications

- Hadamard preserves covariance eigenvalues and each token norm. The 2D cloud
  remains an ellipse after rotation. Similar coordinate variances do not prove
  isotropic covariance, a circular cloud, or whitening.
- Stage 2 uses exactly the same learned symmetric 1D Lloyd-Max levels on X and
  Y. The grid stays uniform during rotation, then both thresholds and centroids
  move simultaneously. The partition remains rectangular.
- Slide 8 plots raw `|x|`, not `x / RMS_token`. Its measured median increases
  from 0.627 to 1.047 after FWHT. Raw IQR need not shrink. Magnitude histograms
  are one-sided, and mixtures of burst tokens need not become globally Gaussian.
  The top chart shows token RMS divided by block median RMS. FWHT leaves this
  chart invariant. VarN balances the coded tile, with inverse scales retained.
  Restored score-error variance is 51.149 versus 3.866 in this synthetic sample.
- Slide 10 deliberately shows a labeled separable diagnostic, token envelope
  times spectral importance, rather than fabricated reconstruction error. Its
  fixed mild-gamma scale shows spectral ratio 1.72 to 1.00, followed by temporal
  envelope ratio 8 to 1. Real algorithm ordering still needs validation.
- Slide 11 is a separate synthetic residual experiment on a balanced unit-RMS
  tile with ring-shaped 2D geometry. Both codebooks fit the same toy tile.
  Scalar product coding versus 16-codeword joint VQ yields coded-domain MSE
  0.046719 versus 0.010140. This is an in-sample demonstration, not an LLM
  benchmark or a held-out rate-distortion estimate. Scales/codebooks are excluded
  from the equal 2-bit payload rate.
- OSCAR's BF16 recent protection does not discard attention to old history.
  The requested SWA/Recent label has an explanatory note on the slide.
- DeepSeek-V4 uses CSA/HCA. Its published FP4 QAT covers MoE expert weights and
  CSA indexer QK activations. It does not establish optimal INT2 coding of every
  compressed KV coordinate. Zero incremental benefit from preconditioning is
  posed as an empirical null hypothesis.
- All paper values on the evidence slides retain their original model and
  evaluation scope. Qwen window scores are five-task means, Gemma values are
  AIME25, and TurboQuant results are single-run with mixed precision disabled.
  Full source links and interpretation details are in English speaker notes.

No claim here proves universal optimality of the composed pipeline or makes
measured preconditioning gains redundant.
