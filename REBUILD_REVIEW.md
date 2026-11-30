# OSCAR / KVarN: 14-slide Russian review, revision 3

The deck reuses `Title.jpg`, `Slide.jpg`, `deck_style.py` and the original
native layout/autoplay helpers in `setup.py`. Previous deck and builder
versions are preserved in `review_build/v1_archive`.

Revision 3 is saved as `OSCAR_KVarN_Technical_Review_RU_3.pptx`. The current
14-slide deck was selected as the source. The eight non-animated slides are
preserved. Slides 4, 5, 6, 7, 8 and 10 now have an edge-to-edge movie with
only the supplied Huawei logo and a top-right folio over it. Video headers
reserve space for these overlays.

## Rebuild

Run in `C:\presentation`:

```powershell
python review_animations.py --prepare --all
python verify_review.py --videos
python review_update_v3.py --input OSCAR_KVarN_Technical_Review_RU.pptx --output OSCAR_KVarN_Technical_Review_RU_3.pptx
python verify_review.py --deck --source OSCAR_KVarN_Technical_Review_RU.pptx
```

Each video also has an individual Python entry point with the same stem.
`review_builder.py` can create a complete deck from the authored text;
`review_update_v3.py` is the targeted route that preserves source edits.
Python dependencies: numpy, scipy, matplotlib, Pillow, python-pptx and
imageio-ffmpeg. PDF inspection additionally uses pypdf and pymupdf.

## One-shot playback

All six embedded videos are 1920×1080, H.264/yuv420p, 20 fps. Each renderer
ends at its final transformed state and appends exactly 50 identical raw
frames: a 2.5-second static hold. There is no reset or reverse branch.
The poster image is also the final frame.

| Slide | Video | Duration | Frames |
|---|---|---:|---:|
| 4 | quant_stage1_uniform.mp4 | 10.5 s | 210 |
| 5 | quant_stage2_lloydmax.mp4 | 12.5 s | 250 |
| 6 | quant_stage3_vq_packing.mp4 | 12.5 s | 250 |
| 7 | oscar_spectral_vs_hadamard.mp4 | 8.0 s | 160 |
| 8 | kvarn_temporal_scores.mp4 | 14.5 s | 290 |
| 10 | pipeline_oscar_kvarn_vq.mp4 | 17.5 s | 350 |

PowerPoint OOXML counts repeats in thousandths. One full playback is
`p:cTn repeatCount="1000"`, not `"1"`. Microsoft explicitly warns that
values below 1000 do not run the time node to completion:
https://learn.microsoft.com/en-us/openspecs/office_standards/ms-oi29500/02b2312e-9700-42e0-8a19-b2af1ba83a20

The media timing nodes use `fill="hold"`, `restart="never"`, and the exact
video duration. `showWhenStopped="1"` preserves the visible movie. No
autoRev, autoReverse or rewind attributes are emitted. No indefinite repeat
count remains. The two previous review video names are compatibility
aliases for the new one-shot temporal/VQ movies. Historical TurboQuant
assets that are not used in this deck remain unchanged.

## Evidence and scientific interpretation

- The three quantization videos share one deterministic anisotropic sample,
  18,000 training points, and 6,000 independent test points. All have 16
  reconstruction centroids per 2D vector: 2 bits per coordinate. Codebook
  and scale storage are excluded from that payload comparison.
- Uniform INT2 uses one block range. Lloyd-Max learns each coordinate
  independently after FWHT plus a sign flip. Joint VQ exploits the remaining
  correlation. These are general 2D Voronoi cells, not an E8 implementation.
- A covariance eigenbasis removes off-diagonal entries. Hadamard then
  equalizes the diagonal but can reintroduce correlations. Equal importance
  does not mean whitening or guaranteed Gaussianity. Spectral error bars
  use an explicitly labelled synthetic frozen-error surrogate.
- Revision 3 starts both spectral panels at the same strongly correlated
  covariance. Only the right panel rotates into its eigenbasis in 0–2.5 s.
  Both panels then follow the same continuous orthogonal Hadamard path
  in 2.5–5.5 s. The remaining 2.5 s is the final static comparison.
- KVarN balances the coded tile and restores saved scales on decompression.
  Its comparison measures variance of **score error**, not smoothing of
  intended attention scores. The opening FWHT interpolation is orthogonal
  and preserves token norms at every animation frame.
- The temporal scene shows the signed component distribution normalized by
  per-token RMS, plus moving ±median(|z|) lines and symmetric IQR(|z|)
  bands. Its excess kurtosis changes from +3.01 to −0.35 in this example.
  Score-error variance is calculated from quantized, reconstructed data on
  every frame. During VarN, dual scales interpolate geometrically.
- The primitives address different objectives: importance, token scales and
  joint codeword geometry. Revision 3 visualizes a shared weighted residual
  metric for this example, without claiming universal monotonic improvement
  or a proven joint LLM benchmark result.
- The revision 3 pipeline plots query-weighted residual energy after
  reconstructing the original space. A single fixed LogNorm/colorbar from
  −30 to +10 dB applies to all stages. Its normalized weighted MSE is
  3.567, 3.389, 0.375 and 0.072, including the initial scalar baseline.
  The final VQ step reduces that residual by 80.7% in this synthetic block.
- OSCAR PDF tables 2, 4, 5, 30 and 32 were checked on pages 6, 8, 37 and 38.
  GLM-4.7's OSCAR-to-QuaRot mean gap is **3.02 pp**. The **0.01 pp** gap is
  to TurboQuant, which has a different BPE and a single-run entry.
- Table 4 has matched-window evidence for substantial spectral benefit on
  Qwen3-8B. It prevents attributing all gains to BF16 windows alone.
- DeepSeek-V4 §5.2.1 describes FP4 QAT for MoE expert weights and the CSA QK
  indexer. It does not establish that all KV latent coordinates are optimal
  for INT2 or that every preconditioner is redundant. Those stronger claims
  are framed as hypotheses requiring controlled experiments.
- GLM-5.2's GPQA 81.3% to 68.7% result is retained with the 32K cap and the
  14% to 28% truncation confound.

Per-slide speaker notes link the primary papers. The conclusion prioritizes
hardware-efficient VQ codebooks, lookup/decode kernels and full serving
measurements without treating untested architectural hypotheses as facts.

## Validation

`verify_review.py --videos` decodes every active movie, checks duration and
frame count, and compares all 50 decoded tail frames. `--deck` checks all
six embedded media hashes, one-shot timing, no reverse/rewind, slide count,
exact full-bleed video geometry and absence of redundant text/badges. With
`--source`, it compares all eight untouched slide XML/relationships/notes
byte for byte. Unchanged text slides retain their hexagon exclusion region.

Final slides are rendered and inspected with the bundled Artifact Tool.
Microsoft PowerPoint is not installed, so native PowerPoint playback is
not directly tested. QA records and PDF evidence renders are in
`review_build/v3`. Prior revision records remain in `review_build/v2`.
