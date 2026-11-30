# OSCAR / KVarN: 14-slide Russian review

The deck reuses `Title.jpg`, `Slide.jpg`, `deck_style.py` and the original
native layout/autoplay helpers in `setup.py`. Previous deck and builder
versions are preserved in `review_build/v1_archive`.

## Rebuild

Run in `C:\presentation`:

```powershell
python review_animations.py --prepare --all
python verify_review.py --videos
python review_builder.py
python verify_review.py --deck
```

Each video also has an individual Python entry point with the same stem.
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
| 7 | oscar_spectral_vs_hadamard.mp4 | 14.5 s | 290 |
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
- KVarN balances the coded tile and restores saved scales on decompression.
  Its comparison measures variance of **score error**, not smoothing of
  intended attention scores. The opening FWHT interpolation is orthogonal
  and preserves token norms at every animation frame.
- The pipeline uses different objectives at each stage (importance diagonal,
  token standard deviations, then reconstruction MSE). It does not claim
  one universally monotonic loss or a proven joint LLM benchmark result.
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
canvas bounds and exclusion of text from the lower-right hexagon region.

Final slides are rendered and inspected with the bundled Artifact Tool.
Microsoft PowerPoint is not installed, so native PowerPoint playback is
not directly tested. QA records and PDF evidence renders are in
`review_build/v2`.
