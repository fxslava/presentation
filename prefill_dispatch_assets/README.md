# Prefill dispatch animation

Run from the repository root:

```powershell
python prefill_dispatch_animation.py --preview
python prefill_dispatch_animation.py --render
```

Outputs:

- `output/prefill_dispatch_efficiency.mp4`: 1920 × 1080, 30 fps, 36.5 seconds,
  H.264 High profile, yuv420p, no audio, fast-start MP4.
- `output/prefill_dispatch_efficiency_poster.png`: final comparison frame.
- Private checkpoints, encoding log and manifest are written beneath the ignored
  `probation_build/prefill_animation_qa/` directory.

The source is deterministic and uses Pillow, Arial from Windows, and the FFmpeg
binary supplied by `imageio_ffmpeg`. The original presentation is unchanged.

## Sequence

| Time | Action |
| --- | --- |
| 0–3 s | 512 input-token glyphs and four empty 128-token KV pages |
| 3–4 s | One green 512-token chunk request |
| 4–6.1 s | One launch, followed by one parallel page-update wave |
| 6.1–11.5 s | Four completed green pages and the short normalized timeline |
| 11.5–14 s | Reset and queue four red page requests |
| 14–22.4 s | Four sequential calls, 2.1 s per schematic dispatch interval |
| 22.4–26 s | Four completed red pages and the four-interval timeline |
| 26–34 s | Side-by-side comparison and stacked timelines |
| 34–36.5 s | Identical final frames for a 2.5-second hold |

## Interpretation

The illustration is scoped to one KV-cache update operator, not every kernel in
the model's prefill pass. The chunked path assumes enough NPU capacity to expose
four-page parallelism. For the schematic comparison, one parallel work wave and
one serialized page call use equal normalized dispatch durations.

Let `L` denote launch overhead and `E` the work/epilogue duration. The colored
timeline compares one `L + E_wave` interval with four sequential `L + E_page`
intervals. The total model formulas also contain the shared `T_base` term.
Consequently, a 4× dispatch-path bar does not establish a measured 4× total TTFT
ratio. Real results depend on batching, operator fusion, scheduling, occupancy,
and page/chunk sizes.

The complete Huawei logo is the official image previously used by the deck:
https://www.huawei.com/-/media/hcomponent-header/1.0.1.20261113101747/component/img/huawei_logo.png
