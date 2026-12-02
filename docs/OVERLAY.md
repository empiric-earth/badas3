# Video overlay

`badas3.overlay` turns one video into one 16:9 video: the source camera on the left, the ego trail and
the K=6 candidate futures drawn on a heading-up map beside it, and collision risk, speed and the
whole-clip timeline as cards underneath, all from one BADAS-3.0 pass. This is the canonical BADAS
overlay: one style, as code (`OverlayStyle`), so every clip rendered with the library looks the same.

```
python -m badas3.overlay drive.mp4 --out drive_overlay.mp4                 # infer + render
python -m badas3.overlay drive.mp4 --out drive_overlay.mp4 --session drive.npz   # cache the inference
python -m badas3.overlay drive.mp4 --out cut.mp4 --session drive.npz --render-only --t-start 50 --t-end 70
```

```python
from badas3 import BADAS3Model, BADAS3VideoProcessor
from badas3.overlay import OverlaySession, render_video

model = BADAS3Model.from_pretrained("empiricearth/badas-3.0").to("cuda")
processor = BADAS3VideoProcessor.from_pretrained("empiricearth/badas-3.0")
session = OverlaySession.run(model, processor, "drive.mp4")      # every per-window output + the assembled trail
session.save("drive.npz")                                         # the renderer never runs the model
render_video(session, "drive.mp4", "drive_overlay.mp4")
```

## What is drawn

The frame height is `--panel-h` (default 1080); the width follows 16:9. Type: Geist for language,
Geist Mono for the bracketed eyebrows and micro-labels, STIX Two Text Italic for the statistics and
equations. Colour: the ten palette colours and the two data colours, nothing else
(`tests/test_overlay.py` checks it). The faces, their OFL licences and the lockup ship as package data.

| element | source | style |
|---|---|---|
| the picture | the source frame, whole, at native aspect | an evidence card: square corners, hairline border, grey uppercase tab `CAMERA · FORWARD`; the equation `t = 104.0 s` set under it; a rule along its top in the band colour once risk passes caution |
| past trail | the trajectory assembler (exp005 stitcher) over the whole clip, interpolated to every display frame | Atmospheric Blue, solid, fading with age; callout `MEASURED` at its tail |
| futures | the K=6 anchored modes of the trajectory head, 6.4 s at 10 Hz | argmax mode Fired Earth, solid, callout `FORECAST · +6.4 S` at its head; alternates with probability >= 0.02 dashed in Weathered Slate |
| ego marker | fixed at 66 percent down the trace, heading up | a quartz capsule with the filled callout `EGO · NOW` |
| world field | 10 m, world-fixed: it slides and rotates with the ego | a faint dot field on the ground; a 10 m scale bar |
| collision risk | the production risk smoother over the raw per-window probabilities | a statistic card: `60%` in STIX Italic, Fired Earth; the band word (Low / Elevated / High at 0.5 / 0.8) after a square in the data colour; `p = 0.60` |
| speed | the assembled trail's fused speed at the display time | a statistic card with a speedometer (240 degree hairline track, the value as a Fired Earth arc, a quartz needle) and the reading `17` KM/H beside it; `v = 17 km/h` |
| timeline | the whole clip's smoothed risk on the display time axis, coloured by band, with a cursor at the present; the column under the cursor is the value the risk card shows | a statistic card with the strip, `0` and `186 S`; `T = 186 s` |

Update rates. The display runs at the source frame rate (an integer step down with `--out-fps`).
The ego pose, trail and speed are interpolated from the assembler's 0.1 s grid every display
frame, so the car moves continuously. The futures refresh at the model's 8 Hz and are blended
linearly between consecutive updates so they never snap: during the interval after update n the
drawing moves from the futures of update n-1 to those of update n. Across updates the futures are
smoothed in control space (`ema`, default 0.5): mode k is the same fixed anchor in every window, so
smoothing the controls of mode k is well defined; the smoothed controls are then decoded with the
trail's fused speed at the anchor, so the future leaves the trail at the speed the trail was drawn with.

Frame convention. Everything is in the model's frame: x forward, y left, heading counter-clockwise
positive. `BevGeometry.world_to_px` maps that directly to pixels (a left turn draws left of the
marker). Do not negate y anywhere in the overlay; `tests/test_overlay.py` checks both turn directions.

## The two stages

**Inference (`OverlaySession.run`).** Decodes the video once, sequentially; keeps the model
frames (model frame k is source frame round(k / 8 x fps)), each resized by the processor's contract
(256x256 INTER_AREA, RGB, ImageNet mean/std). Windows are END-anchored: anchor k (k >= 15) is model
frames k-15..k at time k / 8 s. The encoder runs batched under bf16 autocast, the heads in float32
on the tokens (`BADAS3Model.from_tokens`). The assembler runs on every 0.5 s anchor (the stride the
stitcher was trained at) plus the last one and returns positions, heading, fused speed and yaw rate
on the 0.1 s grid. The production risk smoother runs causally over the raw probabilities. Finally a
frame-convention self-check prints the sign agreement of the yaw rate between the trail, the chosen
future's first 0.5 s and the pose head over windows where both exceed 0.05 rad/s; expect at least
0.95 on any clip with turns. The whole session is a dataclass of numpy arrays (`save` / `load` as
`.npz`), so rendering, re-rendering with other parameters and downstream analysis never touch the model.

**Rendering (`render_video`, `iter_states`, `render_frame`).** `render_frame(state, geometry, style)`
is a pure function of an `OverlayState` (camera frame, ego pose, speed, risk, trail, futures,
probabilities, risk history, progress). `iter_states` builds one state per display frame from a
session; `BevGeometry.fit` fixes the map scale once per clip: pixels per metre =
min(width / 60 m, (ego row - 20 px) / p95 forward reach of the chosen future), the reach clamped to
at least 20 m, so a 130 m highway forecast stays on screen and a 15 km/h robot stays readable.

Because the scale is fitted per clip, two clips are not at the same scale. That is right for demos
and wrong for benchmark comparisons; the benchmark renders in `badas3.eval` keep their own style.

## Parameters that are meant to vary

| where | knob | default |
|---|---|---|
| `render_video` / CLI | `panel_h` (frame height), `ema`, `blend`, `out_fps`, `t_start`, `t_end`, `label`, `crf` | 720, 0.5, on, source rate, whole clip, style caption, 18 |
| `OverlaySession.run` / CLI | `profile` / `--profile P.json` (the source's presentation and speed factor; `--speed-factor K` for a known factor), `speed_source` (`head`, `fewshot`, `sensor` with a `speed_mps(t)` callable; Python only), `batch_size`, `stitch_stride_s` | none, model config, 16, 0.5 s |
| `OverlayStyle` | colours, thresholds, sizes | the BADAS design language |

Everything else is style as code.

## Streaming

`badas3.overlay.streaming.StreamingOverlay` feeds the same `render_frame` from a live
`StreamingSession`: one composed frame per pushed camera frame at the model rate. It is causal, so
it differs from the offline renderer in three ways: the trail is the assembler's trajectory so far
and its newest 1.9 s (`provisional_from_index`) is drawn thinner because later windows will still
move it; the map scale and dial range are fixed up front (`reach_m`, `v_max_mps`); the futures are
the latest window's, decoded with that window's speed, with no blend towards a next update that has
not happened. The offline trail is not causal: at time t its newest 1.9 s already uses windows
anchored up to 1.9 s later, which is right for a processed video.

## Performance

Measured on one A100 with the fp32 weights and bf16 autocast on the encoder: inference 1,470
windows (a 185 s drive) in about 90 s at batch 16; assembly 369 windows in under 2 s; rendering
about 40 frames per second single-threaded at 1820x720 (5,568 frames in 138 s). A 13 s
clip runs end to end in about 15 s. The writer pipes frames to ffmpeg (libx264, crf 18, yuv420p,
faststart); without ffmpeg it falls back to OpenCV's mp4v writer.

## Regression clips

The session statistics printed by `OverlaySession.run` (path length, net heading, yaw-rate sign
agreement) plus the speed range and risk peak of the saved session are the overlay's regression
signals. On the shipped sample (`examples/data/nexar_collision_sample/clip.mp4`, 13 s) the reference
run gives speed 0 to 20 km/h, risk peak 1.00, a 21 m trail and a net heading of 2 degrees.
