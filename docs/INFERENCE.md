# Inference: one video, a folder, a camera or a stream

```bash
pip install "git+https://github.com/empiric-earth/badas3.git@3.14.19"
python -m badas3 run drive.mp4 --overlay drive_overlay.mp4
```

`python -m badas3 run` is the one entry point over the package's pieces: the frame pipeline (`badas3/pipeline.py`),
the model or a TensorRT engine, the production `RiskSmoother`, the stitcher (`assemble_trajectory` /
`TrajectoryAssembler`), `StreamingSession` and the overlay renderer. It writes, per video:

* `<stem>.badas3.jsonl` (or `--out x.parquet`): one row per 2 s window, 8 per second once 16 frames are in:
  `t`, `risk_raw`, `risk` (smoothed), `alert` (`none` / `elevated` at 0.5 / `high` at 0.8 on the smoothed risk; the
  production thresholds, `config.risk_alert_thresholds` overrides them), `speed_mps`, `speed_head_mps`, `trajectory`
  (the model's pick, 64 x 2 m, x forward, y left, 10 Hz from t + 0.1 s), `modes` and `mode_probs` (the six ranked
  futures), `pose` (the recovered past 1.9 s, anchor frame).
* `<stem>.badas3.trail.csv`: the assembled long trajectory on the 0.1 s grid from the first frame on (t, x, y, heading, speed, yaw rate).
* with `--overlay`: the overlay video (camera | bird's-eye view, see [OVERLAY.md](OVERLAY.md)).

| option | meaning |
|---|---|
| `INPUT` | a video file, a folder (every video below it), a `.txt` / `.csv` list, a camera index or an `rtsp://` / `http://` URL |
| `--stream` | causal: `StreamingSession`, one model tick per 8 Hz frame, each row written as it is produced; the rows carry the offline fields plus `assembled_xy` (the assembled position, on the ticks that fed the stitcher, every 0.5 s), and the trail is written when the stream ends (the last window closes it, as offline). Without `--out`, a video file streams to `<stem>.badas3.jsonl` beside it with `clip_id` = stem, as offline; a camera or URL to `stream.badas3.jsonl` |
| `--mode fast` / `reference` | preprocessing (below); `fast` is the default |
| `--engine eager` / `compile` / `tensorrt --plan P` | the backbone: eager PyTorch, `torch.compile` (max-autotune, minutes once per process), or a TensorRT engine (`badas3.export.build_tensorrt_engine`) |
| `--speed-source head` / `sensor --sensor-speed S.csv` / `fewshot` | the speed the futures and the trail are integrated with ([README](../README.md#choosing-the-speed-source)): the model's own (the default without a speed factor), a sensor's, or head speed x the source's speed factor (the default with `--profile` or `--speed-factor`) |
| `--profile P.json` | the saved profile of this video source: its presentation before the resize and its calibration factors, nothing fitted ([below](#the-source-profile-preprocess-calibrate-predict)) |
| `--speed-factor K` | a known speed factor instead of a profile: speed used = K x head speed, applied once (`SourceProfile.fixed(K)`; not together with `--profile`) |
| `--model ID_OR_DIR --revision R` | any `from_pretrained` source: the hub id, a tag or commit, or a local directory (a fine-tuned head saved with `save_pretrained` / `push_to_hub` loads the same way) |
| `--batch-size`, `--device`, `--decode auto` / `cv2` / `torchcodec` | windows per forward (16), the device, the decoder (`auto` is cv2; `torchcodec` decodes on the GPU when installed) |

In Python:

```python
from badas3.pipeline import load, run_video, run_stream
model, engine = load("empiricearth/badas-3.0", engine="compile")
r = run_video(model, "drive.mp4", engine, mode="fast")      # RunResult: numpy arrays per window + the trail
r.risk, r.alert, r.top, r.trail_positions
r.write("drive.jsonl"); session = r.to_overlay_session()    # badas3.overlay.render_video(session, "drive.mp4", "out.mp4")
for row in run_stream(model, "rtsp://camera/stream"):         # causal rows, as they happen
    ...
```

## Where the risk comes from: heatmap and hazard

`badas3.hazard` explains the collision risk of a window in the picture: a heatmap of what drives the score, and the
hazardous road user segmented out of it.

```python
from badas3 import BADAS3Model, BADAS3VideoProcessor
from badas3.hazard import hazard_map, segment_hazard, draw_hazard

inputs = processor(frames, return_tensors="pt").to("cuda")      # one or more 16-frame windows
hmap = hazard_map(model, inputs["pixel_values_videos"])[0]      # HazardMap: risk, cells (16 x 16), all_steps (8 x 16 x 16)
obj = segment_hazard(frames[-1], hmap)                           # HazardObject (mask, box, label, share) or None
image = draw_hazard(frames[-1], hmap, obj)                       # RGB, the window's last frame with heatmap and outline
```

**The map.** The risk head is a single learned query that attends over the window's 2048 backbone tokens (8 tubelets x
a 16 x 16 grid of patches) before an MLP scores the risk. `hazard_map` reads that head, from the processor's input or
from the tokens of a forward run (`tokens=`), and returns the map of the newest tubelet (the last 2 frames, which carry
about half of the head's attention), normalised to sum 1. The gradient it needs runs through the risk head only, so it
costs milliseconds. Methods:

| `method` | what it is |
|---|---|
| `attention_x_gradient` (default) | the head's attention times the positive part of gradient x token: the tokens the head reads **and** that raise the risk |
| `gradient_x_token` | the positive part of gradient x token alone |
| `attention` | the head's attention alone (heads averaged), no gradient |

`HazardMap.to_frame(h, w)` upsamples the map over a frame; `share_in(mask)` is the share of the map inside a mask. The
map is defined on the model input, the whole frame squashed to 256 x 256; with a source profile (`processor(...,
profile=p)`, a presentation canvas), pass the same `profile=` to `to_frame`, `share_in`, `segment_hazard` and
`draw_hazard`.

**The hazard.** A heatmap is good at saying which road user is dangerous and poor at drawing its edges: 1 to 2 s before
contact a hazard covers a few of the 256 cells (a median 2.8% of the frame on DCA-Bench), and every threshold of the map
(top-k cells, a share of its mass, a fraction of its peak) either spills onto road and sky or cuts the vehicle short:
the best mean IoU of such a region is 0.17, where the best any set of cells could reach is 0.68. `segment_hazard`
therefore lets the map choose and a segmentation model outline. It segments the road users in the window's last frame
(person, bicycle, car, motorcycle, bus, truck) and returns the one holding the largest share of the map. It returns
None when the risk is below `min_risk` (0.5; at low risk the attention rests on neutral places, a corner or the
dashboard) or when no road user holds `min_share` (5%) of the map (the map points at glare, a pole, something the
segmenter does not see).

**Smoothed risk.** One window's raw risk can flicker from window to window. On a stream of consecutive windows,
`smooth_risk(maps, RiskSmoother(model.config.risk_smoothing, rate_hz=model.config.fps))` runs the production smoother
(the one `StreamingSession` and `python -m badas3` use: spike damping, rise/fall EMA, rate limit) and sets each map's
`risk_smoothed`; `segment_hazard` and `draw_hazard` then gate on it (`HazardMap.gate_risk`, the raw risk when nothing
was smoothed). Pass the same smoother batch by batch to keep its state. The measurements below gate single windows on
the raw risk.

The default segmenter is torchvision's Mask R-CNN (ResNet-50 FPN v2, COCO weights, about 180 MB on first use), road
users scored at least 0.5, duplicate masks suppressed. It needs torchvision built for the installed torch (install it
from the same index as torch; a mismatched build breaks `import transformers`, so badas3 does not pull it in). Any segmenter can be passed as
`segmenter=`: a callable frame (HxWx3 uint8 RGB) -> list of (mask HxW bool, label, score).

**Measured.** On the 100 DCA-Bench incidents, at the benchmark's own window (1 to 2 s before contact, the
reconstruction's undistorted 1280 x 720 view): the ground truth is the reconstruction's collision partner (the road user
that comes closest to the ego), matched to a YOLO11x-seg instance on the window's last frame, whose mask is the hazard.
80 incidents qualify (in 19 the hazard is not in view yet, 1 is not matched); every mask was reviewed. On the 59 with
risk >= 0.5:

| | Map peak on the hazard | Within one cell | Picks the hazard |
|---|---|---|---|
| `attention_x_gradient` | 71% | 80% | 75% (Mask R-CNN), 78% (YOLO11x-seg passed as `segmenter=`) |
| `gradient_x_token` | 76% | 85% | 78% (YOLO11x-seg) |
| `attention` | 47% | 54% | 75% (YOLO11x-seg) |
| Grad-CAM over the tokens | 41% | 47% | 71% (YOLO11x-seg) |
| bottom-centre prior | 20% | 51% | 59% |
| nearest detected vehicle | 41% | 61% | 51% |

A random road user among those detected (median 7 per frame) is the hazard 22% of the time. "Picks the hazard": the
chosen mask is the collision partner (its mask holds the hazard's centroid, or overlaps it by more than half). Mask
R-CNN finds the hazard in 98% of these frames (mean best IoU 0.86 against the YOLO mask); its picks overlap the YOLO
mask by more than half in 68%, the rest being the same vehicle outlined differently.

**Limits.** The map shows what drives the risk score, not proof of cause. Every measured incident contains a hazard;
behaviour on windows without one is not measured. The misses concentrate on strong glare and night lights.

**Whole videos.** `python -m badas3.hazard VIDEO --out OUT.mp4 [--jsonl OUT.jsonl] [--method M] [--min-risk R]
[--no-segment] [--no-smoothing]` runs every window (stride 1, one per frame at the model rate) and writes an 8 Hz video of the window's
last frames with the heatmap and the outline, and one JSON line per window: `t`, `risk`, `risk_smoothed`, the map's `peak` cell (row,
col), and `hazard` (`label`, `box` in pixels, `share`) when there is one. The thresholds apply to the smoothed risk
(`--no-smoothing`: the raw one). Notebook 09 walks through all of it.

## The source profile: preprocess, calibrate, predict

Every video goes through the same three steps, whatever it comes from (a benchmark set, a private fleet, one dashcam).
What the first two steps decide for a source is its **profile** (`badas3.profile.SourceProfile`): resolved once, saved
as a small JSON file, and reused on every later video of that source without fitting anything again.

```
camera parameters (or none) --> presentation --> square resize --> model --> calibration factors --> predictions
        profile.camera        profile.presentation                          profile.calibration
```

### 1. Presentation (preprocessing)

BADAS-3 was trained on 16:9 cameras whose focal length is 0.48 (PhysicalAI-AV front wide) to 0.60 (Nexar dashcam) of
the frame width, the full frame squashed to 256x256. The presentation brings another camera as close to that as its
known parameters allow, before the resize (`badas3/presentation.py`; no fitted parameter):

| rule | when | what happens to the frame |
|---|---|---|
| P1 | always | it is placed on a 16:9 canvas with square pixels, never squashed from another aspect directly |
| P2 `in-envelope` | focal / width in [0.48, 0.60] | the width is kept: nothing is added or removed |
| P3 `lens-matched` | narrower lens, focal / width above 0.60 | the canvas is focal / 0.60 wide: black bars where it exceeds the frame, a centre crop where the frame exceeds it (tall and portrait sensors) |
| P4 `wider` | focal / width below 0.48 | the width is kept; not validated, no such camera was measured |
| `generic` | no focal length and no field of view known | P1 alone: the frame's own width on a 16:9 canvas (a 4:3 frame is cropped top and bottom, a wider one gets black bars), recorded as `generic` |

The camera is given as a focal length in pixels with the image size (`--fx [--fy] --width --height`), as a horizontal
field of view (`--hfov-deg`; focal / width = 0.5 / tan(hfov / 2)), or as a JSON file with those keys (`--camera`). The
benchmark sets' cameras are built in (`SourceProfile.for_set("waymo")`; constants in
`badas3/eval/datasets/data/lens_match.json`, each dataset's own calibration). A profile whose presentation is `squash`
applies none: the frame goes straight to the square, which is what every entry point does without a profile.

### 2. Calibration

One scalar k per calibrated output, from labelled windows of the source, with one algorithm for every dataset and
deployment (`badas3/calibration.py`, `gated_ratio_k`). Pairs (pred_i, true_i) are usable when pred > 0.1 m/s and
true > 1.0 m/s; a fit of a source's profile needs at least 10 usable pairs and is refused with fewer unless the caller
lowers the minimum explicitly (`--min-windows`, `min_pairs=`). The benchmark cells follow their own fixed protocol
(the first 10 usable windows; the speed task: the usable ones among the first 10 windows) and fit what it gives
(docs/EVALUATION.md, "Few-shot calibration").

    k_hat = sum(true) / sum(pred)
    se    = sqrt(n / (n - 1) * sum((true - k_hat * pred)^2)) / sum(pred)
    k     = 1                          if |k_hat - 1| <= max(2 se, 0.05)   (gate closed: the predictions stay zero-shot)
            (n k_hat + 1) / (n + 1)    otherwise                  (one pseudo-observation at k = 1)

The ratio of sums weights a window by its speed; the gate keeps zero-shot when the labelled windows cannot tell k from
1 or when the factor is small (within 5 % of 1: inside the noise of a ten-window fit, measured in the held-out check of
[EVALUATION.md](EVALUATION.md)); the pseudo-observation offsets the selection the gate makes. The gate and the factor are computed from the
calibration windows only, and in an evaluation those windows are never scored.

| output | pairs (pred, true) | how k enters the predictions |
|---|---|---|
| `speed` | (speed head, sensor speed) at the window anchor | speed used = k x head speed (`speed_source="fewshot"`, `model.set_speed_factor(k)`); the six trajectory candidates and the pose track are re-integrated from that speed, the predicted controls and the risk are untouched |
| `track` | (distance per second of the 2 s pose track at k = 1, of the true track) per window | the pose head's track is integrated from k x head speed |
| `track:chain` | the same on the chained 15 s track | every window's track is integrated from k x head speed before chaining |
| `track:stitcher` | the same on the stitched 15 s track | the stitcher is fed k x head speed at every anchor |

A factor enters in one place only: the head speed of a window is multiplied by it, once, and everything else is
integrated from that speed. The assembled trail (`python -m badas3 run`, offline and `--stream`) is assembled from the
speed used, so it carries the `speed` factor once; when the profile also holds a `track:stitcher` factor, the trail is
assembled from head speed x that factor instead (`badas3.pipeline.trail_factor`). The assembler itself takes no factor.

A factor that is already known needs no fit: `SourceProfile.fixed(k)` (the CLIs' `--speed-factor k`) is a profile whose
`speed` factor is that number, recorded as `{"rule": "fixed", "k": k}`, and it goes through the same path.

Each factor is stored with its provenance: rule and rule version, n, k_hat, se, gate_closed, k, the pair kind, the ids
of the windows used, the precision it was fitted at, and (for the profile) the model id, revision and date. Loading a
profile whose factors were fitted with another model revision warns (`strict=True`: refuses).

### 3. Predict, with the saved profile

```bash
python -m badas3 run new_drive.mp4 --profile cam.profile.json          # also --stream, folders, lists
```
```python
from badas3 import SourceProfile
from badas3.pipeline import load, run_video
profile = SourceProfile.load("cam.profile.json")
model, engine = load("empiricearth/badas-3.0")
r = run_video(model, "new_drive.mp4", engine, profile=profile)   # r.meta["profile"]: what was applied
x = processor(frames, profile=profile)                           # the same presentation with the HF processor
model.set_speed_factor(profile.k("speed"))                       # and the factor, for model(..., speed_source="fewshot")
r = run_video(model, "new_drive.mp4", engine, profile=SourceProfile.fixed(1.08))   # a known factor, no file
```

With `--profile` every frame is presented as the profile says, the `speed` factor is set on the model and the run is
`fewshot` (unless `--speed-source head` or `sensor` is asked for). Nothing is fitted. A profile with no factor
(`--outputs ''`) changes the preprocessing only.

### Three ways to get a profile

```bash
# 1. the official benchmark: built in, by set name; the benchmark flags construct the same object
python -m badas3.eval prepare waymo --raw RAW --out OUT --set waymo --lens-match 0.60       # = SourceProfile.for_set("waymo")
python -m badas3.eval run --task trajectory --set waymo --root OUT --speed-source fewshot --out r.json   # fits by the protocol

# 2. a private dataset: labels beside each video (<stem>.speeds.csv: t,speed_mps; or <stem>.poses.csv), camera known
python -m badas3.eval profile fit --video fleet_clips/ --fx 1150 --width 1920 --height 1080 --out fleet.profile.json
python -m badas3.eval prepare video --raw fleet_clips/ --out work/prepared --set video --profile fleet.profile.json
python -m badas3.eval run --task trajectory --set video --root work/prepared --profile fleet.profile.json \
       --speed-source fewshot --out work/trajectory.json

# 3. one video / deployment: fit once on a labelled drive, reuse on every later one; nothing known about the camera
python -m badas3.eval profile fit --video drive.mp4 --speeds drive_speed.csv --out cam.profile.json
python -m badas3.eval profile show cam.profile.json
python -m badas3 run tomorrow.mp4 --profile cam.profile.json
```

`profile fit` prepares the videos with the resolved presentation (the `video` adapter), then fits each output of
`--outputs` (default `speed`; `track` needs GT poses, `track:chain` / `track:stitcher` a sequence set) with the task that
scores it, stopped after its calibration: the same pairs, estimator and code as a benchmark run, on the first
`--windows` (10) usable labelled windows in id order. A labelled window needs its label to cover 1.9 s before and 6.4 s
after the anchor, so ten windows at the default 1 s stride take about 18 s of labelled video. In the evaluation,
`run --profile` takes the factor of its task from the file (`trajectory`, `speed`: `speed`; `ego_pose_2s`: `track`;
`ego_pose_long`: `track:<assembly>`), sets no window aside, checks the profile's presentation against the one `prepare`
recorded for the set, and writes the whole profile into the result (`profile`); `predict --profile` applies the `speed`
factor the same way. Whole-drive sets (`kitti_full`) are not fitted by `profile fit`: their few-shot rows take
`--speed-factor`. Details in [EVALUATION.md](EVALUATION.md), "Few-shot calibration". The file is JSON (`"schema": "badas3.source_profile/1"`, sorted
keys), validated on load; it holds no code and no weights.

## The frame pipeline

Every entry point that reads a video (`run`, `--stream`, `OverlaySession.run`, `prepare video`) uses the same flow:

1. **Decode once.** `FrameSource` decodes the file sequentially on a prefetch thread (OpenCV `grab` for frames the
   model skips, `retrieve` only for the model frames; `--decode torchcodec` decodes on the GPU when torchcodec is
   installed) and yields the model frames at 8 Hz: model frame k is source frame round(k / 8 x fps). A live
   camera or stream is resampled to 8 Hz on its own clock.
2. **Preprocess once.** Each model frame becomes its 256 x 256 tensor exactly once and lives in a device ring of
   the last 16 + batch - 1 frames; the 16 windows that contain a frame share that one tensor, and a batch of windows
   is one gather from the ring (`WindowRing`). Reference frames go up through pinned memory as uint8 (a quarter of
   the float bytes).
3. **Batch the windows.** One window per model frame from the 16th on, `--batch-size` (16) per forward, the
   backbone under bf16 autocast and the heads in fp32 (the precision split behind every published BADAS row), or a
   TensorRT engine.
4. **After the model.** The risk smoother runs causally over the windows (`RiskSmoother`, the production one), the
   stitcher is fed every 0.5 s (`stitcher.stride_s`) and assembles the long trajectory, and the alert level is read
   off the smoothed risk.

`--stream` runs the same frames through `StreamingSession` instead: its frame ring stores the same fast-mode tensor
per frame, so the streaming windows equal the offline fast windows (tested), and each tick is produced as soon as
its frame is in. The pixels are identical; the outputs can differ slightly, because the stream forwards one window
at a time and the offline run batches 16 under a different precision path (measured on the sample clip: risk differs
by at most 0.065, and the alert level on 2 of 89 windows; on the PhysicalAI sample clip the streamed trail stays
within 1.3 m of the offline one over a 182 m drive).

## Preprocessing: reference and fast

| mode | resize | where | used by |
|---|---|---|---|
| `reference` | cv2 INTER_AREA on the uint8 RGB frame, then x / 255, (x - mean) / std in float32 | CPU resize, GPU normalise | `BADAS3VideoProcessor`, every published number, `prepare`, `OverlaySession.run`, `run --mode reference` |
| `fast` | the same INTER_AREA written as two matmuls with the exact overlap weights (`resize_area_gpu`), rounded to grey levels, then the same normalisation | GPU | `run` (default), `StreamingSession` / `FrameRing` |

Reference is bit-exact with the processor (tested). Fast equals it up to float summation order: on a 640 x 360
noise frame, the worst case, no pixel differs by more than one grey level and under 1 % differ at all (tested).
What that does to the model outputs on real clips is measured below. Use `reference` to reproduce a benchmark
number; `fast` for everything else.

Before this release `StreamingSession` resized with `F.interpolate(mode="area")`, which for a non-integer
downscale (any camera to 256 x 256) bins differently from cv2: on noise about 9 grey levels mean difference.
`FrameRing(resize="interpolate")` keeps that behaviour; the DCA dump path (`badas3.eval.model.fp16_pixels`) still
uses it, since the published DCA plans were made with it.

## Measured: fast against reference, and throughput

Measured 2026-10-30 on one A100-SXM4-80GB, `empiricearth/badas-3.0`, bf16 backbone, batch 16 (scripts and raw numbers
in the commit that added this section's tables).

**Agreement of fast with reference**, every window of 81 real clips (40 DAD test positives, 40 DAD test negatives,
1280 x 720 at 25 fps, and the 13 s Nexar sample clip, 640 x 360 at 30 fps; 1,449 windows):

| quantity (fast vs reference, per window) | median | p95 | max |
|---|---:|---:|---:|
| risk probability, raw, abs difference | 0 | 0 | 0.0057 |
| risk probability, smoothed, abs difference | 0 | 0 | 0.0012 |
| speed, abs difference (m/s) | 0 | 0 | 0.061 |
| top-1 trajectory endpoint at 6.4 s (FDE between the two, m) | 0 | 0 | 0.46 |
| top-1 trajectory ADE between the two (m) | 0 | 0 | 0.22 |

The model's pick is the same in 100 % of windows, the alert level in 100 % of windows, and the clip-level alert
(max smoothed risk >= 0.5) in 100 % of clips; the clip maximum risk moves by at most 0.0004. Most windows are
bit-identical: the two resamples round to the same grey level almost everywhere.

**Throughput**, a 120 s 1280 x 720 25 fps dashcam video (3,000 source frames, 960 model frames, 945 windows),
decode + preprocess + model + smoothing + trajectory assembly, wall clock, the engine warm:

| engine | mode | wall (s) | model (s) | source frames / s | windows / s | x real time |
|---|---|---:|---:|---:|---:|---:|
| eager | reference | 55.7 | 42.3 | 54 | 17.0 | 2.2 |
| eager | fast | 44.0 | 41.6 | 68 | 21.5 | 2.7 |
| compile | reference | 45.5 | 32.7 | 66 | 20.7 | 2.6 |
| compile | fast | 35.3 | 32.9 | 85 | 26.8 | 3.4 |
| tensorrt (fp16 encoder, fp32 heads, static batch 1) | reference | 46.0 | | 65 | 20.6 | 2.6 |
| tensorrt (fp16 encoder, fp32 heads, static batch 1) | fast | 36.2 | | 83 | 26.1 | 3.3 |

The TensorRT rows use an engine built on this GPU from this checkout (`badas3.export.export_onnx` +
`build_tensorrt_engine`, opt level 5, 21 minutes, 1.97 GB; TensorRT 10.13, torch 2.9.1) and run it one window at a time,
so they land where the compiled batch-16 PyTorch path does; an engine is bound to the GPU model and TensorRT version
it was built with.

Fast takes the per-frame CPU resize (about 12 s for this clip) off the critical path; what is left is the model
(about 35 ms per window compiled at batch 16, 44 ms eager) and decoding 720p H.264 on the CPU. The compiled engine
pads the last batch to the batch size, so one graph serves the whole video (compiling takes a few minutes once per
process and batch size).

## Hugging Face

Everything loads with `from_pretrained`: `--model` takes the hub id (`empiricearth/badas-3.0`, `--revision` a tag such as
`3.10.0` or a commit) or a local directory. The pipeline reads the model's `config` (frame rate, image size and
statistics, smoothing, stitcher stride) and needs no separate processor file. A fine-tuned model saved with
`model.save_pretrained(dir)` or `model.push_to_hub(repo)` runs with `--model dir` / `--model repo`.

`--trust-remote-code` loads the model class from the hub repository (`auto_map`, `AutoModel`) instead of this
package's; the hub's `modeling_badas3.py` carries the same `encode` / `from_tokens` / stitcher the pipeline calls, so
`run` works with it. The pipeline itself (decode, ring, smoothing, assembly, overlay) is this package's code: without
the package, use the model with your own preprocessing (README, "Using only the Hugging Face repository"), where the
video processor is not available through `trust_remote_code` either.
