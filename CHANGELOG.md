# Changelog

## 3.14.19 (2026-12-03)

**`badas3.hazard` gates on the smoothed risk.** Model, weights and every published number unchanged.

- `smooth_risk(maps, smoother)`: runs the production `RiskSmoother` (the one `StreamingSession` uses) over consecutive
  windows and sets `HazardMap.risk_smoothed`. `segment_hazard` and `draw_hazard` gate on `HazardMap.gate_risk` (the
  smoothed risk when set, else the raw one), so a single noisy window no longer flashes a hazard on and off.
- `python -m badas3.hazard` smooths by default (`--no-smoothing` for the raw risk); the JSON lines gain `risk_smoothed`.
- Notebook 09 plots raw and smoothed risk and gates on the smoothed one; INFERENCE section and tests updated.

## 3.14.18 (2026-12-03)

**Where the risk comes from: `badas3.hazard`.** Model, weights and every published number unchanged.

- `hazard_map(model, pixel_values_videos | tokens=, method=)`: per window, the risk and a 16 x 16 heatmap of the newest
  frames read off the risk head. Methods: `attention_x_gradient` (default: the head's attention times the positive
  gradient x token), `gradient_x_token`, `attention`. The gradient runs through the risk head only.
- `segment_hazard(frame, hmap, segmenter=)`: the hazardous road user as a mask, box and label: the road user holding
  the largest share of the map, segmented by torchvision's Mask R-CNN (default; torchvision built for your torch, not a badas3 dependency) or any
  segmenter passed in; None below `min_risk` (0.5) or when no road user holds `min_share` (5%) of the map.
- `draw_hazard(frame, hmap, obj)`: the heatmap and the hazard's outline and label in the overlay's palette.
- `python -m badas3.hazard VIDEO --out OUT.mp4 [--jsonl]`: every window (stride 1), an 8 Hz video and one JSON line per
  window.
- Measured on 80 DCA-Bench incidents (risk >= 0.5): the map picks the collision partner 75% of the time with the default
  segmenter (78% with YOLO11x-seg passed in), against 51% for the nearest detected vehicle (docs/INFERENCE.md, "Where
  the risk comes from").
- Notebook 09 (`examples/09_where_the_risk_comes_from.ipynb`), README and INFERENCE sections, `tests/test_hazard.py`,
  no new dependency (torchvision for the default segmenter is the user's, matched to their torch).

## 3.14.17 (2026-12-03)

Fixes from a new-user walkthrough of the public release (clean environment, official instructions only: install, the
README, every CLI, all eight notebooks, a TensorRT engine, the tests and two rescores). Model, weights and every number
unchanged.

- **DCA rescore works out of the box.** `reproduce dca --level rescore` passed `--kaggle` to `rederive.sh` without
  downloading anything there, so the twin step failed on a missing `metadata.csv`. `rederive.sh` now copies a label file
  from `--kaggle` only when it is there and otherwise fetches it at the pinned revision (sha256-checked as before), and it
  reads the token from `HF_TOKEN_PATH` too.
- **README.** The `video` extra is installed from GitHub (`badas3` is not on PyPI); the test suite takes about seven
  minutes; `build_engine.py --compare N` times N random windows. The card no longer declares `pipeline_tag:
  video-classification`, whose auto-generated Hub snippet (`pipeline("video-classification")`) cannot load this model;
  the `AutoModel` snippet works.
- **Notebook 05** no longer compares with a report file that does not ship; it states the release's check instead.
- **docs/EVALUATION.md** lists the public Nexar Kaggle adapters (`nexar_collision`, `dca`) next to the internal fleet sets.
- **Streaming checkpoints** (not part of this release): `--phases` is hidden from `python -m badas3 run --help`, and their
  GPU tests skip with a neutral reason.

## 3.14.16 (2026-12-02)

The README's link row adds Hugging Face (the model repo), after Code. Nothing else changes.

## 3.14.15 (2026-12-02)

The GitHub README starts with the title. The README is also the Hugging Face model card, and its YAML front matter
(licence, tags, the access form) rendered on GitHub as a wide table above it; `public/export.py` now leaves the front
matter out of the GitHub copy (`github_readme`), and the model card keeps it. Nothing else changes.

## 3.14.14 (2026-12-02)

- **Demo GIF on both sides.** The README links it relatively (it shows on GitHub whatever the repository's visibility),
  and `scripts/push_hf.py` points the model card's relative images at the public GitHub tag (the model repo is gated,
  and the Hub gates its images too). The export's GitHub base is `empiric-earth/badas3`.
- **README outputs table** fits the page: one short line per output (`trajectory_best` added), the candidates' logits and
  stopping behaviour in a sentence below it.
- **CI token permissions.** `.github/workflows/tests.yml` sets `permissions: contents: read` (the code-scanning finding
  `actions/missing-workflow-permissions`).
- **Vendored DCA script.** The docstring of `benchmarks/dca/harness/upstream/scripts/dca_bench_plans.py` names
  `empiric-earth/badas3`; its sha256 is re-pinned in the harness `MANIFEST.json` (a comment-only edit, as for 3.14.0).

Model, weights, code paths and every number unchanged.

## 3.14.13 (2026-12-02)

The first release in `github.com/empiric-earth/badas3` (one commit). The scorer's missing-harness message names that
repository instead of getnexar/badas3. Nothing else changes.

## 3.14.12 (2026-12-02)

The public code moves to `github.com/empiric-earth/badas3`, a fresh repository whose history starts at this release (one
commit). Every link points there: the model card, the README, the notebooks' setup cells and Colab badges, CITATION.cff
and pyproject. The demo GIF on the card is served from that repository at this tag, so it shows for every visitor (the
model repo is gated, and Hugging Face gates its images too). Model, weights, code and every number unchanged.

## 3.14.11 (2026-12-02)

Documentation only. The README says, under Install and in Troubleshooting, that the weights are gated: request access on
the model page, then `hf auth login` (or `HF_TOKEN`); without it the first `from_pretrained` fails with `401` /
`GatedRepoError`. Model, weights, code and every number unchanged.

## 3.14.10 (2026-12-01)

BADAS-3.1 is not released (its weights are private), so the public release no longer documents it. Model, weights,
code paths and every number unchanged; the BADAS-3.1 code stays in the library, dormant unless a BADAS-3.1 checkpoint is
passed.

- `docs/INFERENCE.md`: the BADAS-3.1 streaming section and the `--phases` row removed. `docs/EVALUATION.md`: the
  BADAS-3.1 section and the `--assembly motionstream` paragraph removed.
- Not exported: `docs/MODEL_CARD_BADAS31.md`, `docs/SCHEMA.md` (the release spec of the unreleased streaming models) and
  `benchmarks/perf31/` (`public/allowlist.toml`).
- The package and CLI docstrings no longer show `empiricearth/badas-3.1` as an example.

## 3.14.9 (2026-12-01)

Documentation only, from a review of every notebook and README snippet in a clean install. Model, weights, code and
every number unchanged.

- README: the sensor-speed example passes `speed_mps=torch.tensor([v])` (a plain float raised `AttributeError`); the
  assembler loop runs under `torch.inference_mode()`; build TensorRT engines on an otherwise idle GPU (an engine built on
  a busy GPU came out about 2x slower: TensorRT times its kernels during the build).
- Notebooks 01 and 05: latency as in the paper (about 146 ms eager, 43 ms compiled, per window on an A100), instead of
  120 / 35 ms.

## 3.14.8 (2026-12-01)

The launch card. Model, weights, code and every published number unchanged.

- **Model card** (getnexar/badas3 #20). "Try BADAS 3 on your own video in Atlas" leads the header, with the paper, the code,
  the project page and Discord; an Atlas line near the top and a "Next step" section before Resources; "forward-facing camera"
  instead of "dashcam"; the backbone described as a 1B ViT-g pretrained from scratch on real driving with the V-JEPA objective;
  links to repository files are absolute, so they work on Hugging Face.
- **Access form**: the final legal pages (`empiricearth.com/legal/tos-badas`, `/tos-atlas`, `/privacy-policy-atlas`) on the
  model card and the three benchmark cards; the DCA card says "forward-facing camera" in two lines.

## 3.14.7 (2026-12-01)

- **Model card demo.** `docs/assets/badas3_demo.gif` at the top of the card: the library's overlay on four public Nexar Collision
  Prediction test clips (a 2x2 grid, the last 6 s of each). NOTICE lists it. Nothing else changes.
- The cross-generation finding of 3.14.5 is confirmed on the machine of record: on one NVIDIA B200, 3.14.6 re-runs every K-way and
  head-order prediction file of av2-sensor, av2-tbv and nuscenes byte for byte (20 of 20), with the clips rebuilt from upstream.

## 3.14.6 (2026-12-01)

- `tests/test_export_smoke.py::test_onnx_export_parses` skips without `onnx` (the `export` extra) instead of failing, so
  `pip install -e ".[eval,test]"` and `pytest` pass in a fresh checkout (found by a clean-room run of 3.14.5). Nothing else changes.

## 3.14.5 (2026-12-01)

From an independent clean-room reproduction (only Hugging Face, GitHub and the paper): DCA-Bench, collision risk, Euro NCAP
and future trajectory reproduce the paper. This release fixes what it found. Model, weights and every published number
unchanged.

- **Top-1 across GPU generations** (future trajectory). An A100 re-run of av2-sensor failed tier D on top-1 (111 mm and 109 mm
  against the 0.1 m floor) although its clips are sha256-equal to the shipped ones and minADE6 matches the paper. Cause: the
  published lens-matched cells ran on a B200; across generations the candidates drift by centimetres and the top-1 pick flips on
  1 to 4 % of windows at near-ties, and av2-sensor has 150 windows. golden.json's floor was measured on one set and row. Each class
  is deterministic (three A100s: byte-identical predictions). `harness/cross_generation.json` ships the A100 vs B200 measurement
  on av2-sensor, av2-tbv and nuscenes and the delta golden.json's rule gives from it; `recut_check.py` applies it only to a run on
  the other generation (`--gpu`, default from `nvidia-smi`) and says so on the row. On the machine of record the gate is unchanged.
- **`env build` pins `imageio-ffmpeg==0.6.0`** (the `eval` extra). A newer wheel bundles ffmpeg 9 and `prepare` refused it, so the
  trajectory re-run failed out of the box.
- **The weights check prints its result** (`[badas3] weights verified: ...`) and accepts `empiricearth/badas-3.0` as well as
  `nexar-ai/badas-3.0`, the name the results were released under (it redirects). Examples and CLI defaults use `empiricearth/`;
  the benchmark runners keep the released name, which is recorded in their outputs. `docs/EVALUATION.md` says so.
- **Install.** The README's quick install pins the release tag; `env build`'s location (`BADAS3_ENVS`) is in the README; the `test`
  extra adds `shapely`. `tests/test_traj_pins.py` skips its CLEANROOM.md check in the public checkout instead of failing.

## 3.14.4 (2026-12-01)

- **`trust_remote_code` loads again** (broken since 3.13.0). `BADAS3Model.from_pretrained` imported the BADAS-3.1
  class with a relative import; transformers scans the Hub copy of `modeling_badas3.py` for relative imports and refused
  to load it because `modeling_badas31.py` is not at the model repo root. The import is now through `importlib`, so
  `AutoModel.from_pretrained("empiricearth/badas-3.0", trust_remote_code=True)` works; a BADAS-3.1 checkpoint loaded
  that way still raises the existing "load it with the badas3 package" error. `tests/test_remote_code_imports.py`
  checks the Hub files import only the root shims. Model, weights and outputs unchanged.

## 3.14.3 (2026-12-01)

Release for the public launch: the model card, notices and citation. Model, weights, code paths and every benchmark
number unchanged (weights revision `3.10.0`).

- **Model card.** "Empiric Earth's" model; header and Resources link the paper (arXiv:2611.26294) and BADAS 3 on
  Empiric Earth Atlas; tags without `dashcam` and `nexar`; latency as in the paper (about 43 ms per window compiled,
  about 146 ms eager, A100, batch 1); the reproduction commands check out `3.14.3`. The BADAS-3.1 section is removed
  from the card (the BADAS-3.1 code stays in the library).
- **Access form** (`public/licence/card_gate.yaml`, the model card and the three benchmark cards): the wording Legal
  approved, links to the BADAS Terms, the Empiric Earth privacy policy and the Atlas terms and privacy policy, and a
  second required checkbox that requests a free Atlas account.
- **NOTICE, CITATION.cff, pyproject.** Copyright Empiric Earth Inc.; empiricearth repository links; the paper is the
  preferred citation.
- **Dataset notices** (`public/notices/`). The internal file pointer is removed from the nuScenes notice; the NVIDIA
  PhysicalAI-AV notice states what ships (clip identifiers and our predictions, no NVIDIA data); "Empiric Earth's own
  files" in the DAD, DADA-2000 and DoTA notices and in the card licence section.

## 3.14.2 (2026-11-27)

The video overlay composes a frame about 5.9x faster, with every frame byte for byte the same. Model, weights and
outputs unchanged.

- **Faster `render_frame`** (`badas3/overlay/draw.py`). At the 1080p output on one CPU thread it takes 10.9 ms per frame
  instead of 64.0 ms (median of three runs, `scripts/bench_render_frame.py`). Text is drawn per label box from cached
  sprites instead of a full-frame PIL round trip, and glyph advances are cached. The ground is built by filling one
  row and copying it down the image, not with `np.full`. Dash resampling in `dashed_polyline` is vectorized. Multi-line
  labels and negative tracking keep the old full-frame path, so their pixels match the old output.
- **Golden-frame gate** (`tests/test_overlay_golden.py`). 24 synthetic states are rendered and compared byte for byte
  with committed PNGs. Each state has its own camera picture and history, and the set covers band edges, a filling
  clip, a blend between anchors, alternates ending inside the card and the PNG lockup branch. The goldens are keyed
  on RAQM, FreeType, HarfBuzz, machine type and OpenCV version. A different stack skips locally and fails under CI; a pixel difference fails everywhere. They are
  regenerated only with `BADAS3_REGEN_GOLDEN=1` (never under CI, never for a subset), including after a font-stack
  upgrade. CI pins `opencv-python-headless==5.1.0.95`: bump the pin and the goldens together.
- **Tools.** `scripts/bench_render_frame.py` times `render_frame` and splits it by section.
  `scripts/overlay_golden_mutations.py` re-runs the gate's mutation table against an unmutated baseline.

## 3.14.1 (2026-11-23)

BADAS-3.1 runs at 8 Hz by default. The 4 Hz single-instance default of 3.13.x / 3.14.0 was a bug: BADAS-3.1 is deployed
as two one-frame-offset stream instances, one output per camera frame like BADAS-3.0. Model revision v3.1.1 of
`empiricearth/badas-3.1` records it (`release.stream.phases` 2, `release.risk.logit_offset` `{"pw": 0.214, "st": 0.2939}`,
a corrected `lineage` block); the weights are unchanged. BADAS-3.0 is unchanged.

**Compatibility:** the Hub's `main` of `empiricearth/badas-3.1` is v3.1.1. Libraries before 3.14.1 refuse
`release.stream.phases` 2 at load: with those, load `BADAS31Model.from_pretrained("empiricearth/badas-3.1",
revision="v3.1.0")` (tag v3.1.0 is unchanged).

- BADAS-3.1 at 8 Hz: `StreamingSession(..., phases=2)`, `run_stream(..., phases=2)` and `python -m badas3 run
  --phases 2` run two one-frame-offset instances of the stream and interleave their outputs (one per frame from the
  16th). Each instance's outputs are bit-identical to a single instance fed the same frames from its offset on. The
  risk smoother and the alert rule run on the interleaved outputs (8 Hz, BADAS-3.0's smoother values as they are);
  MotionStream is fed by instance 0 (2 Hz, as validated). State memory doubles; weights are shared. The loader no
  longer refuses a BADAS-3.1 release spec with `stream.phases` 2. Default: 2 (the deployment) in the session, `run_stream`
  and the CLI; `phases=1` / `--phases 1` for one instance (4 Hz). The v3.1.0 config's `stream.phases` 1 is not read. Records of a two-phase stream carry `phase`; `StreamState.phase` names the instance.
- Docs: the 8 Hz deployment mode (INFERENCE, SCHEMA, model card); model card corrections (MotionStream was trained on
  fp32-head features and runs on bf16-head features; long-ego tick 1.3 ms; NCAP 3cam150 parity wording against the
  official BADAS-3.0; every head was trained, not "some"); README: the fp32-heads split is the harness's, not
  `warmup()`'s; CHANGELOG 3.13.0 heads precision line corrected.

## 3.14.0 (2026-11-19)

DCA-Bench: hazard-free twins, and every model row from the public clips. Model, weights and outputs unchanged.

- **Twins** (`benchmarks/dca/twins/`): every DCA-Bench incident is paired with a window of normal driving cut from the
  same clip before the hazard is visible, so that a planner that always brakes fails (the full brake passes 98 of 100
  incidents). A pair passes when the plan avoids the incident without needing more than 8.8 m/s² and does not brake
  harder than 3.5 m/s² over 0.5 s or swerve more than 2.5 m on the twin; every plan's speed starts at the car's true
  speed. The rule is the one of the paper's Tables 4 and 5. 89 of the 100 clips have a twin inside the Kaggle clip.
- **Public path for the twins:** new adapter set `prepare dca --set dca_twins` with its metadata layer
  (`ids/dca_twins.kaggle.tsv`, frames pinned in `ids/dca_twins.frames.sha256`); `select_twins.py` re-derives the
  selection from the reconstructions and the Kaggle labels; `score_pairs.py` scores all eleven rows on incidents and
  twins.
- **External planners from the public clips** (`benchmarks/dca/external/`): the seven external rows are re-run on inputs
  cut from the same Kaggle clips (`stage_kaggle.py`) with the pinned driving code, now vendored under
  `benchmarks/dca/harness/upstream/` (the three dump scripts and the adapters they load; four package markers emptied so
  no model code loads), each checkpoint at a pinned Hub commit (`external/pins.json`), each environment recorded
  (`external/env/`). `run.sh` re-runs them; until 3.13.1 they were dumped from the internal clips and re-score only.
- **Reproduction:** `benchmarks/dca/harness/rederive.sh` (level 1) also re-derives the twin selection and the four twin
  result files byte for byte (`pins.json` `twins`); `python -m badas3.eval reproduce dca --level rerun` dumps the twins
  and compares the drivable, twin false-positive and pair rates with `results/dca.json`.
- **Dataset:** `nexar-ai/badas3-bench-dca` `v1.4-cvpr` adds `public_2026-11-18/` (every row's incident plans from the
  public clips, the external planners' staged-input record and raw dumps), `twins_2026-11-18/` (the selection, every
  row's twin plans from the public clips, the same records, and every row's twin plans of 2026-11-02 from the internal
  clips), `twins_SHA256SUMS` and `results/twins/`. Every file of `v1.3-cvpr` is unchanged.
- **`results/`:** the DCA table publishes every model row from the public clips (the golden's internal-clip number in
  brackets) and gains the drivable, twin false-positive and pair columns.
- `tasks.dca`: a dump on prepared public clips no longer writes the Kaggle clip id or a local path into
  `plan_info.json` (the dataset repo's files carry no Kaggle id).
- **Model card** (`README.md`, exported as the Hugging Face card): a code link under the title, Resources and Contact
  sections, the access-request form in the front matter (no effect until gating is switched on), "about 1 billion
  parameters", the DCA-Bench sentence on the pair metric (39% of the 89 pairs against 20% for the head's own pick), the
  Waymo speed line on the measured scale (about 0.76 of the true speed), and the dataset links under `empiricearth/`.
- **Dataset cards:** NCAP `v1.6-cvpr` and future trajectory `v1.26-cvpr` (operator mirror and public repo) are card-only
  cuts naming 3.14.0; the NCAP, DCA and public future-trajectory cards are built in public-card mode (the Apache-2.0
  licence section, the weights sentence and the access form from `public/`; no research-mirror wording). Every other
  file of each repo is byte-identical to its previous tag. The repos stay private.
- `results/` names the datasets under their current org (`empiricearth/`); the pins keep the names each was released under.

## 3.13.1 (2026-11-17)

BADAS-3.1 fixes, inference speed and memory, and reproducible compiled outputs. BADAS-3.0 is unchanged: same weights,
same outputs (bit-identical on the 3.0 parity streams). Measured on badas31 (A100-SXM4-40GB), batch 1, 1920x1080
frames, long-horizon ego on, the release latency harness (medians of two rounds); details, the stream set and every
table in benchmarks/perf31/PLAN.md.

Fixes (user visible)

- (rc3, present in 3.13.0) A session's CUDA graph capture could fail with `cudaErrorStreamCaptureInvalidated` (or
  torch's "Invalid stream capture status" assert) when Python's cyclic garbage collector ran during the capture and
  freed an earlier session's objects, whose CUDA teardown invalidated it. The risk is highest in a process that creates
  a new session per stream (one evaluation run in 113 sessions; 3 of 3 runs with collections forced at every
  allocation). Every graph capture now runs with the collector off, and a compiled streamer no longer sits in a
  reference cycle (its compiled head pieces are stored unbound), so a dropped one is freed at once. Outputs
  unchanged. Captures also run in CUDA's thread-local capture mode: another thread's CUDA work during a capture (even
  a host synchronisation) no longer invalidates it ("operation not permitted when stream is capturing" before).
- (rc2) A process could segfault when a BADAS-3.1 session (its frame ring) was garbage-collected in a reference cycle,
  and printed "Failed to record an event while freeing a pinned host block" at exit: rc1's dedicated CUDA streams
  were destroyed before the pinned buffers used on them. Streams are now recycled, never destroyed. Outputs unchanged.
- `transformers.AutoModel.from_pretrained` (and `BADAS3Model.from_pretrained`) on the BADAS-3.1 checkpoint built
  BADAS-3.0's class: its encoder weights were missing from the checkpoint and were initialised at random, with only
  transformers' load report to say so. A checkpoint with the `b31` field now loads as `BADAS31Model`; a test checks that
  the loaded encoder's digest equals the digest of `model.safetensors`.
- `python -m badas3 run` (`pipeline.load`) ran BADAS-3.1 in fp32 (trunk and heads), not the released bf16
  configuration: on 149 streams (5337 ticks) it was 90 K-way and 92 base pick changes, 4 risk-gate and 4 alert changes
  away from the validated outputs (speed up to 1.85 m/s, trajectory up to 11.8 m, long-horizon path up to 21.9 m).
  `BADAS31Model.from_pretrained` now returns the release configuration (trunk bf16, heads in `release.heads_dtype`)
  for every entry point; `dtype=` keeps one dtype for research and for the evaluation harness, which passes fp32 and
  runs exactly as before. The CLI is now bit-identical to the validated path. On the CPU (not a validated release
  configuration) the CLI loads fp32 with a warning: bf16 there is about 2.5x slower than fp32 without bf16 matrix
  units.
- First output of a stream with long-horizon ego (the session default): 130.7 -> 49.0 ms. 3.13.0's notes claimed
  52.3 ms, measured before long-horizon ego was in the session; `LongEgoPose.reset` dropped MotionStream's CUDA graph,
  so every stream start recorded it again. The graph is now recorded once, when the session is built.

Performance and memory (outputs bit-identical to 3.13.0 on 249 streams, pinned inductor cache)

- Steady output, frames pushed back to back (the release harness): 15.9 -> 13.9 ms (p95 16.5 -> 14.2 ms). GPU tick 11.75 -> 11.63 ms; cold
  start 47.8 -> 47.4 ms; the eager kernel launches of a steady output 60 -> 1; one host synchronisation per output.
- At a real 8 fps (frames 125 ms apart), the last frame's arrival to the output: 16.9 ms (3.13.0: 17.1 to 17.4 ms).
  This is about 3 ms more than the back-to-back figure: in the 110 ms between ticks the GPU leaves its top clocks, and
  the next tick runs slower (the same process at 80 fps: 13.4 ms). Locking the GPU clocks (`nvidia-smi -lgc`, admin)
  is the deployment lever. Every frame is preprocessed when it arrives; only the newest one is on the output's path.
  - MotionStream: the three members run side by side inside one graph and the tick starts beside the heads as soon as
    the trunk has written the window tokens (2.33 -> 1.33 ms, mostly hidden).
  - The release's risk offset and risk gate run inside the recorded heads, with one packed output copy; one trunk
    graph per ring pointer with slice writes; frame preprocessing without a transposed copy of the frame and, in the
    3.1 session, recorded as CUDA graphs (host 0.71 -> 0.24 ms per 1080p frame).
- Memory: loading peaks at 2.0 GB (was 4.1 GB: the fp32 model is no longer moved to the device before the cast); a
  session reserves 3.05 GB (was 4.44 GB; a fresh process each); batch 8 peaks at 5.9 GB allocated, 6.9 GB reserved
  (was 13.2 / 21.2 GB). Per-stream
  memory no longer grows: MotionStream's history is one buffer grown by doubling (was three GPU tensors per tick in
  Python lists, +180 KB per minute).
- The graphs that replay side by side are recorded on their own capture streams (each with its own cuBLAS
  workspace), and every stream of a 3.1 session is a dedicated CUDA stream (`badas3/_streams.py`), not one of torch's
  pooled streams, so two sessions in one process never share a capture stream.
- BADAS-3.0: the shared preprocessing change only, bit-identical outputs.

Reproducibility (changes the compiled 3.1 stream's outputs within its own run-to-run spread)

- The streamer compiles with no kernel chosen by timing (`ActiveBlockStreamer.compile`, `compile_options()`): on torch
  2.10 and later inductor's deterministic mode; on older torch, runtime autotuning of launch configurations and the
  coalescing-driven extra reduction candidate are turned off (checked on torch 2.9; an inductor lacking either option
  gets a warning that outputs may differ between processes). 3.13.0
  compiled with max-autotune, which benchmarks kernel configurations in each process and keeps the fastest: the same
  library gave different outputs in different processes (two processes: up to 0.13 in the risk logit, 10 K-way picks
  in 5997 ticks; on DAD test 0.1 to 0.85 % of picks). The compiled stream is now bit-identical across processes,
  GPUs and machines with the same software (torch 2.15: three processes on two GPUs over 249 streams and a second
  machine; torch 2.9: three processes). Passing both `mode` and `options` to `compile` now raises. Cost:
  batch 8 124.0 -> 121.2 outputs/s; the GPU tick is not slower (11.63 ms); compiling takes 48 s instead of 167 s.
  `compile(mode="max-autotune-no-cudagraphs")` restores 3.13.0's mode. Against one 3.13.0 process, the compiled
  stream's outputs move by 59 K-way picks and 2 risk-gate decisions in 5997 ticks (3.13.0's compiled stream itself is
  84 picks and 1 gate decision away from the eager numerics). Risk metrics on DAD test: AUC 0.9916 vs 0.9914, AP
  0.8578 and FPR 0.1163 in both, mTTA 0.76 vs 0.74 s. The released benchmark rows come from the evaluation harness,
  which runs eagerly and was always deterministic. BADAS-3.0's compiled encoder keeps max-autotune.
- BADAS-3.1 at batch 1 and in a batch differ in the last bf16 bit of some head outputs (149 streams: 0 risk-gate or
  alert changes, 39 K-way picks); this is not changed here (a candidate with fp32 output layers was measured and not
  adopted).

## 3.13.0 (2026-11-16)

BADAS-3.1 in the library: the streamed model, its runtime, its long-horizon ego pose and the harness entry. BADAS-3.0
is unchanged: same weights (`nexar-ai/badas-3.0` revision `3.10.0`), same outputs, same benchmark rows. The
future-trajectory benchmark is pinned at `v1.25-cvpr` (operator mirror `d3a2d629`, public repo `85cdb71f`), a card-only
cut for this release: every number, prediction and ids file is that of `v1.24-cvpr`. BADAS-3.1 is published as
`empiricearth/badas-3.1` (tag `v3.1.0`). Every new path
is taken only for a BADAS-3.1 checkpoint (config.json with the `b31` field) or a new option that is off by default.

- `badas3.BADAS31Model` (`badas3/modeling_badas31.py`) is BADAS-3.0's backbone run as a stream: one 2-frame tubelet per
  tick, an active block of A tubelets recomputed through every block against a K/V cache of the other 8 - A (A = 2
  shipped), and the "window" cold start (BADAS-3.0's window forward over the first 16 frames). BADAS-3.0's heads and
  selector produce the same `BADAS3Output`. Its long-horizon ego is MotionStream C4 (below), not a stitcher.
  - `from_pretrained` takes a local directory or a hub repo id (config.json with `b31` + model.safetensors: `trunk.*`
    and `base.*`); `save_pretrained` writes those and `preprocessor_config.json`.
  - `from_badas3` runs BADAS-3.0's weights as a 3.1 stream.
  - `encode` / `forward` compute the cold-start window; `stream_windows`, `stream_outputs` and `iter_stream_tokens`
    compute many ticks per batched pass; `streamer()` is the deployed runtime; `warmup` splits the precision (trunk
    bf16, heads in `release.heads_dtype`: bf16 for BADAS-3.1; corrected, this line said heads fp32).
  - Research-only options of the training stack are refused with a message: A = 1, the "block" cold start, refresh,
    long context, prediction or latent memory, and risk recency.
- `badas3.streaming31.ActiveBlockStreamer` is the deployed 3.1 runtime: static buffers, a ring cache read in window-slot
  order, optionally a `torch.compile`d fused block and one CUDA graph per tick (the trunk, the heads, the head speed and
  the K-way ranking).
  - `start(frames16)` / `step(frames2)` return a `BADAS3Output`; `reset`.
  - The heads run as pieces recorded as separate graphs. Phase A (pose and speed), the risk head and the trajectory
    head run on three streams, and the ranking joins them, with the same kernels and values as one stream.
  - The host-side pose decode starts when phase A is done, from one pinned copy, and overlaps the rest. The ring
    bookkeeping is a device-to-device copy, so stepping never blocks on the GPU.
  - The pose track is decoded on the GPU inside the recorded tick (`integrate_backward_device`). It equals BADAS-3.0's
    host loop to float rounding (at most 3.8e-6 m on the bundle); every other output is bit-identical.
  - Measured with the release bundle on an idle A100-40GB, batch 1, bf16 trunk and heads: GPU tick 11.6 ms, end to
    end 11.8 ms (step plus a host read of risk, speed and pose).
- `StreamingSession` accepts a `BADAS31Model`: one call per frame as before, a state on the 16th frame and then on every
  second frame. New arguments: `streamer=` and `compile=`.
  - Per-tick host work trimmed with the same values (BADAS-3.0's outputs stay bit-identical): the frame upload uses
    torch's host copy into pinned memory and waits only on its own buffer's events, so one frame's copy overlaps the
    previous frame's preprocessing; the normalisation constants are built once per device; the session reads risk
    once, then queues the trail's stitcher without a host sync (window speeds stay on the device until the trail is
    read); the stitcher states its mask is causal, skipping torch's per-call check, which returned the same answer.
  - `pipeline.load` picks the class from the checkpoint (`is_badas31`). `run_stream(compile=)` takes the new option.
  - `run_video` refuses a streaming model.
  - `python -m badas3 run --model <3.1>` always streams; `--engine compile` compiles the streamer and records a CUDA
    graph.
- `badas3.motionstream` adds MotionStream, BADAS-3.1's long-horizon ego pose: C4, a 3-seed ensemble with the commit
  read-out, shipped in the release's `long_ego/` (the Nov 16 family decision; no stitcher was eligible).
  - `MotionStream.from_checkpoint` reads a raw training checkpoint's configuration from the checkpoint. It takes a
    given config first, then a stored config or `args`, then the widths and sizes read from the weights
    (`config_from_state_dict`). Any value that disagrees with the weights raises. A badas-3-edge checkpoint (384-wide
    features) loads with its own widths. Before this fix it was built at the default 1408 and failed.
  - New config options, `residual` and `scale_bound`. They default to "free" and 0.15, which are the shipped
    computation, bit-identical.
    - `residual: "rot"` rotates each tick's chain step instead of adding to it, so the step length stays the chain's.
    - `scale_bound` is the bounded history log-scale limit.
    - These come from the research module's scale-fix arms (hb_wide, hb_rot).
  - BADAS-3.1 has no stitcher path. A 3.1 checkpoint whose `release.long_ego.family` is not `motionstream` is refused at
    load. The schema still names badas-3-edge's `stitcher` family.
  - `StreamingSession` runs the release's MotionStream on every output for a 3.1 model, a MotionStream tick every
    second output and graphed on CUDA. `session.past_path(horizon_s)` reads it, and `long_ego=False` turns it off.
    A 3.1 session builds no stitcher assembler and refuses one; `assembled` stays None.
  - Harness: a 3.1 model's `ego_pose_long` takes `--assembly motionstream` only. The weights default to the release's
    `long_ego/` (`--motionstream PATH` overrides). `kitti_full`, BADAS-3.0's stitcher and chain assemblies, refuses a
    3.1 model.
  - The module, `tick_features` (its per-tick inputs from a window's tokens) and the deployed tick with a K/V cache and
    GRU state (`step`, equal to the batched `forward`).
  - `LongEgoPose`: `push(tokens)` after every stream tick; `past_path(seconds)` is the online past path at any horizon.
  - The per-camera output calibration: `OutputCalibration`, `fit_output_calibration` (R3, leave-one-clip-out).
  - Weights load with `from_pretrained` / `from_checkpoint`; none are shipped.
  - Trunk-agnostic: every input width comes from the config (`feat_dim`, `n_vec`, `vec_dim`, `aux_dim`, `ctrl_dim`;
    `pose_dt` for the chain step when `cinc` is not given; the defaults are BADAS-3.1's and load its weights).
    `LongEgoPose(ms)` without a model takes each tick's feature dict (`push_features`); `push(tokens)` with a
    BADAS-3.1 model is `push_features(tick_features(model, tokens))`.
  - The history-correction read-out is set by `corr_mode` (`LongEgoPose`, `MotionStream.read_out`, `online_paths`).
    `"commit"` is the default and the shipped read-out: each tick's correction is applied once, so the past path never
    moves between ticks. `"retro"`, the research read-out, is kept only for the parity checks.
  - `MotionStreamEnsemble`: a per-tick mean of the members' increments and corrections (the research ENS).
    `LongEgoPose` records its tick (tick features, every member, the mean) as one CUDA graph on a GPU: 2.4 ms for 3
    members. The members' states advance in place (`tick_once`), and the chain increment is computed on the device
    (`chain_increment_device`).
    `load_long_ego` reads a `long_ego/` directory; `BADAS31Model.load_long_ego` and `LongEgoPose.for_model` read the
    release spec's `long_ego`.
- The release spec (`badas3/release.py`, docs/SCHEMA.md): one `release` block in config.json for every shipped streaming
  model, BADAS-3.1 and badas-3-edge. It covers heads_dtype, stream, risk (threshold, sustain_k, logit_offset: one
  number or per mode), selector, presentation, long_ego and the licences. Each field is the model's spec, not a user
  option.
  - BADAS-3.1's heads run in bf16 (`warmup`; under bf16 autocast, outputs fp32), the validated precision. The
    fp32-heads option is gone.
  - The risk logit offset is applied in every output (per-window and stream) and so in the smoother's input.
  - `StreamState.risk_alert` is the spec's sustained-alert rule.
  - `release.long_ego: null` describes a release without the long-ego component (BADAS-3.1 r1). The model loads and
    streams; `LongEgoPose.for_model` / `load_long_ego` raise `LongEgoUnavailable` with the release note
    (`release.notes`).
- Risk gate and wide cameras (`badas3/multiview.py`; release spec `risk_gate`, `wide_camera`).
  - The gate applies to every camera: above the threshold on the offset risk probability, the K-way pick is the
    candidate with the shortest integrated displacement at 3 s. The base pick is not gated.
  - Cameras wider than 120 degrees are three overlapping views at the reference FOV, streamed as batch 3 and fused
    (mean K-way and base logits, max risk logit, the centre view's candidates). The horizontal FOV alone decides the
    split (`CameraMeta(width, height, hfov_deg=...)`); the vertical FOV is not needed.
  - This reproduces the reference implementation's picks on its stored NCAP outputs exactly (12892 / 12892 on the
    four rows).
- `badas3.presentation`: the joint presentation policy (`CameraMeta`, `plan_presentation`). It is the identity in the
  anisotropy band [0.75, 1.67], the bounded R1' side pad above it, and leaves wide cameras as their benchmark presents
  them. It is the one preprocessing of a BADAS-3.1 stream (`StreamingSession(camera=)`) and of the harness's 3.1 runs.
  `pad_amounts` / `pad_to_aspect` are generic helpers; their wide case equals `pad_to_training_aspect` byte for
  byte.
- Evaluation: `BADAS3Runner` loads a 3.1 checkpoint given to `--model`.
  - Windows are the cold-start window. `clip_pixels` and `stream_tokens` stream a clip.
  - `ego_pose_long` adds `--assembly motionstream --motionstream PATH` (methods `badas:motionstream[_fewshot]`), off
    by default.
- `RiskSmoother` time constants are defined in seconds: `RiskSmoother(config, rate_hz=)` derives its per-step values
  (EMA alphas, the rate limit, the spike look-back, the history) from the configured ones, which are per step at
  `reference_rate_hz` (8 Hz, BADAS-3.0's window rate); `time_constants()` reports them in seconds. At the reference
  rate (the default) the configured values are used as they are: BADAS-3.0's smoothing is bit-identical
  (`tests/test_smoothing_rate.py` checks it against the 3.12.1 smoother). `StreamingSession` steps a BADAS-3.1 model's
  smoother at its output rate (4 Hz).
- Docs: [docs/MODEL_CARD_BADAS31.md](docs/MODEL_CARD_BADAS31.md); docs/INFERENCE.md, "BADAS-3.1: streaming";
  docs/EVALUATION.md, "BADAS-3.1"; a README section.
- Tests: `tests/test_badas31.py` (CPU, tiny random config) checks that the stream equals the per-tubelet reference and
  the deployed streamer, that the first output is BADAS-3.0's window, the save / load round trip and the session.
  `tests/test_motionstream.py` checks deploy == forward and the calibration. `tests/test_eval_badas31.py` checks the
  harness. `tests/test_badas31_gpu.py` checks the CUDA graph and compile paths and, with `BADAS3_MODEL` /
  `BADAS31_MODEL`, the real weights.

## 3.12.1 (2026-11-13)

Same weights (`nexar-ai/badas-3.0` revision `3.10.0`) and the same package code as `3.12.0` (nothing under `badas3/` or
`benchmarks/` changed): every output is unchanged, and the benchmark stays audited against `3.12.0`, the tag its dataset
cards name.

- The example notebooks run on Google Colab: an Open in Colab badge on each, and one setup cell that clones this tag,
  installs the core package without touching Colab's PyTorch or Jupyter, logs in to Hugging Face from the `HF_TOKEN`
  secret (or asks), picks bfloat16 or float32 by GPU (a T4 runs float32), and fetches the NVIDIA sample clip from its
  official repository with the user's own access (`examples/sample_data.py`, `ensure_sample`). The 20 s sample clip is
  decoded into one preallocated array (01 peaked at 10.8 GB of host RAM, now 6.9 GB; Colab's free tier has 12.7 GB).
  The text of 01, 02, 03, 04 and 07 now describes the clip the notebooks fetch (it still described the clip shipped
  before 3.7.0); 02 saves and reloads its calibration as a source profile; 08 embeds the overlay video.
  `tests/test_notebooks.py` keeps them valid, output-free, badged and pinned to a current tag. examples/README.md lists
  time and memory measured in a Colab-equivalent environment.
- The trajectory pin tests accept a benchmark tag that is an earlier patch of the same minor (CLEANROOM.md
  `BADAS3_TAG` and the dataset card keep `3.12.0`); docs/RELEASING.md, "Patch releases".
- `public/export.py --push` pushes a release onto a public repository with history as the branch `release/<tag>` plus
  the tag; `main` takes it by pull request (merge commit), the only way the public repository's rules accept a change
  to `main` (a required secret scan). In `3.12.0`, `--push` pushed `main` directly, which the repository refuses;
  `3.12.0` itself was published this way by hand (getnexar/badas3 pull request 7). docs/RELEASING.md, "The public
  repository".

## 3.12.0 (2026-11-13)

Same weights (`nexar-ai/badas-3.0` revision `3.10.0`, `model.safetensors` unchanged). Zero-shot, sensor and fixed-factor
outputs are unchanged; the few-shot cells are re-run under the one calibration rule and re-pinned.

- Source profile: preprocessing and calibration are one reusable pipeline (`badas3.SourceProfile`, in the core
  package). A profile holds what is known about a camera, the presentation resolved from it, and the calibration
  factors with their provenance; `save` / `load` write a validated JSON file (`badas3.source_profile/1`).
  `python -m badas3.eval profile fit` builds one from your videos (or a prepared set) and `profile show` prints it;
  `python -m badas3 run --profile`, `pipeline.run_video(profile=)`, `run_stream(profile=)`, the processor
  (`processor(frames, profile=)`), `python -m badas3.overlay --profile` and `python -m badas3.eval prepare / run /
  predict --profile` apply a saved one without fitting. Every result records the profile it ran with. Described in
  docs/INFERENCE.md, "The source profile".
  - The presentation rule is `badas3/presentation.py` (moved from `badas3/eval/lens.py`). New: a camera given by its
    horizontal field of view; the `generic` presentation when nothing is known (16:9 canvas at the frame's width); a
    lens wider than the training range is left unchanged instead of raising. The four benchmark sets' presentations
    are the same numbers and the same bytes. `prepare_report.json` records what was applied as `notes.profile`.
  - The `video` adapter reads a speed label (`<stem>.speeds.csv`: `t,speed_mps`) as well as GT poses.
- Calibration: one rule for every dataset, task and deployment, `badas3/calibration.py` (`gated_ratio_k`; rule
  `gated-ratio`, version 2). k_hat = sum(true) / sum(pred) over the calibration pairs; k = 1 unless k_hat differs from
  1 by more than two of its standard errors and by more than 5 %, else (n k_hat + 1) / (n + 1). In the benchmark the
  calibration windows are the first 10 usable ones, not scored; the trajectory and speed rows use (head speed, sensor
  speed) pairs, the ego-pose rows (2 s and 15 s, stitched and chained) the distance of the row's own zero-shot track
  against the true distance. Every few-shot result records the fit (`fewshot`: rule, rule_version, k, k_hat, se, n,
  gate_closed, pairs, windows).
  - The deployment helpers use the same rule: `speed_factor_from_examples` and `calibrate_model_speed` count a pair as
    usable above the thresholds and raise `ValueError` with fewer than 10 usable pairs unless `min_pairs` is lowered.
  - Removed: the shrinkage geometric mean rule and everything that selected a rule (`run --fewshot-rule`,
    `fewshot_k`, the `FEWSHOT_RULE` variable of `rerun/run.sh` and `lens_matched/run.sh`). Dataset tags up to
    `v1.23-cvpr` hold few-shot cells fitted with that rule; they are reproduced with library tag `3.11.0`.
  - Removed: the in-run fit of the KITTI full-drive few-shot rows. They take a fixed factor (`--speed-factor 1.077`,
    as the published rows always did) or a profile.
- Speed factor: one name and one path. A known factor is `--speed-factor K` on `python -m badas3 run`,
  `python -m badas3.overlay` and `python -m badas3.eval run / predict` (`SourceProfile.fixed(K)` in Python); it is the
  profile's `speed` factor given as a number. The factor multiplies the head speed once, and the trajectories, the pose
  track and the assembled trail are integrated from that speed.
  - **Fix**: `python -m badas3 run --speed-scale K` and `python -m badas3.overlay --speed-scale K` scaled the assembled
    trail twice (about K^2); per-window outputs were right. The streaming trail now uses the profile's
    `track:stitcher` factor when it holds one, as the offline trail does.
  - Renamed: `--speed-scale` (inference) and `--fewshot-k` (evaluation) -> `--speed-factor`;
    `model.set_speed_scale` / `model.speed_scale` (also on `TensorRTRuntime`) -> `set_speed_factor` / `speed_factor`;
    `speed_scale_from_examples` -> `speed_factor_from_examples`; `StitcherConfig.speed_scale` -> `speed_factor`.
  - Removed: `k_speed` of `pipeline.run_video`, `OverlaySession.run`, `assemble_trajectory` and `TrajectoryAssembler`
    (hand the assembler the speed used), `speed_scale` of `pipeline.load`, `--speed-source` of
    `python -m badas3.overlay`. `python -m badas3 run --speed-source fewshot` without a factor is an error.
- Removed: the import paths `badas3.eval.lens` and `badas3.eval.windows` (use `badas3.presentation` and
  `badas3.eval.formats`), `prepare(lens_match=)` of the window adapters (`--lens-match TARGET` resolves to the set's
  built-in profile, passed as `profile=`), the `lens_match` note of `prepare_report.json`, `recut.py --no-clips`
  (`--poses-only`), and unused helpers.
- `prepare` records the presentation it applied in `prepare_report.json` (`notes.profile`) for every set it writes with
  clips, the plain squash included, and the tasks that run the model on a prepared window set read it from there. A set
  prepared by an earlier release has no such record and is refused until it is prepared again.
- Results records: the factor a few-shot row applied is `fewshot.k` (the record of the fit, or `{rule: "fixed", k}`);
  the separate `fewshot_k` field of `_run` (trajectory: `config`) is removed. In `results/ego_speed_v0.json` and the
  ego-pose bundle manifest the few-shot speed cell's factor is `speed_factor`.
- `public/export.py` updates the public repository: `--onto URL` builds one release commit on top of its `main` (tree =
  the tag's export, files no longer shipped deleted) and tags it, `--push URL` also pushes `main` (a fast-forward, never
  forced) and the tag. An empty remote still gets the release as its root commit. docs/RELEASING.md, "The public
  repository".
- Published numbers: every few-shot cell is re-run under the one rule (gated ratio, `rule_version` 2) and pinned.
  Future trajectory: dataset tags cut first, operator mirror `v1.24-cvpr` (`f3598a50`; `golden.json` sha256
  `521f3c59`, `results.tar` `6c450b0e`, `predictions.tar` `ff130d72`) and public repo `v1.24-cvpr` (`15a72357`;
  `golden.json` sha256 `6d555602`): the twelve prediction files of the two few-shot rows are replaced, their float16
  re-score tolerance is 11.0 mm (0.9 to 11.0 mm over the 14 rows), every other file is unchanged; minADE6 at 6.4 s of the
  few-shot rows, nuscenes / av2-sensor / av2-tbv / waymo / gold-eval-644 / chunk99-eval-100: 1.217 / 1.234 / 1.061 /
  1.518 / 1.275 / 1.358 (was 1.191 / 1.309 / 1.077 / 1.519 / 1.277 / 1.342). Ego goldens of 2026-11-13 (`ego_speed_v0`
  sha256 `8256e977`, `ego_pose_2s` `bf7369af`, `ego_pose_full_video` `47538a31`): the few-shot cells of speed v0,
  2 s pose and the full-video rows; `results/*.json`, `results/README.md` and the 18 matching files of
  `results/predictions/ego/` with their manifest entries are rebuilt, and `reproduce ego_speed_v0 | ego_pose_2s |
  ego_pose_full_video --level rescore` pass on them. Cells kept on the earlier rule, as their goldens state: the
  gold-eval-644 ego aggregates, the KITTI full drives (the fixed factor 1.077) and the internal Nexar long drives.
- `results/`: the twelve BADAS-3.0 cells of `ego_pose_full_video` on `waymo-long` and `av2-long` are the lens-matched
  runs (`run --task ego_pose_long --lens-match 0.60`; golden 2026-11-12 of the internal results repository). Their per-segment
  files and manifest entries in `results/predictions/ego/ego_pose_full_video` are rebuilt (the other 127 files are
  byte-identical); `results/ego_pose_full_video.json`, `results/kitti_full.json` (source version and sha256 only) and
  `results/README.md` follow. The golden's gold-eval-644 column is extracted as aggregates only, as for the 2 s arm:
  no per-segment file ships and `reproduce` does not gate it. `reproduce ego_pose_full_video --level rescore` passes
  on the new bundle. Stitched, camera speed, median ATE: waymo-long 16.52 -> 10.07 m, av2-long 3.45 -> 2.44 m; the two
  ten-segment-calibrated rows got worse on av2-long under the earlier rule (3.09 -> 5.38 m stitched, 2.32 -> 3.78 m
  chained); re-run under the one rule they are 2.37 m and 2.74 m.

## 3.11.0 (2026-11-12)

Same weights (`nexar-ai/badas-3.0` revision `3.10.0`, `model.safetensors` unchanged) and, without the new option, the same outputs.

- `badas3.eval.lens` and `prepare --lens-match TARGET` (window sets) / `run --lens-match TARGET` (`ego_pose_long` on
  sequence sets): optional lens-matched presentation of narrow-lens cameras (Waymo, nuScenes, Argoverse 2) before the
  square resize, from each dataset's calibration and the training cameras' geometry (`datasets/data/lens_match.json`).
  Off by default; without the option every output is byte-identical. Reproduction:
  `benchmarks/future_trajectory/lens_matched/`. `reproduce` and `recut.py build` pass `--lens-match 0.60` for nuscenes,
  av2-sensor, av2-tbv and waymo when clips are prepared: the published cut of those four sets from dataset tag
  `v1.20-cvpr` on.
- Fix: `run --lens-match` is applied by `ego_pose_long`, the task that reads native-resolution video. It had been wired
  into `ego_pose_2s`, whose clips `prepare` has already lens-matched, so the 15 s sets ignored the option.
- Future trajectory, generic re-run tolerance: `golden.json` `rerun.tolerance` (`{"abs_m": 0.01, "rel": 0.02}`) is one
  rule for every metric and machine: a re-run in the K-way environment matches when every cell mean is within 1 cm or
  2 % of its value, whichever is larger. `harness/rerun_compare.py` `compare_means`, `rescore_check.py --rerun` and
  `rerun/run.sh --compare operator` stay exact first and report a cell within the rule as WITHIN TOLERANCE (its
  predictions are then not byte-compared). The metre values by metric that the `v1.20-cvpr` and `v1.21-cvpr` goldens
  stated (`rerun.tolerance_m`) are still read from such a golden.
- Future trajectory, operator mirror `v1.23-cvpr` (commit `601755c1`) pinned (`harness/pins.json` `inputs`, the operator
  pins): the lens-matched clips of the four sets and the 32 BADAS-3.0 cells re-run on them (`v1.20-cvpr`), a 14th row,
  Alpamayo 2 Edge 2B (`v1.21-cvpr`; 84 public cells), and a `golden.json` with the generic tolerance, re-cut tier-C
  floors of 34, 33, 33 and 35 dB for the four sets and tier-D floors of 5 cm (top-1: 10 cm) (`v1.22-cvpr`); `v1.23-cvpr`
  re-measures the float16 re-score tolerances of the eight BADAS-3.0 rows (now 0.9 to 9.3 mm over the 14 rows).
  `recut/measured/` and the encoder fingerprints are those of the lens-matched cut; `tests/test_recut_check.py` builds
  its fixture where `recut_check.py` reads it (`<root>/<set>/prepare_report.json`) and takes its floors and deltas from
  the golden it is given.
- Future trajectory, public repo `v1.23-cvpr` (commit `c0396c22`) pinned (`pins.json` `public`): 84 public cells, 14 rows
  over the six public sets, all re-scoring within the row tolerances (`v1.22-cvpr`, the same predictions, missed 7 with
  the tolerances it had kept from `v1.19-cvpr`); `results/trajectory.json` and `results/README.md` are rebuilt from its `golden.json`.

## 3.10.0 (2026-11-02)

Same weights. The trajectory output stops instead of rolling backward. The head emits acceleration and curvature per 0.1 s step; the decode integrated them without a floor on speed, so a candidate that braked to a stop and kept a negative acceleration reversed along its line (a decode artifact, not a model prediction). `BADAS3Model.rank_modes`, the overlay pipeline and the TensorRT runtime now return `integrate_forward_stopping`: the speed is held at zero once it reaches zero (vectorised: the clamped speed is the unclamped running speed minus its running minimum below zero; equal to the step-by-step recursion to 1e-13, `tests/test_stop_decode.py`). The K-way selector still reads the unclamped decode it was trained on, so the logits and every pick are unchanged; only the geometry of candidates that come to a stop differs. `rank_modes(..., stop=False)` returns the 3.10.0 output; the ONNX graph keeps only the logits and is unchanged. Training is unchanged.

The benchmark rows were re-run with this release in the shipped environments (`benchmarks/*/redump`, `rerun`), and the dataset tags cut first, as the release order requires: future-trajectory public `v1.19-cvpr` (commit `84e0163a`; the operator mirror `v1.19-cvpr`, commit `c08cf396`, after `v1.18-cvpr` carried the rows with the 3.9.0 float16 tolerances), Euro NCAP `v1.5-cvpr` (`86f01bff`) and DCA-Bench `v1.3-cvpr` (`7358f3f2`); `harness/pins.json` of each arm names them and `results/` is rebuilt from them. Future trajectory, mean of the five Table 1 sets: ego-history minADE6 1.111 -> 1.098 m, the head's own top-1 2.994 -> 2.952 m, the selector's 3.106 -> 3.043 m; the four rows without the selector are now the same forward as the K-way rows, ranked by the head (`predictions_base.jsonl`, new), so their minADE6 equals the K-way rows'. Euro NCAP mean protocol score 0.292 -> 0.296 (75 deg) and 0.363 -> 0.365 (150 deg), false-positive rates unchanged; `rederive.sh` reproduces the new fixed-commit tables byte for byte. DCA-Bench: every verdict and pick unchanged (54 and 32 of 100), the plans and the min-gap columns of `scores.csv` move. The ncap task gains the `exp002` rows (the head's own pick, same forward).

## 3.10.0 (2026-10-31)

First open-source release (Apache-2.0). Same weights and model outputs as 3.2.0 to 3.8.0 (model.safetensors, config.json and preprocessor_config.json byte-identical). The repository and the Hugging Face repositories start with a clean history at this release; the earlier history is kept internally. Commit ids in historical records below and in `RUNS.md` and `recut/measured/` refer to that earlier history; the operative pins (weights revision, dataset commits) name the new commits.

Everything since 3.8.0: the unified evaluation and inference framework (one adapter per upstream dataset, `python -m badas3.eval {env,fetch,verify,prepare,run,score,reproduce}`, `python -m badas3 run`), the published numbers in `results/` with our predictions, the dataset metadata (id lists, checksums, own labels) cleared for publication with no third-party data redistributed (a recorded decision of the Head of Research, 2026-10-31), DCA on the public Kaggle clips (56 / 32).

### Changes merged before 3.10.0

Same weights, same model outputs. Open-source release preparation. New `results/`: the published numbers on the public benchmarks (future trajectory, Euro NCAP, DCA-Bench), generated by `results/build.py` from the `golden.json` each arm pins, with the command that reproduces every table; `tests/test_results_folder.py` keeps the page, the JSON and the README's K-way paragraph in step. Code and weights are licensed under the Apache License 2.0 (`LICENSE`, `LICENSE-WEIGHTS`; licence slot applied); `NOTICE` lists third-party terms (V-JEPA 2 via transformers, the OFL fonts, the Nexar Collision Prediction sample clip, the Euro NCAP protocol transcription, the upstream datasets). Added `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, issue and pull-request templates and a CPU test workflow (Python 3.10 to 3.12). Packaging: SPDX licence metadata, the `test` extra installs pandas and pyarrow (the suite failed to collect without them), `transformers<6`, `tensorrt>=10.13,<10.14` (10.13 is the verified line; 10.16 cannot build the graph and TensorRT 11 removed the flags `badas3.export` uses). README: install from GitHub with pip, a `trust_remote_code` section for users of the Hub repository alone, the K-way paragraph quotes the current DCA-Bench and Euro NCAP rows instead of the retired 162-clip bench, notebook and sample-clip text matches what ships, warm-up time, the overlay sentence, a provenance section without internal checkpoint names. The public export leaves out maintainer tooling (conversion and release scripts, design records) and now ships `docs/latency_a100.json`; `public/export.py --push` refuses without `BADAS3_PUBLIC_AUTHOR`. A person's name removed from three comments of the vendored scorers (manifests re-pinned, `modified_from_upstream` recorded); `tests/test_licence_labels.py` runs outside a git checkout. `python -m badas3.eval run` exits non-zero when no window scored (it used to write an `n_ok=0` summary and exit 0).

Unified evaluation, step 1 (trajectory): no third-party data is downloaded from our repositories. One adapter per upstream dataset, `badas3/eval/datasets/{av2,nuscenes,waymo,physicalai}.py`, fetches from the official source, verifies against the pins and prepares exactly the published ids: `python -m badas3.eval fetch|verify|prepare <adapter> --set <set> --raw RAW --out OUT`. The id lists, source pins, clip sha256s and the encoder fingerprint moved into the package (`badas3/eval/datasets/ids/`). PhysicalAI follows the ground-truth recipe in `benchmarks/future_trajectory/recut/README.md`; `gold-eval-644.4cam` is a set of the physicalai adapter. `badas3/eval/windows.py` is now `formats.py` (the old name still imports), and `WindowWriter` writes the t0-anchored cut through a `WindowSpec`; the model runner is `badas3/eval/model.py`, the trajectory task `badas3/eval/tasks/trajectory.py`, and every task shares one few-shot calibration helper. Removed: the trajectory fetch stage of `run` (`--hf-revision` on `--task trajectory`), `bench.fetch trajectory --cut`, `recut/fetch_shipped.py`, `recut/recut_rebuild.sh`, `recut/physicalai_tierb.py`, `recut/pin.json` and the v3-window builders (`build nuscenes|av2_sensor|av2_tbv|waymo`, `physicalai` gold-eval and chunk99 variants); `recut/recut.py` is a thin wrapper over the adapters. Model numerics unchanged.

Unified evaluation, step 2 (ego pose, speed, KITTI): the ego-pose tasks moved to `badas3/eval/tasks/ego_pose.py` and a new speed task, `--task speed` (`tasks/speed.py`, port of `speed_v0_bench.py`; metrics `speed_v0_*` in `metrics.py`), runs on the same 2 s windows. `python -m badas3.eval score` re-scores published per-window predictions: speed v0 of the VO baselines against the GT of the locally prepared windows, and the ego-pose baselines by re-aggregating their per-window errors (the runs kept errors, not trajectories). New sets on the adapters: `av2-long` (av2; the 148 logs published as ids), `waymo-long` (waymo; the 100 segments published as ids, vehicle_pose pinned), `nvidia-native` (physicalai; the 100 chunk-99 clips), `kitti` and `kitti-full` (new adapter `kitti`: the 112 window ids, PNGs read from the official zip by range requests, drives pinned as groups). The few-shot helper takes the speed rule (`count="windows"`). The ego tasks now pass `--revision` to the model. Removed: `badas3/eval/builders/` and the `build` / `builders` commands (the Nexar builder is internal and left the public package; the nuScenes index base and the split lists moved to `badas3/eval/datasets/`).

## 3.8.0 (2026-10-17)

Same weights, same model outputs. The public trajectory path covers all 78 cells. A2S 34B, Alpamayo R1 10B and Alpamayo 1.5 ran gold-eval-644 at NVIDIA's fixed anchor, t0 = 5.1 s, on a 4-camera cut, not on the v3 window that `ids/gold-eval-644.ids.parquet` publishes, so their predictions could not be re-scored against a rebuilt v3 ground truth (clean-room run 10 failed at level 1 on exactly these three cells). `recut.py build gold-eval-644 --poses-only --manifest ids/gold-eval-644.4cam.ids.parquet` now rebuilds that cut's ground truth from upstream: the online egomotion label, t0 = `t0_s` on the label clock, 16 present and 64 future poses at 0.1 s, `scipy` cubic spline and slerp, expressed in the frame at t0. It is written to `<out>/gold-eval-644.4cam/` and matches the private mirror's `data/4cam` manifest on 644 of 644 windows (positions bit-identical, quaternions within 3.7e-8; CPython 3.10.12, recut lock). `rescore_check.py` picks each cell's rebuilt manifest from its own `hf.ids`. `harness/env/recut-venv.lock` gains `scipy==1.15.3` (the version `kway-venv.lock` already pins). The dataset repo's `v1.17-cvpr` adds the ids file, points the three cells at it and corrects the card's and `golden.json`'s statement that every model ran gold-eval-644 on our 1.0 s grid. `harness/pins.json` `public` names `v1.17-cvpr` (commit `e814b887`), cut before this tag as the release order requires; the 78 prediction files are byte-identical to `v1.16-cvpr`. Clean-room protocol: public re-score in the release gate, the three MCP resource tools in the deny list, the launch line of run 10; `recut/README.md` dangling references fixed.

## 3.7.0 (2026-10-15)

Same weights, same model outputs. One fetcher for the three benchmarks, `python -m badas3.bench.fetch ncap|dca|trajectory`, reading repo, tag and commit from each arm's `harness/pins.json`; the dataset repos no longer carry a `fetch.py`. NCAP is pinned at `v1.4-cvpr` (commit `ed661aa4`) and DCA at `v1.2-cvpr` (commit `8bcb3ce2`), each the previous tag with `fetch.py` deleted and a card naming this tag and weights revision `db626280`. `benchmarks/future_trajectory` is the audit folder for the trajectory benchmark: vendored scorer, level 1 from an HF snapshot alone, level 3 re-cut tooling, `badas3.eval --task trajectory` as level 2, the clean-room protocol. The harness reads the public repo `nexar-ai/badas3-bench-future-trajectory` at `v1.16-cvpr` (commit `bc90b1e0`) by default and rebuilds ground truth and re-scores from upstream; the private repo is behind `--operator`. NVIDIA PhysicalAI-AV licence label corrected to the NVIDIA AV Dataset License and the NVIDIA sample clip removed from `examples/`.

## 3.6.0 (2026-10-13)

Same weights, same model outputs. New eval task `--task dca`. `benchmarks/dca` is the audit folder for DCA-Bench with the vendored scorer, and level 1 reproduces the five result files byte-identical from the HF snapshot alone. Clean-room protocol for both levels. It pins the dataset repo `nexar-ai/badas3-bench-dca` at `v1.1-cvpr` (commit `5ab09fbd`), cut first in the release order. Both scripts stop when the tag no longer resolves to that commit, and the pre-cut scaffolding (`--staged`, the commit placeholder, a required `--roster`) is gone.

## 3.5.4 (2026-10-13)

Same weights, same model outputs. `benchmarks/ncap` pins the dataset repo at `v1.3-cvpr` (commit `335e935c`), cut first with a card naming this tag and weights revision `db626280`, the first pair in the new release order. `harness/pins.json` carries the dataset commit and both `run.sh` scripts stop when the tag no longer resolves to it; the GPU python runs only on the cuDNN `gpu-venv.lock` pins, checked before any dump, and the clean room launches without the login profile.

`benchmarks/ncap/rerender/envelope.json` tests the control (89 of 90, +0.0009), commits clean-room run 2's record (unpinned cuDNN, not a source) and corrects the README's control and range statements.

## 3.5.3 (2026-10-12)

Same weights, same model outputs. `benchmarks/ncap` pins the dataset repo at `v1.2-cvpr`, whose card names this tag and weights revision `db626280`. The rerender envelope is widened from the fix-29 render.

`benchmarks/ncap/rerender/` pins the Vulkan loader CARLA 0.9.16 needs (Ubuntu 22.04 `libvulkan1` 1.3.204.1-2, `env/system.json`), checks it before the render stage and fails within seconds, with CARLA's exit code and log tail, when CARLA dies; teardown kills CARLA's own process group instead of `pkill -f`.

## 3.5.2 (2026-10-12)

Same weights, same model outputs. `benchmarks/ncap/` now pins the dataset repo at `v1.1-cvpr` (HF revision
`98e6adeb`): `v1.0.7-cvpr` without its copy of the audit code, every data, results and scenarios file byte-identical.
The clean-room bundle for the NCAP arm is this tag plus that one. Run records keep the tag they ran at.

## 3.5.1 (2026-10-12)

Same weights, same model outputs. The Hugging Face export no longer ships `benchmarks/` to `nexar-ai/badas-3.0`: the
model repo is the package plus weights, and the audit tooling stays in this repository only. 3.5.0 was
tagged but never pushed to HF.

## 3.5.0 (2026-10-12)

Same weights, same model outputs. The package learns to run the Euro NCAP bench, and the benchmark audit
tooling moves in.

- `badas3.eval run --task ncap --root <HF snapshot> --row badas3_3_2_0 --out <dir>`: the BADAS row of the NCAP
  crash-avoidance bench from the shipped twin windows, dumped and scored with the vendored scorer under
  `benchmarks/ncap/harness/upstream/`. A full redump on one GPU reproduces both rows inside
  `benchmarks/ncap/redump/envelope.json`.
- `benchmarks/ncap/`: rederive, redump and rerender, moved from the internal results repository and reading the HF
  snapshot only; level 1 reproduces the six fixed-commit files byte for byte from the snapshot alone.
- A release script exports a tag of this repo to `nexar-ai/badas-3.0` and checks it blob for blob.
- `badas3.egg-info/` is no longer tracked.

## 3.4.1 (2026-09-21)

Same weights, same model outputs, same benchmark decode. One display fix.

- `integrate_forward_stopping(controls, v0, dt)`: the unicycle roll-out with the speed held at zero once
  it reaches zero. The training decode (`integrate_forward`, unchanged, still what the model and the
  selector use) has no clamp, so a braking candidate whose deceleration outlasts the stop rolled the car
  backward along its own line; on a collision clip the chosen future pointed 12 m behind the car for the
  thirteen windows before impact. `OverlaySession.futures_world` now uses the stopping decode, so the drawn
  future of a hard brake ends where the brake stops the car. Identical for any candidate that never stops.
  The model has no way to forecast reversing (its anchor speed is a magnitude and its anchors are forward
  futures), so the clamp hides nothing real.

## 3.4.0 (2026-09-20)

Same weights, same outputs. One new rendering option: a per-output overlay.

- `OverlayStyle(focus=...)` with `focus` in `FOCUS_MODES = ("all", "risk", "trajectory", "ego_pose", "speed")`.
  "all" is the combined overlay unchanged. Each other value composes the picture beside that one output:
  `risk` shows a large collision-risk reading with the risk timeline across the foot; `speed` the speedometer
  with the speed over the clip (a new `OverlayState.speed_history`, filled by `iter_states`); `ego_pose` the
  trace with the measured trail only, plus distance travelled and heading; `trajectory` the trace with the
  candidate futures only, plus the horizon, the chosen future's likelihood and the six likelihoods as bars.
  The caption follows the focus ("[ BADAS 3.0 · COLLISION RISK ]" and so on) unless set explicitly.
  Streaming and offline renderers take it through the style, so the API can offer it per job.

## 3.3.4 (2026-09-18)

Same weights, same PyTorch outputs as 3.3.3 (bit for bit: `TrajectoryEncoder1D.hand_features` returns
exactly what it did). Three TensorRT fixes, found by running the engine on real dashcam windows in a server.

- `TrajectoryEncoder1D.atan2` maps a (0, 0) segment to atan2(0, 1) = 0, the value torch.atan2 already
  returns, before the call. A stationary candidate (the car stopped) makes every segment (0, 0); the ONNX
  decomposition of atan2 divides y by x and selects, and TensorRT carries the 0/0 through the select, so an
  engine answered NaN mode logits on every window with a stopped candidate (18 of 89 windows of a collision
  clip) while the base logits, tokens and the other heads stayed finite. Verified on a stand-alone engine
  of the feature function: NaN before, identical to PyTorch after.
- `TensorRTRuntime.raw` waits for the caller's CUDA stream before copying the input into the engine's
  buffer. Without the wait the copy could run before the caller's normalisation kernels had written the
  window, and the engine answered with the previous window's output (identical consecutive windows).
- `build_tensorrt_engine(..., fp32_heads=True)` (default with `fp16=True`) pins every layer outside the
  encoder to float32 (`OBEY_PRECISION_CONSTRAINTS`), the split the PyTorch path uses (encoder under bf16
  autocast, heads in float32); `encoder_layer(name)` is the predicate. `compare_runtimes` reports
  `nonfinite_windows`.
- Known bad TensorRT release: 10.16.1.11 cannot build this graph (Myelin fails on the selector's
  MatMul+Add fusion, "Could not find any implementation for node .../selector/Add_1"); reproduced on two
  machines. 10.13.3.9 builds and verifies it. Pin the 10.13 line until a newer release is shown to work.

## 3.3.3 (2026-09-18)

Same weights, same outputs as 3.3.2.

- `OverlaySession.run(..., runtime=)` takes a `badas3.export.TensorRTRuntime` (or any callable returning a
  BADAS3Output) in place of the per-window forward; the model still supplies the config and the stitcher.
  Windows run in chunks of the runtime's batch size (1 for an engine). This is what lets a server run the
  batched path on an engine too, not only the streaming one.

## 3.3.2 (2026-09-18)

Same weights, same outputs as 3.3.1.

- `iter_states(..., time_overrides={frame: t})` evaluates a frame's state at a given display time. A
  narrator that freezes on a window's anchor frame passes the window's exact anchor time, so the frozen
  picture is the nearest frame while risk, speed, pose, futures and the timeline cursor are the window's
  own values, and the readouts agree with the description's `p`. The timeline cursor follows the
  state's time.

## 3.3.1 (2026-09-17)

Same weights, same outputs as 3.3.0. One change to the overlay, on review.

- The SPEED card carries a speedometer again, drawn in the site's vocabulary: a 240 degree hairline
  track, the value as a Fired Earth arc, quiet mono figures at 0, half and full scale, a quartz needle on
  a square hub, with the STIX reading and `v = 17 km/h` beside it (`draw_speedometer`).

## 3.3.0 (2026-09-17)

Same weights, same outputs, same conventions as 3.2.2. The video overlay is redrawn in the Empiric
Earth design language, built from the parts of empiricearth.com rather than from a dashboard idiom.

- The frame is 16:9 at `--panel-h` (default now 1080): the picture as an evidence card (square
  corners, hairline border, grey uppercase tab, the equation `t = 104.0 s` under it, a rule along its top
  in the band colour past caution); the trail and futures drawn on the ground as a trace with
  record-style callouts (`MEASURED`, `FORECAST · +6.4 S`, the filled `EGO · NOW`), a faint dot field and
  a 10 m scale bar; collision risk, speed and the timeline as statistic cards with hung statistics in
  STIX Two Text Italic (Fired Earth) and their equations (`p = 0.60`, `v = 17 km/h`, `T = 186 s`).
- Type is the brand's: Geist, Geist Mono, STIX Two Text, Source Serif 4, rendered with Pillow from
  files shipped as package data with their OFL licences (`badas3/overlay/brand/`), with the raster
  lockup. Pillow is a dependency. Only the ten palette colours and the two data colours are used;
  a test checks it.
- The trace is drawn supersampled and averaged down; lines are opaque in colours mixed towards the
  ground, which is what alpha gives on a flat ground without copying the canvas per stroke.
- API: `camera_width` returns the 16:9 frame width; `BevGeometry.fit` takes the camera aspect;
  `frame_layout`, `band_top` and `timeline_box` expose the layout; `render_bev` returns the trace on
  its own ground. `OverlayStyle` fields changed with the composition (no `bev_aspect`, `dash_h`,
  `turquoise`, `purple`; new `card`, `heading`, `stat`, `camera_w`, `row_h`, ...). `draw_gauge`,
  `draw_dashboard`, `draw_risk_meter` are gone; `alert_bar` remains as an alias of `alert_rule`.

No weight, config or model-output change; TensorRT engines built from 3.2.0 remain valid.

## 3.2.2 (2026-09-17)

Same weights, same outputs, same conventions as 3.2.1. One overlay fix.

- The risk timeline strip along the bottom of the overlay was indexed by window number: column x showed
  window round(x / W * N), which places window n at n / N of the clip. Window n is known at `anchor_t[n]`
  (about 2 s + n / 8), so the strip ran ahead of the alert bar and the risk meter, which draw
  `session.risk_at(t)`, by up to the warm-up and the two disagreed for whole seconds (the strip already
  red while the meter was still amber). The strip is now a time axis sampled through the same
  interpolation as `risk_at`, grey before the first window, so the column under the cursor is the value
  the meter shows at that instant. `OverlayState` gains `risk_history_t` and `timeline_end`; `iter_states`
  fills them; `risk_timeline(..., times, t_end)` keeps the old stretched behaviour when they are absent
  (the streaming renderer, whose cursor sits at the newest sample).
- Tests: `tests/test_overlay.py` sweeps the clip and asserts the strip column beside the cursor carries
  the band of `risk_at(t)`, and that `iter_states` places the strip on the display time axis.

No weight, config or model-output change; TensorRT engines built from 3.2.0 remain valid.

## 3.2.1 (2026-09-16)

Same weights, same outputs, same conventions as 3.2.0. Two packaging fixes found while verifying the
release against torch 2.14 and transformers 5.17.

- `warmup(compile=True)`, the shipped sub-50 ms path, crashed on torch 2.14 and newer.
  `encoder_forward` selected the encoder with `self._compiled or self.encoder`, and from torch 2.14
  `bool(OptimizedModule)` raises: it defines no `__bool__`, so Python falls back to `__len__`, which
  forwards to the wrapped module and raises `TypeError: VJEPA2Encoder does not support len()`. The
  identity test `is not None` replaces it. torch 2.9 returned True, which hid the problem. The eager
  path was never affected, so a full clip run succeeded while the compiled path was dead.
- `badas3.__version__` reported "3.1.0" in the 3.2.0 release, so anything logging the model version
  from the package recorded the wrong release.
- Tests: `tests/test_loading.py` now covers the compiled path (nothing did: every existing test calls
  `warmup(..., compile=False)`), and `tests/test_version.py` pins `__version__` to pyproject.

No weight, config or output change: `model.safetensors` and `config.json` are byte-identical to 3.2.0,
and every `component_sha256_16` is unchanged. TensorRT engines built from 3.2.0 remain valid.

## 3.2.0 (2026-09-16)

One rater, one risk head. Same backbone, generator and heads as 3.1.0; the K-way selector is refitted
so that it reads the package's own collision-risk head, and the package ships nothing twice.

- The selector's risk FEATURE is now `risk_head` (exp005), the tensor behind `risk_prob`. Members
  were refitted on its logit with the recipe otherwise frozen (same pool, same ordinary windows, same
  false-alarm budget); standardisation refit (mean -2.581, std 3.070), slow-anchor constant -0.157.
  Real-pipeline rows against 3.1.0: crash bench 53/162 replay (51), 0 lost; NCAP v2 99/256 paired
  pass (100), 37 intervened (37); chunk-99 top-1 ADE 2.3147 (2.3332) at batch size 1; Nexar 4.195
  (4.174). minADE6 unchanged: the candidates never changed.
- `trajectory_head.selector.risk` (the exp002 copy) and `trajectory_head.selector.base_cls` (the copy of
  `cls_head`) are gone. `KWaySelector` takes the head's own logits and the risk logit as inputs; the
  selector is 0.45M parameters (was 9.1M) and one attention readout per tick cheaper.
- `rank_modes(h, v)` no longer takes the tokens; `rank_modes(h, v, base_only=True)` is the debug /
  ablation path (the head's classifier ranks). `BADAS3Output.trajectory_base_logits` stays as the
  ablation readout; `trajectory_logits` is the one ranking the car drives.
- Loading a 3.1.0 `config.json` (selector with `use_risk_feature` / `risk_hidden` / `risk_num_heads`)
  raises: that layout is not loadable by this code. Pin `revision="3.1.0"` with 3.1.x code, or use the
  3.2.0 weights.
- The conversion script asserts the K-way file's risk-feature head hashes to the package `risk_head`
  and its classifier copy equals `cls_head`, and ships neither. `config.lineage.component_sha256_16`
  drops `selector_risk_feature`.
- TensorRT engines built from 3.1.0 must be rebuilt (the selector graph changed).

## 3.1.0 (2026-09-15)

The K-way selector ships: the trajectory ranking the model drives on is now the selector's, not the
head's own linear classifier. BADAS-3.0 = backbone + heads + selector (benchmark rows in the internal results repository).

- `trajectory_head.selector` (`KWaySelector`): the head's classifier logits plus the mean residual of
  five small transformer members that read each candidate's decoder feature, its xy trajectory and the
  standardised collision-risk logit of the exp002 risk head, plus one constant on the slow anchor.
  The argmax is the pick. No threshold anywhere.
- `BADAS3Output.trajectory_logits` is the selector's ranking; the head's own classifier is
  `trajectory_base_logits` (and `trajectory_base_best`), the ablation arm. `BADAS3Model.heads()` no
  longer returns a `trajectory_logits` key: the ranking needs the integrated candidates, so it comes
  from the new `rank_modes(h, tokens, v)` after `select_speed`. The eval runner, `from_tokens`, the
  overlay session and the ONNX/TensorRT wrapper all rank through it.
- The selector reads the candidates in metres, so the speed source is part of its input. The
  benchmark rows were scored with the sensor speed; deployment with the head speed is the same weights
  on a slightly different input. TensorRT engines rank inside the graph with the head speed and add a
  `trajectory_base_logits` output (engines built with 3.0.0 must be rebuilt).
- Weights: the conversion script starts from the 3.0.0 tensors, verifies the K-way file's backbone
  and trajectory head are identical to them tensor for tensor, and adds only the selector
  (9.1M parameters, 8.7M of them the risk-feature head; `config.lineage.selector`). Two collision-risk heads now live in the package:
  `risk_head` (exp005, produces `risk_prob`) and `trajectory_head.selector.risk` (exp002, a selector
  input); both hashes are in `config.lineage.component_sha256_16`.
- Parity: the packaged model against the reference stack that scored
  the benchmark rows, on real windows in pose and video mode: nuScenes 24 and AV2-sensor 150 windows,
  tokens / controls / risk feature bit-identical, logits within 1.2e-6, every pick identical, and the
  selector flips 14 of 150 AV2-sensor picks, the ledger's count.
- The selector runs in its own dtype and returns fp32 logits, so the README's `warmup()` (bf16) path
  works; `tests/test_selector.py` covers the bf16 forward and a save/load round trip of a selector model.
- `badas3.eval`: the trajectory summary averages the top-1 keys (`ade1_*` / `fde1_*`), which the
  ledgers always carried and the 3.0.0 summaries dropped; with a selector present the runner also
  scores the head's own pick per window (`ade1_base_*`, `base_pick_differs`), the same-run ablation.
- Every other head, the stitcher, streaming and training code are unchanged.
  `badas3.training` fine-tunes the head's own classifier; the selector is not retrained by it.

## 3.0.0 (2026-09-09)

First release of the `badas3` package and the `nexar-ai/badas-3.0` weights.

- One Hugging Face model (`BADAS3Model`, `BADAS3Config`, `BADAS3VideoProcessor`) with four heads
  (trajectory, pose, speed, collision risk) and the trajectory stitcher, converted losslessly from
  the internal exp005 release; component hashes in `config.lineage`.
- `warmup()` for compiled batch-1 inference, `speed_source` head / sensor / fewshot,
  `badas3.streaming.StreamingSession`, `badas3.export` (ONNX, TensorRT, `TensorRTRuntime`).
- `badas3.overlay`: the canonical video overlay (offline session + pure renderer + causal
  streaming form + command line).
- `badas3.training` (fine-tuning of any head or the stitcher; Nexar Collision Prediction and
  NVIDIA PhysicalAI-AV adapters) and `badas3.eval` (benchmark set builders, scoring, golden file).
- Eight executed example notebooks, two sample clips.
- Fix: weights loaded incorrectly under `transformers` 5 (parameters re-initialised after loading
  without a warning). `tests/test_loading.py` guards it.
