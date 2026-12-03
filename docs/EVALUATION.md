# BADAS-3.0 evaluation: rebuilding the sets, scoring, and the golden file

`badas3.eval` is the clean re-implementation of the harness that produced the
BADAS-3.0 benchmark (the datasets `nexar-ai/badas3-bench-future-trajectory`,
`nexar-ai/badas3-bench-ncap-crash-avoidance` and `nexar-ai/badas3-bench-dca`). It does three
things:

1. **fetch** and **prepare** the evaluation sets from their official sources into the benchmark window format,
   one adapter per upstream dataset (`python -m badas3.eval fetch|prepare <adapter> --set <set> --raw RAW --out OUT`,
   `badas3/eval/datasets/`: av2, nuscenes, waymo, physicalai, kitti, and the public Nexar Kaggle data through
   `nexar_collision` and `dca`; the Nexar fleet sets `nexar_3d_recon`, `nexar_manual_gt` and `nexar-long` are internal
   and not part of the public package),
2. **run** the packaged model on a set and write result files in the harness schemas
   (`python -m badas3.eval run ...`),
3. **golden**: assemble a `golden.json` from a directory of result files
   (`python -m badas3.eval golden ...`).

**Repository names.** The Hugging Face organisation `nexar-ai` became `empiricearth` on 2026-11-16. The pins, the golden files and the benchmark runners keep the names the results were released under (`nexar-ai/badas-3.0`, `nexar-ai/badas3-bench-*`); Hugging Face redirects them, so both names resolve to the same commits, and the weights check accepts either name (it prints `[badas3] weights verified` before a run loads the pinned weights).

Every port was checked against the code that ran the benchmark. Those reference copies are internal
and not published; each section names them for provenance.
`tests/test_eval.py` holds the parity tests.

The user guide comes first (concepts, datasets, reproducing every published number, your own videos, your own
dataset); the reference sections after it (numbered) give the formats, extraction rules and scoring in full.

# Guide

## Quick start

```bash
pip install -e ".[eval]"
python -m badas3.eval datasets                        # every adapter: sets, official source, access, licence
python -m badas3.eval reproduce --list                # every arm: sets, results file, tolerance per level
python -m badas3.eval reproduce trajectory --raw RAW --work WORK --level rescore --set av2-sensor --dry-run
python -m badas3.eval reproduce trajectory --raw RAW --work WORK --level rescore --set av2-sensor
```

`--dry-run` prints the exact commands of the chain without touching the network or a GPU; without it they run and the
last thing printed is a PASS / FAIL table against `results/`.

## Concepts

```
official download --adapter--> BADAS format --task--> outputs --metric--> cell --report--> results/<arm>.json
     (RAW)          fetch/verify/   (OUT/<set>/)  run      (predictions)  score    (numbers)  golden / build.py
                    prepare
```

* **Adapter** (`badas3/eval/datasets/<name>.py`, base class `datasets.base.Adapter`). The only code that knows a
  dataset. `fetch` downloads from the official source, `check` / `verify` compare every upstream file with the pins
  published under `badas3/eval/datasets/ids/`, `prepare` turns the published id list into one BADAS format. It knows
  nothing about models or metrics.
* **Format** (`badas3/eval/formats.py`). Four sample kinds: WINDOW (`manifest.parquet` + 16-frame 256x256 clips,
  20 past and 64 future ego poses; trajectory, ego pose 2 s, speed), SEQUENCE (a long video and its GT track; ego pose
  over 15 s), CLIP (`clips.parquet`: labelled videos scored over sliding windows; collision risk), SCENARIO (a closed
  scenario a committed plan is scored in; Euro NCAP, DCA-Bench).
* **Task** (`badas3/eval/tasks/`). Reads one prepared set, runs the one predictor (`badas3/eval/model.py`, the packaged
  `empiricearth/badas-3.0`) and writes predictions plus a summary in the harness schema.
* **Metric** (`metrics.py`, `metrics_risk.py`, the vendored scorers of NCAP and DCA through `scorers.py`).
* **Report**. `golden` assembles cells into a `golden.json`; `results/build.py` extracts the public numbers into
  `results/*.json` and `results/README.md`; `reproduce` compares a run with them.

Nothing third-party is hosted: the package ships id lists, checksums of the upstream files, Nexar's own labels and
annotations, our predictions and the result files. Every pixel and pose comes from your own download.

## Datasets

| adapter | sets | official source | access | licence | disk | `--raw` |
|---|---|---|---|---|---|---|
| `nuscenes` | nuscenes | nuscenes.org, v1.0-trainval | account, licence accepted | CC BY-NC-SA 4.0 | metadata + the blob archives that hold a clip frame | `RAW/nuscenes` |
| `av2` | av2-sensor, av2-tbv, av2-long | `s3://argoverse` (anonymous) | none | CC BY-NC-SA 4.0 | 0.7 + 0.8 GB (0.07 GB poses only); av2-long 15 GB | `RAW/av2` |
| `waymo` | waymo, waymo-long | `gs://waymo_open_dataset_v_2_0_1` | Google account, Waymo terms accepted, pinned gcloud | Waymo non-commercial | about 73 GB (all 202 validation camera parquets, also for `--poses-only`) | `RAW/waymo` |
| `physicalai` | gold-eval-644, chunk99-eval-100, gold-eval-644.4cam, nvidia-native | HF `nvidia/PhysicalAI-Autonomous-Vehicles` (gated) | HF account, licence accepted | NVIDIA AV Dataset License | about 21 GB | `RAW/physicalai` |
| `nexar_collision` | kaggle_test (risk Kaggle protocols) | HF `nexar-ai/nexar_collision_prediction` | HF account, auto-approved | Nexar Open Data License | about 5 GB | `RAW/nexar_collision` |
| `dad` | dad_test | the authors' project page (manual download) | none | academic research use | about 2.7 GB | `RAW/dad` |
| `dota` | dota_test | the authors' repository (manual download) | none | academic research use | frames release | `RAW/dota` |
| `dada` | dada_test | the authors' repository (manual download) | none | academic research use | DADA-2000 small test | `RAW/dada` |
| `ncap` | ncap | HF `nexar-ai/badas3-bench-ncap-crash-avoidance` (our renders) | none (public) | Nexar; catalogue MPL-2.0 | 5 to 16 GB per rig while unpacking | `RAW/ncap` |
| `dca` | dca | HF `nexar-ai/nexar_collision_prediction` + `nexar-ai/badas3-bench-dca` | HF account | Nexar Open Data License | about 1 GB | `RAW/dca` |
| `video` | video | your own files | none | yours | your files | a file, a folder or a list file |

| `kitti` | kitti (ego pose 2 s, speed), kitti-full | KITTI odometry zips (public S3) | none | CC BY-NC-SA 3.0 | PNGs read by range requests: about 9 GB (kitti), 22 GB (kitti-full) | `RAW/kitti` |

The ego-pose 15 s sets (av2-long, waymo-long, nvidia-native) and KITTI are long native-rate videos with their GT track
(SEQUENCE): their `prepare` encodes the drives, so it needs the pinned encoder even at `--level rescore` (below).
`python -m badas3.eval datasets` prints the same from the adapters themselves, which are the source of truth. The
manual-download datasets say on `fetch` which page to use and which layout `--raw` must have.

Per set, by hand:

```bash
python -m badas3.eval fetch   av2 --raw RAW/av2 --set av2-sensor                    # idempotent, resumable
python -m badas3.eval verify  av2 --raw RAW/av2 --set av2-sensor                    # every file against its pins
python -m badas3.eval prepare av2 --raw RAW/av2 --set av2-sensor --out WORK/prepared    # encoder: imageio-ffmpeg's
python -m badas3.eval run --task trajectory --set av2-sensor --root WORK/prepared --speed-source head --dtype bf16 \
    --out WORK/runs/av2-sensor.json
python -m badas3.eval risk prepare --set dad_sliding --raw RAW/dad --data WORK/prepared       # collision risk
python -m badas3.eval risk run     --set dad_sliding --data WORK/prepared --out WORK/runs/dad
```

`prepare` verifies first and writes nothing when the upstream does not match its pins. Every prepared set has a
`prepare_report.json`: the id list and its sha256, the upstream files checked, the encoder, the window identity
against the id list (tier A), and the sha256 of the set's index file.

### Lens-matched presentation (optional)

The presentation rule (what a camera's parameters do to the frame before the square resize) is described once, in
[INFERENCE.md](INFERENCE.md#the-source-profile-preprocess-calibrate-predict), "The source profile". In the benchmark,
`prepare --lens-match 0.60` applies the built-in profile of the set (`SourceProfile.for_set`, rule P3: a 16:9 canvas of
width focal / 0.60); windows, frame picks and ground truth are unchanged. It applies to `waymo`, `nuscenes`,
`av2-sensor` and `av2-tbv`; the camera constants are `badas3/eval/datasets/data/lens_match.json` (each dataset's own
calibration). Off by default: without the option the frame goes straight to the square. `prepare --profile P.json` applies a saved
profile instead (your own sets). `prepare_report.json` records what was applied (`notes.profile`, the plain squash
included), and every task that runs the model on the set reads it from there; a set prepared by an earlier release,
whose report has no such record, is refused until it is prepared again.
From dataset tag `v1.20-cvpr` on, the published future-trajectory cells of these four sets are the lens-matched cut,
and `reproduce` passes `--lens-match 0.60` whenever it prepares their clips. The
15 s sequence sets store native-resolution video, so there the same option is given to `run --task ego_pose_long`.
Commands, table and results: `benchmarks/future_trajectory/lens_matched/README.md`.

## Reproduce everything

`python -m badas3.eval reproduce <arm>` chains, per set of the arm, fetch -> verify -> prepare -> run -> score, then
compares every reproduced number with `results/<arm>.json` within the arm's documented tolerance and prints a
PASS / FAIL table (also written to `WORK/reproduce/<arm>.<level>.json`). It exits 0 only when no row fails (a KNOWN-ND row reports its delta and does neither; a row whose step was skipped with `--skip` is SKIPPED, not FAIL).

```bash
python -m badas3.eval env build all                                                # once: the pinned environments (below)
python -m badas3.eval reproduce trajectory --raw RAW --work WORK --level rescore   # CPU, no weights
python -m badas3.eval reproduce trajectory --raw RAW --work WORK --level rerun     # one GPU
python -m badas3.eval reproduce risk --raw RAW --work WORK --level rerun --set dad_sliding
python -m badas3.eval reproduce ncap --raw RAW --work WORK --level rescore
python -m badas3.eval reproduce all --raw RAW --work WORK --level rescore          # every arm, one summary
```

`reproduce all` runs every arm in turn (one arm failing does not stop the others), prints one summary and writes
`WORK/reproduce/all.<level>.json`; it exits 0 only when every arm does.

A row whose run did not execute in this invocation (`--skip run`, or a chain that stopped before it) is SKIPPED even
when an earlier run left its output on disk: only this invocation's results are credited.

Two levels:

* **rescore** (CPU). Our published predictions are scored against ground truth you prepared from the official
  download (trajectory: `prepare --poses-only`, no clips), or the arm's tables are re-derived byte for byte from the
  shipped plans and ledgers (ncap, dca). No GPU, no model weights.
* **rerun** (one GPU). The model, `empiricearth/badas-3.0` at tag `3.10.0` (the weights every published BADAS row ran;
  the run checks `model.safetensors` against its pinned sha256 before loading), on the clips you prepared.

| arm | results | rescore tolerance | rerun tolerance | provenance of the rerun tolerance |
|---|---|---|---|---|
| trajectory | `trajectory.json` | every metric of every public cell within the row's float16 tolerance of golden.json (0.9 to 11.0 mm), window count exact | tier A exact; per set and K-way row, the cell means of minADE6 / minFDE6 (1.0 to 6.4 s) and of top-1 ADE (6.4 s) within the cell's tier-D delta; nuscenes, av2-sensor, av2-tbv and waymo prepared with `--lens-match 0.60`. The published cells follow golden.json `rerun`: bit for bit on the GPU class a cell was run on, and on another GPU generation every cell mean within `rerun.tolerance`: 1 cm or 2 % of the cell mean, whichever is larger | golden.json `recut` (deltas: 2 x the measured cell-mean change of the full upstream rebuild, at least `min_delta_m`: 5 cm, top-1 10 cm, from `v1.22-cvpr` on; 5 mm before), applied by `benchmarks/future_trajectory/harness/recut_check.py --tiers AD`; golden.json `rerun.tolerance`, one generic rule for every metric and machine: the largest cell-mean changes between the reference GPU class and one B200, both in the K-way environment on the same clips (nuscenes, camera v0, 2026-11-12), are 0.4 % of minADE6 (5.9 mm), 0.8 % of minFDE6 (25.2 mm), 1.0 % of top-1 ADE (33.9 mm) and 0.9 % of top-1 FDE (80.7 mm) |
| risk | `risk.json` | exact at the stored precision (4 decimals; mTTA 2) | AUC 0.0006, AP 0.001, mAP@TTA 0.0008, mTTA 0.04 s | 2 x the largest change of the 2026-10-29 gate-B run (all five sets from the official download vs golden: AUC 0.0003, AP 0.0005, mAP@TTA 0.0004, mTTA 0.02 s; per-window probability change median 0.0008, p95 0.015), table in `badas3/eval/tasks/risk.py` |
| ncap | `ncap.json` | fixed-commit CSVs byte-identical | plans and verdicts within `benchmarks/ncap/redump/envelope.json` | the envelope of the recorded redumps |
| dca | `dca.json` | the five result files and the twins' four byte-identical | both BADAS rows' pass counts equal to the published 56 and 32 (public clips), and their drivable passes, twin false-positive and pair rates equal to the published ones | `benchmarks/dca/public` (the published run; exact) |
| ego_pose_2s | `ego_pose_2s.json` | exact at the stored precision | BADAS rows: **KNOWN-ND**, the delta is reported, never PASS; FAIL beyond 10 % (sanity bound) | not bit-reproducible: per-window ATE a median 1.4 to 2.6 % off the published rows, as between two runs of the original harness (section 7) |
| ego_pose_full_video | `ego_pose_full_video.json` | exact at the stored precision | BADAS rows: **KNOWN-ND**, the delta is reported, never PASS; FAIL beyond 10 % (sanity bound) | not bit-reproducible: per-segment ATE a median 0.1 to 4 % off the published rows on all three sets, cell medians up to 3.9 %; the sanity gate is 2.5 x that (section 7) |
| ego_speed_v0 | `ego_speed_v0.json` | exact at the stored precision | MAE and RMSE within 0.6 % relative; its medians and within-x % shares are **KNOWN-ND** | 2 x the measured 0.1 to 0.3 % reproduction of MAE and RMSE (section 7); the order statistics: the per-window drift of section 7 |

In a clean-environment run (a fresh clone, the K-way environment, 2026-10-30) 9 of the 18 BADAS medians of the av2-long
15 s cells (ego_pose_full_video) moved by more than 0.6 % (largest: sensor-speed stitcher sim3 0.3831 against 0.3716,
+3.1 %). Those rows are KNOWN-ND (table above): the delta is reported, and only a move beyond the 10 % sanity bound
fails.

The ego arms' steps are registered by the ego-pose adapters; their gates are fixed here. No tolerance is a free
choice: each is the arm's official gate or 2 x a measured, documented run-to-run spread (the trajectory recut rule's
headroom), and `reproduce` prints its provenance. A KNOWN-ND row neither passes nor fails: `reproduce` exits 0 when no
row fails. Inside the pinned environment (`benchmarks/future_trajectory/harness/env/`) a trajectory re-run is
bit-identical on the GPU class a cell was run on and within golden.json `rerun.tolerance` of the cell means (1 cm or
2 % of the value, whichever is larger) on another GPU generation, and the arms' level-2 gates (`rescore_check.py --rerun`, `redump/run.sh`) are stricter still.

Layout: `RAW/<adapter>/` holds each official download as its provider names the files (fetch writes it there; for a
manual download, unpack it there). `WORK/prepared/<set>/` the BADAS format, `WORK/hf/<bench>/` the snapshots of our
published predictions, `WORK/reproduce/<arm>/` the run outputs. `--skip fetch` reuses a RAW you already have. The risk
rescore scores every published row from `results/predictions/risk/` (our predictions, one gzipped JSONL per row and
set, sha256 in its `manifest.json`) against our labels in the package and, for Kaggle, the dataset's own
`solution.csv`; it downloads no video. `--predictions FILE` scores a `{model: {set: ...}}` store of your own instead.

### From a clean machine

Checked end to end on 2026-10-30 (a fresh clone, a new venv, empty caches, CPU only):

```bash
git clone https://github.com/empiric-earth/badas3.git && cd badas3          # at the release tag
python3.11 -m venv venv && source venv/bin/activate                    # any CPython >= 3.10
pip install -e ".[eval]"                                               # about 4 minutes
hf auth login                                                          # or export HF_TOKEN=...: the gated third-party sets
```

Then the one setup step, which builds every pinned environment the chain runs in (measured: 25 minutes, 23 GB):

```bash
python -m badas3.eval env build all          # into ~/.cache/badas3/envs (or --dir / $BADAS3_ENVS)
python -m badas3.eval env list
```

`env build` also checks that torch in `main`, `kway` and `gpu` maps the cuDNN of its own environment (one convolution
when a GPU is visible), and a system cuDNN on `LD_LIBRARY_PATH` is dropped for every step `reproduce` launches.
`reproduce` picks them per arm and level; `--python`, `--bench-python`, `--ffmpeg` and `RECUT_GCLOUD` still override, and
it prints what it uses. Each download is checked against its sha256 and nothing is a new pin:

| environment | what | used by |
|---|---|---|
| `main` | a venv of the current interpreter with this checkout, `pip install -e ".[eval,video]"`; its imageio-ffmpeg is the pinned static ffmpeg 7.0.2 (sha256 `e7e7fb30...`, `datasets/encoder.py` `FFMPEG_PIN`), the encoder of every step that writes video | `--ffmpeg` when `IMAGEIO_FFMPEG_EXE` is unset and the interpreter running `reproduce` has no imageio-ffmpeg |
| `kway` | CPython 3.10.12 (python-build-standalone 20230726, `harness/env/python.json`) + `benchmarks/future_trajectory/harness/env/kway-venv.lock` (torch 2.10.0+cu128) + `nvidia-cudnn-cu12==9.10.2.21`: the environment the K-way-gated rerun tolerances were measured in | `--python` of the trajectory, ego_pose_2s, ego_pose_full_video, ego_speed_v0 and kitti_full reruns |
| `scorer` | the same CPython + `benchmarks/ncap/harness/env/crashbench-venv.lock` (numpy, pandas, scipy, shapely; no torch), the env the NCAP and DCA tables were derived in | `--bench-python` of ncap and dca |
| `gpu` | `benchmarks/ncap/redump/env/install_gpu_venv.sh` with that CPython (downloads from the Hugging Face Hub) | `--python` of the ncap and dca reruns |
| `gcloud` | the Google Cloud SDK 588.0.0 (`harness/env/python.json` `cloudsdk`) | the `waymo` and `waymo-long` fetch |

The Waymo fetch also needs your Google account to have accepted the Waymo terms at waymo.com/open, with its
application-default credential in `~/.config/gcloud/` (`gcloud auth application-default login`). The steps run this
checkout's code (`python -m badas3.eval` from the checkout root), so the pinned venvs need no badas3 install. To build
an environment by hand instead, the commands are in `envs.py` (`badas3/eval/envs.py`) and the pins in the files named
above.

* **Order and disk.** Run `reproduce` arm by arm and delete `RAW/<adapter>` after each arm. Measured for the CPU level
  (`--level rescore`): trajectory av2-sensor + av2-tbv 3 min (0.08 GB of poses), nuscenes 3 min (the 0.5 GB metadata
  archive), chunk99-eval-100 2 min (1.4 GB of PhysicalAI egomotion and camera files), gold-eval-644 about 5 min (19 GB of
  camera zips, read for their frame timestamps), waymo about 20 min (73 GB; the hash check takes about 6 min, once:
  `prepare` reuses the stamp `verify` leaves in `RAW/.badas3_verified/` while no file changed), our trajectory predictions 0.36 GB; ncap 10 min (3.0 GB snapshot); dca
  2 min (0.17 GB snapshot). Measured for `--level rerun` on the cheapest set of each arm, on an A100 shared with other
  jobs (2026-10-30): risk dada2000_sliding 3 min; trajectory, ego_pose_2s and ego_speed_v0 on av2-sensor 2 min each
  after a 3 min prepare; dca 2 min after a 7 min prepare; kitti_full 33 min after 14 min of fetch and encode (22 GB);
  ego_pose_full_video av2-long 97 min after 21 min of fetch and encode (15 GB); ncap 44 min (both rigs). `ego_speed_v0` scores the same window sets: run it right after `trajectory`, before
  deleting RAW, with `--skip fetch --skip verify --skip prepare` (seconds) for the sets already prepared.

Adding an arm is one `Arm(...)` entry in `badas3/eval/reproduce.py`.

## Evaluate your own videos

To just run the model on videos (risk, alerts, speed, futures, the assembled trajectory, an overlay), use
`python -m badas3 run` ([INFERENCE.md](INFERENCE.md)). To give your camera the preprocessing and calibration the
benchmark sets get, fit a source profile first and pass it to `prepare` and `run` with `--profile`
([INFERENCE.md](INFERENCE.md#the-source-profile-preprocess-calibrate-predict), "Three ways to get a profile"). This section turns your videos into a **benchmark**: with
ground-truth ego poses and / or collision labels, the published tasks score them and report cells in the published
schema. Three commands:

```bash
python -m badas3.eval prepare video --raw my_clips/ --out work/prepared --set video --labels labels.csv
                                                                     # poses: <stem>.poses.csv beside each video
python -m badas3.eval run --task trajectory --set video --root work/prepared --dtype bf16 --out work/trajectory.json
python -m badas3.eval risk run --set video --data work/prepared --out work/risk          # -> work/risk/cell.json
```

(`--task ego_pose_2s` and `--task speed` score the same prepared set.) The same in Python, one call that writes
`work/report.json` with one cell per task:

```python
from badas3.eval import evaluate
report = evaluate("my_clips/", "work/", tasks=("risk", "trajectory", "ego_pose_2s", "speed"),
                  labels="labels.csv")
report["cells"]["risk"]["metrics"]["auc_roc"], report["cells"]["trajectory"]["metrics"]["minade6_6.4s"]
```

Tasks the inputs cannot support (no labels, no poses) are listed under `report["skipped"]`. `prepare` always uses
the reference preprocessing (the clips it writes are the benchmark format); `tests/test_custom_benchmark.py` runs
this end to end.

The `video` adapter turns any video file, folder or list file (any frame rate and resolution) into the window format
the model reads, with the same resampling, squash and encoder as the benchmark sets:

```bash
python -m badas3.eval prepare video --raw drive.mp4 --out OUT --set video
python -m badas3.eval prepare video --raw clips/    --out OUT --set video --stride 0.5
python -m badas3.eval predict --root OUT --set video --out preds.jsonl      # risk, speed, 6 futures per window
```

The encoder is the static ffmpeg imageio-ffmpeg installs (`pip install -e ".[eval,video]"`), the pinned one;
`--ffmpeg /abs/path/ffmpeg` (or `ffmpeg=` in Python, or `IMAGEIO_FFMPEG_EXE`) picks another, and the `ffmpeg` on PATH
is never used. `predict` runs on the GPU when one is visible and on the CPU otherwise (fp32; about 40 s per window on a
32-core machine, so a 13 s clip at the default stride takes about 8 minutes). Each line of `preds.jsonl` is one window:
`clip_id`, `t0_s`, `risk_prob`, `speed_mps` and the 6 ranked futures (`modes_xy`, metres, x forward, y left).

* **Windows.** Model frames are the source frames at index `round(k * fps / 8)`. A window is 16 consecutive model
  frames (2 s); the last one ends at the last model frame and the others step back by `--stride` seconds (default 1.0)
  while a full window fits. The anchor is `t0 = (k_last + 1) / 8` s on the video clock, so the pixels span
  `[t0 - 2 s, t0)` as in every benchmark set. The same input and ffmpeg give byte-identical clips and manifest.
* **Batches.** A folder (every `*.mp4`, `*.mov`, `*.avi`, `*.mkv`, `*.m4v` below it, sorted) or a list file: `.txt`
  with one path per line, or `.csv` with a `video` column and optional `clip_id`, `poses`, `target`, `time_of_event`.
* **Ground-truth ego poses** enable trajectory, ego pose and speed scoring: `<video stem>.poses.csv` (or `.parquet`)
  beside each video, or the list file's `poses` column, with columns `t, x, y, yaw` (planar) or
  `t, x, y, z, qx, qy, qz, qw` (SE(3)); `t` in seconds on the video clock. With poses, only windows whose
  `[t0 - 1.9, t0 + 6.4]` s the track covers are written, and the set scores like any benchmark set:
  `python -m badas3.eval run --task trajectory --set video --root OUT --out traj.json`.
* **Labels** enable collision-risk scoring: `--labels labels.csv` (`clip_id,target,time_of_event`, the event time in
  seconds on the clip's clock, empty for negatives) or the list file's columns; prepare then also writes
  `OUT/video/clips.parquet`. Two ways to score:

  ```bash
  python -m badas3.eval risk run   --set video --data OUT --out R                  # the published protocol (one GPU)
  python -m badas3.eval risk score --set video --data OUT --predictions preds.risk.jsonl --out cell.json
  ```

  `risk run` decodes your files directly, every 16-frame window at stride one model frame, and writes `R/cell.json`
  (AUC, AP, F1 at 0.75, mTTA). `risk score` reads the `preds.risk.jsonl` that `predict` writes beside `preds.jsonl`
  (the same windows in the risk format); with `prepare video --stride 0.125` those are exactly the protocol's windows,
  read from the prepared clips (one H.264 re-encode), so it is a close approximation that also runs on a CPU. The
  re-encode moves each window's probability a little (on five cuts of the sample clip: median 0.01, max 0.24), which
  leaves AUC and AP close but can move mTTA by seconds when the risk hovers near the 0.75 threshold; quote `risk run`.

## Add your own dataset

Subclass `Adapter` and implement three methods; the CLI, `prepare_set` (the driver every caller uses) and the
reports come with the base class. A complete adapter for a labelled-clip dataset (the CLIP format the risk task reads),
in a file of your own, `my_clips.py`, with its pins in a TSV beside it the way the published sets keep them under `ids/`:

<!-- example: custom-adapter (tests/test_eval_framework.py runs this block) -->
```python
from pathlib import Path

from badas3.eval.datasets.base import CLIP, Adapter, PrepareReport, check_file, read_tsv
from badas3.eval.datasets.risk_clips import write_clip_set


class MyClips(Adapter):
    name = "my_clips"
    sets = ("my_test",)
    kind = CLIP
    source = "https://example.org/my-dataset"
    access = "a free account; about 1 GB"
    licence = "CC BY 4.0"
    pins = Path(__file__).with_name("my_test.sources.tsv")      # path, bytes, sha256, target, time_of_event

    def rows(self):
        return read_tsv(self.pins)

    def fetch(self, raw, set_name, poses_only=False):
        raise NotImplementedError(f"download from {self.source} and unpack into {raw}/videos/")

    def check(self, raw, set_name, poses_only=False):
        self.check_set(set_name)
        bad, touched = [], []
        for r in self.rows():
            check_file(Path(raw), r["path"], r["bytes"], r["sha256"], bad, touched)
        return {"ok": not bad, "problems": bad, "touched": touched, "wall_s": 0.0}

    def prepare(self, raw, out, set_name, poses_only=False):
        rep = PrepareReport(self.name, set_name, expected=len(self.rows()))
        rep.pin_ids(self.pins)
        rep.verified_sources = self.verify(raw, set_name)        # raises before anything is written
        rows = [{"clip_id": Path(r["path"]).stem, "upstream": r["path"], "target": int(r["target"]),
                 "time_of_event": float(r["time_of_event"]) if r["time_of_event"] else None,
                 "group": None, "usage": None, "lead_group": None, "synth_source": None} for r in self.rows()]
        write_clip_set(Path(out) / set_name, Path(raw), rows)
        rep.built = len(rows)
        rep.write(Path(out) / set_name)
        return rep
```

Name it as `module:Class` wherever the CLI takes an adapter, from the directory that holds `my_clips.py` (or with it on
`PYTHONPATH`); nothing in the package changes. `verify` is derived from `check` (or the reverse: implement whichever is
natural). The risk task scores any labelled clip set prepared under `--data` by its set name, like the external sets
(sliding windows):

```bash
python -m badas3.eval verify  my_clips:MyClips --raw RAW --set my_test
python -m badas3.eval prepare my_clips:MyClips --raw RAW --set my_test --out DATA
python -m badas3.eval risk run --set my_test --data DATA --out R          # one GPU: R/cell.json
```

To list it in `python -m badas3.eval datasets` and use a short name, add one line to `badas3/eval/datasets/__init__.py`
(`"my_clips": ("my_clips", "MyClips")`); a published risk protocol other than the default goes in
`badas3.eval.tasks.risk.RISK_SETS` (adapter, adapter set, protocol, scorer). For a window set, subclass `WindowAdapter`
with a `SetReader` (`window(row)` maps one published id to poses and source frames, `frames(ids)` returns the 16
squashed frames) and the shared driver does verification, the manifest, the clips and the tier A / B / C report.

The contract every adapter keeps:

* `prepare` writes exactly the published ids, never re-derives them, and stops before writing when an upstream file is
  missing or differs from its pin.
* `prepare_report.json` in every prepared set: the list it read and its sha256, what was checked, counts against the
  list (`exact` is true only when every id was built), and the sha256 of the index file (`manifest.parquet` or
  `clips.parquet`).
* Determinism: the same inputs, list and pinned encoder give a byte-identical index file and clips.
  `tests/test_datasets.py` checks it on the AV2 adapter and `tests/test_eval_framework.py` on the video and example
  adapters.

# Reference


## 1. The window format ("V3")

One set is a directory:

```
<set>/manifest.parquet     uuid, window_idx, mp4_path, present_pose_ego (20 x 7), future_pose_ego (64 x 7)
<set>/clips/<name>.mp4     16 frames at 8 Hz, 256x256, plain squash (cv2 INTER_AREA), h264 yuv420p
```

* Poses are `(x, y, z, qx, qy, qz, qw)` at 10 Hz in the **window frame**: `present[0]` is the
  SE(3) identity, x forward, y left (as the internal reference cutters wrote them).
  `present[-1]` is the anchor t0, `future[0]` is t0 + 0.1 s, `future[-1]` is t0 + 6.4 s.
* The clip holds the 2.0 s of pixels before the anchor sampled at `t0 - 2.0 + i / 8` s
  (the training clip contract, `nexar_video_cut.py`), i.e. the last frame sits 0.125 s
  before t0 on the academic sets. The 16 frames are never exactly on an 8 Hz grid because no
  source camera runs at a multiple of 8 Hz; see "true frame times" below.
* Clip names: `<uuid>.mp4` where the uuid already encodes the window (nuScenes, AV2, Waymo),
  `<uuid>_w<idx:02d>.mp4` elsewhere (PhysicalAI, Nexar).

Readers (`badas3/eval/formats.py`):

| class | view | source of the semantics |
|---|---|---|
| `V3Manifest` / `V3Window` | trajectory harness: `gt_xy` (64 x 2, window frame), `v0_sensor` (finite difference of the last two present poses at 10 Hz), `past_pose_ego` (20 x 7 history in the anchor frame), `to_window_frame` (ego prediction to window frame through the anchor `2 atan2(qz, qw)`) | `harness/bench_argmax/bench.py`, `bench_adapters/badas.py`, `badas_autonomy/core/data/dataset.py` |
| `V3Window.ego_window()` | ego-pose harness on a V3 clip: 16 native frames, true frame times, GT xy at those times in the anchor frame | internal ego-pose harness, `V3Windows` |
| `ClipWindows` | 2 s windows or one 15 s segment per full-length clip with a GT track beside it | internal ego-pose harness, `ClipWindows` |
| `WindowWriter` | what every builder uses to emit a set in the exact contract (resumable, validates poses and frames, encodes with the cutters' ffmpeg settings) | internal reference cutters, `encode_mp4` |

`python -m badas3.eval validate <set>` checks a set against the contract.

**True frame times.** The ego-pose harness scores the 16 frames at their real capture times
relative to the anchor: nuScenes carries microsecond timestamps in the `clip_frames`
filenames; AV2 (20 Hz) and Waymo (10 Hz) are reconstructed from the native rate with the
stride `round(k (N - 1) / 15)`; anything else gets a uniform grid over 1.9 s.

## 2. The sets

### Trajectory sets (eight) and 2 s ego-pose sets

| set | windows | raw source | licence | adapter / builder | fidelity of the port |
|---|---|---|---|---|---|
| `nuscenes` | 272 | nuScenes v1.0 val, CAM_FRONT 1600x900 (~12 Hz) | CC BY-NC-SA 4.0, account required | adapter `nuscenes` | full port of `cutters/nuscenes_cutter.py` |
| `av2-sensor` | 150 | Argoverse 2 Sensor val, ring_front_center 1550x2048 at 20 Hz | CC BY-NC-SA 4.0, anonymous S3 | adapter `av2` | full port of `cutters/av2_cutter.py` |
| `av2-tbv` | 532 | Argoverse 2 TbV val, same camera | same | adapter `av2` | full port |
| `waymo` | 404 | Waymo Open Perception v2 validation, FRONT 1920x1280 at 10 Hz | Waymo licence, gcloud auth | adapter `waymo` | full port of `cutters/waymo_perception_cutter.py`; the reference read a Nexar mirror, this reads the public bucket |
| `gold-eval-644` | 644 | NVIDIA PhysicalAI-AV, camera_front_wide_120fov 1920x1080 at 30 Hz | [NVIDIA Autonomous Vehicle Dataset License Agreement](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/blob/main/LICENSE.pdf), gated HF dataset | adapter `physicalai` | the recipe of the published poses, see section 3 |
| `chunk99-eval-100` | 1200 | same, chunk 99 | same | adapter `physicalai` | same |
| `nexar_3d_recon` | 1076 (protocol rows) | Nexar fleet, COLMAP SfM ground truth | internal | `nexar` (adapter) | schema port; converter not preserved |
| `nexar_manual_gt` | 741 (protocol rows) | Nexar VRU incidents, curated GPS + IMU | internal | `nexar` (adapter) | full port of `build_vru_gt_v3.py` |
| `kitti` (ego-pose only) | 112 | KITTI odometry 00-10, left colour camera 1241x376 at 10 Hz | CC BY-NC-SA 3.0, public zips | adapter `kitti` (ids: seq, anchor) | full port |
| `nvidia-native` (ego-pose only) | 200 (2 per clip) | the 100 chunk-99 clips at native resolution | as PhysicalAI | adapter `physicalai`, set `nvidia-native` | the provider's files; windows are cut at run time |

### 15 s segments (full-video ego-pose)

| set | segments | file contract | builder |
|---|---|---|---|
| `nvidia-native` | 100 | `<uuid>.mp4` (30 Hz, 1920x1080) + `<uuid>.egomotion.offline.parquet` | adapter `physicalai` (`nvidia-native`) |
| `av2-long` | 148 | `<log>.mp4` (every ring_front_center frame, 20 Hz, 1550x2048) + `<log>.egomotion.offline.parquet` (timestamp us, qx..qw, x, y, z; exact poses, yaw-only rebase to the first frame) | adapter `av2` (`av2-long`) |
| `waymo-long` | 100 | `<seg>.mp4` (FRONT at its true rate, about 10 Hz) + `<seg>_pose.npz` (`gt` (N, 3) = forward, right, up relative to the first vehicle pose; `gt_t`) | adapter `waymo` (`waymo-long`; not run end to end here) |
| `nexar-long` | 68 | `<uuid>.mp4` resampled to 10 Hz + `<uuid>_pose.npz` (same layout, initial-heading frame) | internal, not in the public package |

The `av2_long` builder was written from the AV2 Sensor val logs because the original script
was not preserved; it was verified to reproduce the shipped parquet of log `02678d04` to
1e-7 m and the frame count (319) and timestamps exactly.

## 3. Extraction rules per set

**nuScenes** (`datasets/nuscenes.py`; the window placement is the maintainer `plan`, the published ids are its output). Official 150 val scenes (vendored list). Per scene,
non-overlapping 8.4 s slots: nominal = first sample_data timestamp + 0.1 s + w x 8.4 s; the
anchor t0 is snapped to the nearest CAM_FRONT frame (exact pose row asserted) and the 10 Hz
grid is rebuilt from it (window start t0 - 1.9 s). Poses interpolate the union-of-sensors ego
pose stream (worst neighbour distance <= 50 ms or the window is dropped), yaw from the
scalar-first quaternion, yaw-only rebase to the window start. Windows moving < 1 cm over 6.4 s
are excluded and listed. Clip frames: nearest CAM_FRONT to `t0 - 2.0 + i / 8` s (max phase
error 125 ms, duplicates fatal). Full 1600x900 frame squashed to 256x256 (`stretch_full`;
the 900 centre crop is available as `resize_mode=center_crop_900` but is not the benchmark).
uuid `nsval:<scene>:<t0_cam_us>`; extra columns `scene`, `t0_cam_us`, `clip_frames`.

**Argoverse 2** (`datasets/av2.py`). The 10 Hz grid is every second ring_front_center frame
(exact 20.000 fps); every grid timestamp must have an exact `city_SE3_egovehicle` row
(scalar-first quaternions, duplicates deduped, float64 throughout). Slots start at
`cam_ts[2] + w x 8.4 s` snapped to the nearest frame. Clip frames: nearest native frame to
`t0 - 2.0 + i / 8` s (alternating 3/2 stride, snap <= 25 ms). Portrait 1550x2048 frame
squashed to 256x256 (`stretch_full`; `center_crop_1550` optional). uuid
`av2s|tbv:<log>:<grid0_ns>`, window_idx = index within the log.

**Waymo** (`datasets/waymo.py`). Two windows per segment at native frames 0 and 84. Poses are
the per-image rolling-shutter-corrected `[CameraImageComponent].pose` dated by
`pose_timestamp` (about +51 ms after the frame timestamp), interpolated (linear position,
sin/cos yaw) onto the 10 Hz grid anchored at the start frame's pose time; yaw-only rebase.
Clip frames: nearest native frame (pose timeline) to `t0 - 2.0 + i / 8` s. uuid
`<segment>:<start_frame>`.

**PhysicalAI** (`datasets/physicalai.py`). The published ids fix the windows: chunk99-eval-100 takes w = 0..11 for the
100 chunk-99 UUIDs, gold-eval-644 one window per UUID of NVIDIA's gold-eval list. Pose k of window w sits at
`t_cam0 + w + 0.1 k` s on the label clock (`t_cam0` the clip's first camera timestamp; offline label, else online),
interpolated (linear positions, slerp rotations), rebased with the full SE(3) of the window-start pose and cast to
float32; clip frame i is the camera frame nearest `t_cam0 + w + i / 8` s, squashed with `INTER_AREA`. The set
`gold-eval-644.4cam` is the t0-anchored cut the external planners ran (NVIDIA's fixed 5.1 s, poses only). The recipe and
how it was recovered: `benchmarks/future_trajectory/recut/README.md`. The set `nvidia-native` is the 100 chunk-99 clips
as the provider ships them (`<uuid>.mp4` + the egomotion parquet), the ego-pose source.

**KITTI** (`datasets/kitti.py`). PNGs read from the official zip with HTTP range requests (each drive's PNGs pinned as one
group), encoded per drive at 10 Hz CFR (crf 18, odd widths cropped by one pixel). The 2 s windows are the published ids
(`ids/kitti.ids.parquet`): sequences 00, 01, 03, 06, 07, 09; anchors 19, 99, 179, ... (8.0 s stride,
at most 40 per sequence, 112 in total); frames at `a - 19 + round(k x 19 / 15)`; GT (forward,
left) = (z, -x) of the anchor camera frame. Native frames go to the model (the processor
squashes them); the padded variant exists only for full drives (below).

**Nexar** sets (`nexar_3d_recon`, `nexar_manual_gt`, `nexar-long`) are Nexar-internal data: their numbers are not part
of the public results and their builder is not in the public package.

## 4. Scoring

### Trajectory (`--task trajectory`)

Port of `bench.py` + `bench_adapters/badas.py` / `badas_camv0.py`. Per window: the 16 frames
through `BADAS3VideoProcessor`, one forward, the 6 modes ordered by logit (mode 0 = argmax),
integrated xy transformed from the anchor ego frame to the window frame (rotation by the
anchor yaw, translation to the anchor position), then `compute_metrics` (oracle minADE/minFDE
over K = 6 at 1.0 / 3.0 / 4.0 / 5.0 / 6.4 s, best mode chosen once by full-horizon ADE;
`ade1`/`fde1` score the argmax mode). Outputs: `<out>.json` in the `bench.py` summary schema
(`model, dataset, K, n_ok, n_skip, elapsed_s, oracle_selection, manifest, metrics, skipped`
plus a `config` block), `<out>.jsonl` ledger, `preds_<out>/predictions.jsonl`
(`uuid, window_idx, K, T, modes_xy` float16).

Speed source (the BADAS ladder):

| `--speed-source` | harness row | rule |
|---|---|---|
| `head` | camera v0 (`badas_f2_camv0`) | the speed head, no sensor |
| `sensor` | sensor v0 (`badas_f2`) | finite difference of the last two GT present poses at 10 Hz |
| `fewshot` | few-shot v0 (`BADAS_FEWSHOT_N=10`) | the speed head times one constant k per set, fitted on calibration windows that are not scored: windows are consumed in manifest order until 10 usable pairs (p > 0.1, g > 1 m/s) are collected; the fit is described below |

`--past-pose` feeds the 20 x 7 ego history (the "video + ego history" row).

#### Few-shot calibration (every task)

One rule for the trajectory, speed and ego-pose tasks. The estimator and the way a factor enters the predictions are
described once, in [INFERENCE.md](INFERENCE.md#the-source-profile-preprocess-calibrate-predict), "The source profile"
(`badas3/calibration.py`: `gated_ratio_k`, rule `gated-ratio`, version 2); this section is the benchmark's protocol
around it (`badas3/eval/tasks/__init__.py`: `calibrate_fewshot`, `fewshot_factor`). The calibration windows are the
first N = 10 usable windows (segments on the 15 s task) in id order (`--fewshot-n`); a pair (pred_i, true_i) is usable
when pred > 0.1 m/s and true > 1.0 m/s. The speed task is the exception: it sets aside exactly the first 10 windows and
fits the usable ones among them (8 pairs on nuscenes and on nvidia-native). The benchmark fits what the calibration
windows give; fewer than 2 usable pairs: k = 1. The minimum of 10 usable pairs (`badas3.calibration.MIN_PAIRS`) applies
to `python -m badas3.eval profile fit` and the deployment helpers (`speed_factor_from_examples`,
`calibrate_model_speed`), not to the benchmark cells.

Two statements about what the numbers mean:

1. The gate and the factor are computed from the calibration windows only, and those windows are never scored: a
   few-shot cell is the metric on the remaining windows of the set.
2. The rule (ratio of sums, the gate at two standard errors, the pseudo-observation, distance pairs for the pose rows)
   was selected using the benchmark sets themselves: that is model selection on the reported sets. It was then frozen
   and checked once on four ego-pose cells that took no part in the selection (criterion written down beforehand: not
   worse than zero-shot by more than 2 %). Median ATE without alignment, m, on the same scored windows:

   | held-out cell | n | zero-shot | frozen rule (k_hat, se) | result | with the 5 % minimum effect |
   |---|---:|---:|---|---|---|
   | kitti, 2 s | 102 | 3.059 | 0.538 (1.491, 0.041) | pass | 0.538 (unchanged) |
   | nvidia-native, 2 s | 187 | 0.312 | 0.367 (1.062, 0.012) | fail, +17.5 % | 0.367 (unchanged: still applied) |
   | nvidia-native, 15 s stitched | 90 | 2.361 | 2.504 (1.046, 0.014) | fail, +6.1 % | zero-shot (gate closed) |
   | nvidia-native, 15 s chained | 90 | 2.656 | 2.582 (1.052, 0.015) | pass, -2.8 % | 2.582 (unchanged: still applied, k_hat 1.052 is beyond 5 %) |

   The check is mixed: two of four cells pass. The cause on the nvidia-native camera is a real offset of about 3.5 %,
   which ten windows cannot resolve (k_hat between 1.00 and 1.07 over random draws). The minimum effect of 5 %
   (`MIN_EFFECT`) was added after this check and because of it, so the last column is not an independent result. What
   the evidence supports: ten labelled windows correct a gross scale error (kitti, waymo, av2: 40 to 80 % lower error);
   on a camera inside the training range the zero-shot row is the one to use.

A row takes its factor from exactly one place (`fewshot_factor`): the fit of the protocol above (the default),
`--profile P.json` (the saved profile's factor for the task) or `--speed-factor K` (a number); with the last two nothing
is fitted and no window is set aside. Each builds the same `SourceProfile` a saved file holds, and every result records
it whole (`profile`). The pairs of the fit measure what the row is scored on:

| task | pred_i | true_i |
|---|---|---|
| `trajectory`, `speed` | the speed head at the anchor | the sensor speed at the anchor |
| `ego_pose_2s`, `ego_pose_long` (stitcher and chain) | the distance per second of the row's own zero-shot track (k = 1) on the calibration window or segment: the true path over the similarity-fit scale of that track (the `scale` of the row's ledger), over the duration | the true path over the duration (`v_mean`) |
| `kitti_full` | no fit: the few-shot rows need `--speed-factor` or `--profile` | |

On the ego-pose rows the calibration runs the row's own predictor once more on the calibration windows (2 s: the pose
head; 15 s: the stitcher or the chain, with `--lens-match` applied), so a row is calibrated on the scale of the track
that is scored, not on a speed read at one frame.

Every few-shot result records the factor it applied, in `_run` (trajectory: `config`) and, on the speed task, in
the few-shot cell: `"fewshot": {"rule", "rule_version", "k", "k_hat", "se", "n", "gate_closed", "min_effect", "pairs",
"windows"}` (`pairs`: `speed` or `distance`; `windows`: the ids of the usable calibration windows;
`{"rule": "fixed", "k"}` under `--speed-factor`), and `"profile"`: the source profile of the run (camera, presentation,
and this factor under its output name), loadable with `SourceProfile.from_dict`.

**Which ranking is scored.** Mode 0 (the `ade1`/`fde1` mode) is the argmax of
`BADAS3Output.trajectory_logits`, which from 3.1.0 is the K-way selector's ranking over the six
candidates as integrated with the chosen speed source; the selector runs through
`BADAS3Model.rank_modes`, the same call deployment makes. When the model ships a selector, the
head's own classifier (`trajectory_base_logits`) is scored beside it from the same forward pass:
`ade1_base_*` / `fde1_base_*` per window and `base_pick_differs`, so the selector's cost is read
against its own same-run control. A model directory without a `trajectory.selector` block ranks
with the head's classifier, which is how every 3.0.0 golden row was produced. Oracle minADE/minFDE
do not depend on the ranking and are identical either way. The summary now averages the top-1
keys too (`bench.py` and the 3.0.0 summaries kept only the oracle keys).

### Ego pose, 2 s (`--task ego_pose_2s`)

Port of `ego_bench/run.py` + `adapters/badas.py`. The pose head's 20-pose track (x forward,
y left) is interpolated at the 16 true frame times; ATE (RMS), mean and endpoint error under
`none` / `se3` / `sim3` alignment (Umeyama); median / mean / p90 over windows. Result JSON:
`{"<set>/<method>": {n, sec_per_window, metric, ate_none, ate_se3, ate_sim3, final_none, scale, rows}}`
with methods `badas:camera` / `badas:oracle` / `badas:fewshot`. The oracle speed is the GT
displacement over the REAL gap between the last two frames. Sources: V3 sets (`--source v3`),
full clips (`--source clips`, 2 windows per clip at 2.0 s and dur - 2.2 s), KITTI
(`--source kitti`, the published 112). The per-window ATE is an RMS on every set.

### Ego pose, 15 s (`--task ego_pose_long`)

One window of 15 s per clip (`ClipWindows(seq_s=15)`). `--assembly stitcher` (default):
end-anchored 2 s windows every 4 frames (0.5 s) plus the last frame, `TrajectoryAssembler`
semantics through `assemble_trajectory` (causal context of 8 windows, inverse-variance fusion,
standstill gate), the assembled track re-expressed in its final pose (methods
`badas:stitcher[_oracle|_fewshot]`). `--assembly chain`: a window at every frame chained by
rigid alignment of the 1.875 s overlap (`badas:camera` etc. on the long arm). Few-shot
calibrates on the first 10 usable segments ("Few-shot calibration" above: under gated-ratio on the distance of the
row's own zero-shot assembly, stitched or chained, against the true distance).

### Speed v0 (`--task speed`)

Port of `speed_v0_bench.py` + `score_speed_v0.py` (`badas3/eval/tasks/speed.py`, `metrics.speed_v0_*`). On exactly the
2 s ego-pose windows of a set, v0 = the speed at the anchor: GT `|gt_xy[-1] - gt_xy[-2]| / (t[-1] - t[-2])`. One head pass
per window gives `badas:speed_head` (zero-shot, every window) and `badas:speed_fewshot` (k fitted on the usable pairs among exactly the FIRST 10 windows, scored on
windows 10+; the trajectory and ego-pose few-shot instead consume windows until 10 usable pairs). Metrics: MAE, median AE, RMSE, bias, Pearson r over all windows;
median relative error, scale bias and the within-10 / 20 % shares over moving windows (gt > 1 m/s); every row also on
the few-shot windows (`on_fewshot_windows`).

The metric VO baselines (XVO, ZeroVO, OpenVO, UniDepth+PnP) are not re-run: `python -m badas3.eval score --task speed`
re-scores our published per-window v0 predictions (`key, v0_pred, v0_pred_3`) against the GT of the locally prepared
windows. The ego-pose baselines kept per-window errors, not trajectories, so `score --task ego_pose` re-aggregates the
published per-window errors.

### KITTI full drives (`--task kitti_full`)

Frames replicate-padded to 16:9 before the squash (`KITTI_PAD=1`, the golden recipe; `--no-kitti-pad` disables), poses
at every native frame written as `<seq>.txt` in the devkit 3x4 format, then the devkit port: t_rel percent, r_rel
deg/100 m over 100..800 m segments at a 10-frame step, unaligned ATE; the published rows are means over drives 01-10.
Three assemblies (`--assembly`), the six published BADAS rows:

| assembly | port of | rows |
|---|---|---|
| `rate_fusion` | `kitti_fast_eval.py` (and its `_k`, `_sensor` variants): windows every 10 frames, the stitcher's rates over 8 windows of context on float16-cached tokens, per-frame fusion of v kappa + dr by inverse variance, K on the fused speed, stop mask below 0.5 m/s | `badas:stitcher`, `_oracle`, `_fewshot` (the published rows) |
| `stitcher` | the package's `assemble_trajectory` over windows every 10 frames, handedness pinned on the first 300 frames | the deployed assembler on the same drives (not a published row) |
| `chain` | `kitti_bench.py`: anchors every 10 frames chained by the window's own path tangents and displacement, frames between anchors from the newest window; yaw and lateral signs pinned on the first 300 frames | `badas:camera`, `badas:oracle` |
| `fusion` | `kitti_chain2.py` + `c2_run.py`: windows every 5 frames, per-step (v, w) from each window's track, median vote per global step, one kappa-preserving rollout (v' = k v, w' = k w) | `badas:fewshot` ("C2 calibrated") |

The few-shot rows use ONE fixed factor for the benchmark, `--speed-factor 1.077`: the value the reference harness
obtained once from the first ten windows of drive 00 (a drive that is not scored) and used as a constant from then on.
Nothing is fitted on whole drives; `--speed-source fewshot` needs `--speed-factor` or a `--profile` with a `track` factor. `python -m badas3.eval kitti-score` scores any directory of pose files.

### Euro NCAP crash avoidance (`--task ncap`)

The two BADAS rows of the NCAP bench (`badas3/eval/tasks/ncap.py`). The renders are ours (Vector's OpenSCENARIO NCAP
scenarios, MPL-2.0, expanded into twins and rendered by us in CARLA; `NOTICE`), so the adapter `datasets.ncap` reads them
from our HF dataset `nexar-ai/badas3-bench-ncap-crash-avoidance` at the pinned commit, checks every file against
`ids/ncap.sources.tsv` and lays the set out for the task; `benchmarks/ncap/rerender/` regenerates the frames from the
scenario catalogue (level 3):

```bash
python -m badas3.eval fetch   ncap --raw RAW --set ncap                 # ~21 GB of rig tars, the stage, the scorer inputs
python -m badas3.eval prepare ncap --raw RAW --out OUT --set ncap       # OUT/ncap/{stage,clips/<rig>,results,predictions,scenarios}
python -m badas3.eval run --task ncap --root OUT/ncap --row badas3_3_2_0 --out <dir> \
    --revision 3.10.0 --cb-python <scoring venv>/bin/python
```

`--root` may also be a snapshot of the dataset repo itself, from which the stage and the clips are extracted into
`--work` (what `benchmarks/ncap/redump/run.sh` does).

`--row` is `badas3_3_2_0` (dashcam 75 deg) or `badas3_3_2_0_3cam150` (150 deg). There is no `--set`; `--model`
defaults to `nexar-ai/badas-3.0` (the released name of `empiricearth/badas-3.0`) and `--dtype` to bf16. Two stages, both by default (`--stages dump,score`):

* **dump**: one forward per commit-step window of the shipped stage (12,892 per rig) on the shipped clips. The
  backbone runs under bf16 autocast with fp32 heads, the speed is the sensor speed from the poses, the GT ego history is
  the head's past-pose input, and the plan is the argmax of the K-way selector, written in the anchor frame and moved
  to the window-start frame. `<dir>/preds.parquet` has `uuid, window_idx, model (<row>_argmax), goal_conditioned,
  pred_xy, commit_time`, the schema of the shipped `predictions/<row>/preds.parquet`; `<dir>/modes.parquet` keeps each
  window's K logits, pick, speed and risk. The stage (`scenarios/stage.tar`) and the clips (`data/*.tar`) are
  extracted from the snapshot into `--work` (default `<dir>/work`) when absent, or taken from `--stage` and
  `--clips`. `--manifest` and `--windows` swap the dump manifest and the commit times, which the re-render audit uses
  for its fresh frames. `--limit N` is a smoke run that the score stage refuses.
* **score**: the scorer and protocol scorer on the dump, giving `<dir>/score/` with `ledger.jsonl`, `pairs.csv`,
  `summary.csv` and the protocol tables, in the schemas of the shipped `results/<row>/score/`.

The scorer is the pinned upstream scorer code vendored under `benchmarks/ncap/harness/upstream/` (vendored,
not packaged). It is checked against its `MANIFEST.json` before it runs, and it runs as scripts under `--cb-python`
(numpy, pandas, scipy and shapely, which the model environment need not have; default: the current interpreter).
`--scorer DIR` names another `upstream/` directory. From a pip install without a checkout the task stops with a
message saying so, before the model loads.

`benchmarks/ncap/redump/run.sh` calls this task for its dump and score stages and compares the result with the shipped
ledgers and the envelope of earlier redumps. The plans are recomputed, so they match the shipped ones to numerics,
not bytes; `tests/test_eval.py` checks the dump against a recorded window.

### DCA-Bench (`--task dca`)

The two BADAS rows of DCA-Bench (100 real dashcam collisions, each cut where a full brake still avoids the crash;
`badas3/eval/tasks/dca.py`). The clips are Kaggle test positives of the Nexar Collision Prediction dataset; the adapter
`datasets.dca` downloads them from the official source (`nexar-ai/nexar_collision_prediction`, gated, auto-approved),
checks them against `ids/dca.kaggle.tsv`, and cuts the model's 16 input frames per clip: the Kaggle frames named there,
undistorted with the clip's own camera (both Nexar's, published in the same file). The reconstructions, roster and
thresholds come from `nexar-ai/badas3-bench-dca` (Nexar annotations):

```bash
python -m badas3.eval fetch   dca --raw RAW --set dca
python -m badas3.eval prepare dca --raw RAW --out OUT --set dca [--reference <mirror>/final100_2026-10-08_clean/videos]
python -m badas3.eval run --task dca --root OUT/dca --out <dir> \
    --revision 3.10.0 --cb-python <scoring venv>/bin/python
```

DCA = the public clips + our metadata layer: the published rows (56 and 32 of 100, `benchmarks/dca/public/`) come from
this path. The mirror's own clips (`--root <snapshot>`, the internal recordings the golden's 54 and 32 were made on) are
operator-only. The Kaggle videos and those internal clips are two encodes of the same recordings, so the prepared frames match the geometry and the instant of the frames the dump read, not their bytes;
`prepare_report.json` gives each clip's frame-array sha256 against `ids/dca.frames.sha256` (gated: the blend and the
undistortion remap run in float64 NumPy, so the frames are identical across OpenCV builds; `cv2.remap` was not) and,
with `--reference`, the PSNR against the hosted frames. `--root` may also be a snapshot of the mirror (`final100_*/videos`), which is what
`benchmarks/dca/redump/run.sh` runs.

Twins (`benchmarks/dca/twins/README.md`): each incident paired with a window of normal driving cut from the same Kaggle
clip before the hazard is visible, so that a planner that always brakes fails. The set `dca_twins` (89 windows,
`ids/dca_twins.kaggle.tsv`, frames pinned in `ids/dca_twins.frames.sha256`) is dumped with `--stages dump`, and
`benchmarks/dca/twins/score_pairs.py` scores every row on its incidents and twins:

```bash
python -m badas3.eval prepare dca --raw RAW --out OUT --set dca_twins
python -m badas3.eval run --task dca --root OUT/dca_twins --out <twins dir> --revision 3.10.0 --stages dump
<scoring venv>/bin/python benchmarks/dca/twins/score_pairs.py --hf <snapshot> \
    --badas-incidents <dir>/plans --badas-twins <twins dir>/plans --out <pairs dir>
```

There is no `--set` and no `--row`; `--model` defaults to `nexar-ai/badas-3.0` (the released name of `empiricearth/badas-3.0`). The task always runs the predictor in
its fp16 mode (`BADAS3Runner(dtype="fp16")`: `.half()`, `preprocess_frame_gpu`, the plain forward), the precision of
the shipped plans, and ignores `--dtype`. Stages, `--stages` (default
`dump,score,row`):

* **fetch** (opt-in): the roster inputs and the shipped plans from `--hf-repo` (default `nexar-ai/badas3-bench-dca`)
  at `--hf-revision` into `--root`.
* **dump**: one forward per roster clip, `dca_bench_plans.py` of the vendored scorer through the package. The 16 frames at
  8 fps that end at the cut are chosen by time, through the reconstruction's own `image_ref` frames, and resized by
  `preprocess_frame_gpu`. `<dir>/plans/<uuid>/` gets `badas3_320.npy` (the K-way pick), `exp002.npy` (the head's own
  pick), `badas3_all6.npy` and `plan_info.json`, the layout of the shipped plans. The roster is `<root>/roster.csv`
  unless `--roster` names it. `--limit N` is a smoke run that the score and row stages refuse.
* **score**: the vendored `dca_bench_score.py` (`benchmarks/dca/harness/upstream/`, checked against its `MANIFEST.json`) on the
  plans, under `--cb-python`: `<dir>/score/{scores.csv,summary.csv,summary.json}`. `--scorer DIR` names another
  `upstream/`.
* **row**: `<dir>/row.json`, the two BADAS rows' pass counts (published, public clips: K-way pick 56, head's own pick 32 of 100; internal clips: 54 and 32).

`benchmarks/dca/redump/run.sh` calls this task and compares the plans, the picks and the verdicts with the shipped ones.

Both tasks find, check and run their vendored scorers through one wrapper, `badas3/eval/scorers.py`.

### Precision

`--dtype fp32` (default) or `--dtype bf16`: backbone under bf16 autocast, heads and
integration in fp32, which is how every golden BADAS row was produced. On the first 8 nuScenes
windows the fp32 top mode is within 0.375 m of the bf16 golden predictions (tested at 0.7 m).

## 5. Rebuilding everything

```bash
ROOT=~/badas3_bench_rebuild

# the window sets: one adapter per upstream dataset, from the official source, exactly the published ids
python -m badas3.eval datasets                                   # every adapter, its sets, source, access and licence
python -m badas3.eval fetch   av2 --raw $RAW/av2 --set av2-sensor           # anonymous S3
python -m badas3.eval prepare av2 --raw $RAW/av2 --set av2-sensor --out $ROOT --ffmpeg <pinned ffmpeg>
python -m badas3.eval fetch   nuscenes   --raw $RAW/nuscenes --set nuscenes  # nuscenes.org account
python -m badas3.eval fetch   waymo      --raw $RAW/waymo --set waymo --opt gcloud=<pinned gcloud>   # Waymo licence
HF_TOKEN=... python -m badas3.eval fetch physicalai --raw $RAW/pai --set gold-eval-644                # gated HF dataset
python -m badas3.eval prepare physicalai --raw $RAW/pai --set gold-eval-644.4cam --out $ROOT          # poses only

# the ego-pose sources (SEQUENCE sets: native-rate video + GT track)
python -m badas3.eval fetch   av2 --raw $RAW/av2long --set av2-long                     # 148 Sensor val logs, about 13 GB
python -m badas3.eval prepare av2 --raw $RAW/av2long --set av2-long --out $ROOT --ffmpeg <pinned ffmpeg>
python -m badas3.eval fetch   kitti --raw $RAW/kitti --set kitti-full                    # PNGs by range requests, about 22 GB
python -m badas3.eval prepare kitti --raw $RAW/kitti --set kitti-full --out $ROOT --ffmpeg <pinned ffmpeg>   # kitti: the 6 window drives
python -m badas3.eval prepare physicalai --raw $RAW/pai --set nvidia-native --out $ROOT --ffmpeg <pinned ffmpeg>
python -m badas3.eval fetch   waymo --raw $RAW/waymo --set waymo-long --opt gcloud=<pinned gcloud>
```

`--limit N` builds the first N source units (scenes, logs, segments, clips) for a smoke run
and records it in `build_state.json`. Stages are resumable: existing clips and index caches
are skipped. `--stages` runs a subset (`fetch,index,plan,cut`).

## 6. What is internal

* **Nexar videos and trajectories.** `nexar_manual_gt` comes from the VRU-GT incident store
  (per incident `ego_trajectory.csv` at 30 Hz GPS + the dashcam video); `nexar_3d_recon` and
  `nexar-long` from the `nexar_reconstructions` S3 bucket (`undistorted/video.mp4`,
  `undistorted/sparse_enu/metadata_interp.csv`, AWS profile with bucket access,
  internal). The lead-stratified `eval_selection.parquet`
  and the shipped manifests (`build_manifest_v2.py`) are the protocol's source of truth. The
  `nexar` builder consumes fetched files only.
* **Waymo mirror.** The reference cut read a Nexar S3 mirror of Waymo v2; the builder reads the
  public bucket (licence + gcloud auth) or a local copy.
* **Cluster paths.** `DATASETS.md`, `PHYSICALAI_EVAL.md` and the multi-camera builders reference
  paths on Nexar's internal cluster; none of it is needed to rebuild the single-camera sets.

## 7. Reproducing a golden cell

```bash
# BADAS-3.0 video, camera v0 on nuscenes (future_trajectory/golden.json)
python -m badas3.eval run --model empiricearth/badas-3.0 --set nuscenes --root $ROOT \
    --task trajectory --speed-source head --dtype bf16 --out results/camv0_nuscenes.json
# BADAS-3.0, camera speed on av2-long (ego_pose_full_video/golden.json)
python -m badas3.eval run --model empiricearth/badas-3.0 --set av2-long --root $ROOT/long --source clips \
    --clip-glob "~/ego_bench/av2_long/*.mp4" --task ego_pose_long --speed-source head --dtype bf16 \
    --out results/stitcher_av2_long.json
python -m badas3.eval golden --results results/ --benchmark future_trajectory --out golden.json
```

`golden.py` follows `scripts/build_benchmarks_folder.py`: a trajectory cell holds `family,
n_ok, n_windows, coverage, partial, manifest, source_file, run_utc, metrics`; an ego-pose
cell holds `display, n_windows_scored, n_windows, coverage, partial, source_file, source_key,
metrics{none, se3, sim3}, sim3_scale`. Cells with fewer than 20 windows are dropped as smoke
files; coverage below 95 percent is flagged `partial`. Newer files win. Built-in dataset
tables carry the window counts; `--datasets table.json` overrides them. Running `golden` on
`results_local/` reproduces the shipped camera-v0 nuScenes cell exactly (tested).

Deviations from the harness worth knowing when comparing numbers:

* **BADAS 2 s ego-pose cells are reproduced to about 2 % per window, not exactly (checked 2026-10-30).** Everything
  the cells depend on was checked equal: the weights (every encoder, pose-head and speed-head tensor of the package is
  bit-identical to the exp003 backbone and exp002 heads the ego harness loaded; only the NWM predictor, unused at
  inference, is not shipped), the windows (decoded clip pixels and poses equal to the ones the harness read), the
  ground truth (per-window `path_m` and `v_mean` equal), and the computation (on the same windows the ego harness's own
  pipeline, badas_autonomy's backbone + PoseHead + V0Head under bf16 autocast, and `python -m badas3.eval run` give
  bit-identical tokens, speeds and tracks, in the harness's own environment and in the K-way one; our runs are
  deterministic). The published rows (`results_fixed_badas.json`, 2026-08-28 17:46) are not reproduced by either
  pipeline today: per-window ATE differs by a median 1.4 to 2.6 % (max 0.30 m), and the same harness's run seven hours
  earlier (`results_academic.json`) differs from the published one by a median 1.4 % too. The cause is outside the
  code (most likely GPU kernel selection on the machine and driver of the day); the published numbers are kept, not
  re-baselined. The speed v0 MAE and RMSE (same windows, speed head only) reproduce to 0.1 to 0.6 %. Their order statistics do
  not: joined window by window with our published predictions, a clean run of 2026-10-30 (av2-sensor, K-way
  environment) moved each window's v0 by a median 0.33 %, p95 3.4 %, max 6.5 % (0.018, 0.081 and 0.29 m/s), with a
  signed mean of +0.002 m/s, so MAE agrees by cancellation (1.1884 against 1.1877) while 2 to 6 windows cross the median
  error and the median moves by the gap between neighbouring order statistics (1.0796 against 1.0896, -0.9 %; with the
  ten-window calibration 0.3943 against 0.3803, +3.7 %, where the two middle errors are 0.022 m/s apart). `reproduce`
  therefore reports the speed medians and within-x % shares KNOWN-ND with their delta and gates MAE and RMSE.
* **15 s cells are reproduced per segment to about 1 to 3 %, not exactly (checked 2026-10-30).** Joined segment by
  segment with the published per-segment errors (`results/predictions/ego/ego_pose_full_video`), a rerun differs on
  almost every segment of every set: a broad drift, not a few outliers or a handedness near-tie. Each cell is a median
  over segments, and the medians move with it:

  | set | segments exact | per-segment change, median per row | p95 | max | segments over 1 % per row | cell medians |
  |---|---|---|---|---|---|---|
  | nvidia-native (100) | 0 | 0.4 to 1.8 % | 1.4 to 7.7 % | 2 to 13 % | 12 to 65 | -1.2 to +3.9 %, 8 of 18 outside 0.6 % |
  | waymo-long (100) | 0 to 2 | 0.1 to 1.3 % | 1.0 to 14 % | 3 to 19 % | 5 to 60 | -0.6 to +1.4 %, 6 of 18 outside 0.6 % |
  | av2-long (148) | 0 | 1.1 to 4.0 % | 3.9 to 16 % | 8 to 58 % | 81 to 122 | -2.4 to +3.1 %, 9 of 18 outside 0.6 % |

  (88, 87 and 135 segments for the few-shot rows.) The published files (`results_native/badas_*_long.json`) are the
  same harness and environment's runs of 2026-09-08 (nvidia-native 06:56 to 09:49, av2-long 07:07 to 10:00, waymo-long
  18:46 to 19:08; the non-deterministic 2 s nvidia-native ones at 11:10). Our rerun is deterministic: the nvidia-native
  stitcher row run twice on the same GPU gives identical per-segment rows (100 of 100), and two independent av2-long
  reruns (different clones, same pinned environment) give the same cells. The 15 s BADAS rows are therefore KNOWN-ND,
  like the 2 s ones. A KNOWN-ND ego-pose median (2 s or 15 s) still FAILs beyond 10 % of the published value: the
  largest legitimate move measured is 5.8 % (2 s) and 3.9 % (15 s), and a gross error is far outside it (the pre-fix
  `_pose.npz` reading gave waymo-long 28.69 vs 16.52 and 19.02 vs 2.93).
* **KITTI full drives (checked 2026-10-30, drives 01-10, released weights).** The rate-fusion rows reproduce the published
  stitcher rows to 0.04 t_rel and 2 to 3 % ATE (11.74 / 137.9 vs 11.7 / 135; sensor 9.74 / 131.2 vs 9.7 / 128; K = 1.077
  10.44 / 137.7 vs 10.4 / 135), the chained rows to 0.1 t_rel (15.96 / 334.8 vs 15.83 / 331.2; sensor 23.89 / 347.7 vs
  23.77 / 347.1), the drive-00 calibration gives k = 1.0744 (published 1.077). The C2 fusion row matches the published
  per-drive values on nine drives (within 0.2 t_rel except drive 07, 35.6 vs 37.7) but not on drive 02: the handedness
  is pinned by the smaller mean position error of the two mirror images, and on drive 02 the two are within 1 % (378 vs
  381 m), so a tiny numeric difference picks the other mirror (t_rel 78.4 vs 11.1); the published mean, 12.72, is
  reproduced as 19.27 for that reason alone.
  `python -m badas3.eval reproduce kitti_full --level rerun` runs the six rows against results/kitti_full.json (the
  golden's KITTI protocol block, means only). There is no measured run-to-run spread for these rows, so they are shown
  REPORTED with their absolute and relative delta, not PASS / FAIL, and a drive whose two mirror images are within 1 % is
  listed as TIE. There is no rescore level: no per-drive predictions were saved.
* **KITTI 2 s cell statistic.** An earlier `kitti_windows_bench.py` run stored the per-window MEAN displacement under
  `ate_*` (its files are kept as `*.meanbug.bak.json`); the published KITTI cells are RMS, as every other set
  (checked 2026-10-29: the per-window rows of the published file are RMS, and the default reproduces the cells).
  `--ego-stat mean` gives the old variant.
* **`_pose.npz` ground truth (waymo-long, nexar-long).** The writers store `gt` as (forward, right, up) metres from
  the first pose. Until 2026-09-08 the harness read column 2 as the yaw and kept the right-handed y, which rotates the
  GT track by the altitude and mirrors it; the published waymo-long and nexar-long cells are the 2026-09-08 reruns with
  the corrected reading ((forward, right) -> (forward, left), yaw = heading of a 1 s chord, held below 0.5 m/s), and the
  pre-fix runs are kept beside them as `*.npzbug.bak.json`. `ClipWindows` reads the files the corrected way only
  (bit-identical to the harness on all 168 waymo-long and nexar-long files, checked 2026-10-30). With the pre-fix
  reading a waymo-long rerun reproduces the `npzbug.bak` medians instead (sensor-speed chain none 19.02 vs 19.00 m,
  published 2.93 m). The av2-long and nvidia-native cells (parquet GT) are unaffected.
* **Trajectory summaries** carry an extra `config` block; ego-pose results an extra `_run` key.
  Both are ignored by the golden builder rules.
* **Extra manifest columns** (`anchor_s`, `scene`, `clip_frames`, protocol columns) are
  preserved; the five base columns come first.

## 8. Out of scope: multi-camera cuts for the baselines

The baseline rows of the trajectory benchmark read other cuts of the same windows, built on
the internal cluster from `physicalai/multicam` (4 + 2 real cameras) and from the Cosmos-generated Nexar
multiview rings. They are not part of `badas3.eval`; their reference scripts are:

| cut | consumers | internal script (not published) |
|---|---|---|
| `4cam/gold-eval-644` (t0 = 5.1 s, PNG, 4 frames per camera at t0 - 0.3 .. 0) | Alpamayo R1 / 1.5, A2S | `build_gold644_pai_4cam.py`, `build_gold644_batched.py` |
| `4cam` and `6cam` chunk99-eval-100 | same | `build_chunk99_multicam.py` |
| `native` re-cuts at Qwen-Drive's grid (t0 - 1.5 .. 0 s at 2 Hz, 3 views) | Qwen-Drive sft / rl | `recut_15s.py` (PhysicalAI), `recut_native_nusc.py`, `recut_native_av2.py`, `recut_native_waymo.py`, `recut_nexar.py`, `recut_nexar_gold.py` |
| `gold-eval-644-t51` (published 5.1 s anchor) | published-number comparison | `recut_gold644_t51.py`, `recut_gold644_t51_v3clips.py` |
| Nexar Cosmos rings (57 frames at 30 fps ending at t0, 1024x576, 7 synthetic views) | all multi-camera baselines on Nexar | `prepare_clip.py`, `prepare_full.py`, `run_egomotion.py` |

Two anchoring facts recorded in those scripts matter for anyone re-cutting: the uuid
timestamp is t0 for nuScenes but the window START for AV2 (t0 = uuid + 1.9 s), and the Waymo
uuid is `<log>:<frame_index>` with t0 = front_ts[idx] + 1.9 s.
