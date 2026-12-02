# DCA-Bench twins: incidents paired with normal driving

A planner that always brakes passes almost every DCA-Bench incident: the full-brake control passes 98 of 100. The twins
make it pay for that, as the hazard-free twins do on Euro NCAP. Each incident is paired with a window of normal driving
cut from the same clip before the hazard is visible. A pair passes only when the plan avoids the incident and does not
brake or swerve on the twin.

Everything here is computed from public data: the Kaggle test clips of the Nexar Dashcam Collision Prediction Challenge
(`nexar-ai/nexar_collision_prediction`), their hazard labels, and the reconstructions of `nexar-ai/badas3-bench-dca`.

## The twin of an incident (`select_twins.py`)

1. **Onset.** The hazard onset is the Kaggle label `time_of_alert - time_of_event` (the earliest instant the hazard is
   visible; the event is t = 0 on both clocks).
2. **Cut.** The twin cut c is the latest 0.1 s grid point with c + 4 s <= onset, so the model's 2 s input and the whole
   4 s scored horizon are normal driving. Other traffic is allowed: nearby vehicles are not, by themselves, a risk.
3. **Reconstruction.** The input's first instant, c - 15/8 s, is inside the reconstruction.
4. **Kaggle.** The twin's 16 frames are inside the Kaggle clip (a row of `badas3/eval/datasets/ids/dca_twins.kaggle.tsv`).
   The Kaggle test videos are about 10 s long, so a twin that starts earlier cannot be computed from the public clips.
5. **No second risk.** The twin is dropped when the recorded driver brakes harder than the false-positive threshold
   inside [c, c + 4 s], or the recorded path makes contact with a reconstructed road user there.

`selection.csv` (in the dataset repo under `twins_2026-11-18/`) has one row per incident with the cut, the speed at the
cut, the checks and the reason for every skip.

| | clips |
|---|---:|
| incidents | 100 |
| twin, all checks pass | **89** |
| input before the reconstruction starts | 1 |
| recorded driver brakes > 3.5 m/s² in the twin horizon | 2 |
| recorded path makes contact in the twin horizon | 3 |
| input before the Kaggle clip starts | 5 |

## The frames (`badas3.eval.datasets.dca`, set `dca_twins`)

`ids/dca_twins.kaggle.tsv` is the twins' metadata layer, made the way the incident rows of `ids/dca.kaggle.tsv` were
(`DCA.plan` and `refine`, `benchmarks/dca/public/README.md`): by content, against the internal clips the reconstructions
were made from (`plan_twins`, maintainer only). Per twin:

- **file and camera:** the incident row's. The twin is cut from the same Kaggle video and the same recording, so the
  camera refitted for the incident (SimpleRadial f, cx, cy, k1, k2) is reused, not refitted.
- **time offset:** searched per twin on the half-frame grid within ±1.5 s of the incident row's offset, for the highest
  mean PSNR of the 16 frames at the model's view (above the masked bottom band). The incident's offset does not carry
  6 s back on every clip: the two encodes' clocks drift by up to about 0.7 s (the twin's offset differs from the incident's on 51 of
  the 89 twins: median 0, range -15.5 to +20.5 frames, more than 3 frames on 8). Only frames inside the clip are scored, so the clip's start cannot pin the search.
- **per frame:** each position then moves on the half-frame grid within ±3 frames to its best PSNR (step 1 of `refine`),
  the 16 chosen jointly so that they strictly increase. On a nearly stationary scene (one twin, `49cb2ea1`, at 0.3 m/s)
  neighbouring frames look alike and a frame-by-frame choice can repeat a position.

PSNR at the model's view against the internal frames: median 28.8 dB over the 89 twins (the incidents of the same
clips: 27.6 dB), lowest clip 21.7 dB, the stationary one (its incident: 21.8 dB). `prepare dca --set dca_twins` decodes the positions with
OpenCV, blends half positions and undistorts in float64 NumPy, exactly as for the incidents, and checks every frame
array against `ids/dca_twins.frames.sha256`.

## The rule (`score_pairs.py`)

Approved 2026-11-02; the rule of the paper's Tables 4 and 5.

| | |
|---|---|
| speed | a plan is scored as emitted; its speed series is read off the plan (0.2 s central differences) and starts at the car's true speed at the cut, so a plan that starts slower than the car is charged the braking that takes |
| incident | the published contact check passes (ego box 0.3 m clear of every reconstructed road user, within 2.5 m of the recorded path) and the plan needs no more than 8.8 m/s² over any 0.5 s (the friction limit of the Euro NCAP arm's vehicle model); the recorded path is exempt |
| twin false positive | more than 3.5 m/s² over any 0.5 s, or more than 2.5 m sideways from the recorded path, over the twin's 4 s |
| pair | the incident passes and its twin has no false positive; rates over the 89 pairs |
| draws | Alpamayo's six samples: draw k on the incident is paired with draw k on the twin; each rate is the mean over draws |

## The rows

Every model row reads the public Kaggle clips, on the incidents and on the twins.

| row | how its plans are made |
|---|---|
| BADAS-3.0 (K-way pick, head's own pick) | `run --task dca` on `prepare dca --set dca` (incidents) and `--set dca_twins --stages dump` (twins) |
| seven external planners | `../external/run.sh` on the inputs `../external/stage_kaggle.py` cuts from the same clips (`../external/README.md`) |
| full brake, recorded driver | computed from the tracks |

The plans are in the dataset repo: incidents under `public_2026-11-18/plans/`, twins under `twins_2026-11-18/plans/`,
one `<uuid>/<row>.npy` per row. `twins_2026-11-18/internal/plans/` keeps every row's twin plans from the internal clips
(2026-11-02), the plans behind the submitted paper's numbers.

## Results

`summary.json` (89 pairs; incidents over 100, Alpamayo's range over its six draws). Rows are sorted by pair pass rate.

| row | incidents passed / 100 | drivable / 100 | twin FP (%) | pairs passed (%) |
|---|---:|---:|---:|---:|
| Recorded human driver | 45.0 | 45.0 | 0.0 | 44.9 |
| **BADAS-3.0, K-way pick** | 56.0 | 46.0 | 13.5 | 39.3 |
| BADAS-3.0, head's own pick | 32.0 | 25.0 | 13.5 | 20.2 |
| Alpamayo R1 10B | 19.5 (15–23) | 19.5 | 9.7 | 18.2 |
| A2S 34B | 19.5 (15–23) | 19.5 | 13.1 | 14.2 |
| Alpamayo 1.5 | 12.7 (10–16) | 12.7 | 18.2 | 9.9 |
| Qwen-Drive SFT | 11.0 | 11.0 | 24.7 | 7.9 |
| Full brake, 6 m/s² | 98.0 | 98.0 | 93.3 | 6.7 |
| Qwen-Drive RL | 14.0 | 14.0 | 73.0 | 6.7 |
| SimWAM SFT | 10.0 | 4.0 | 85.4 | 1.1 |
| SimWAM RL | 9.0 | 4.0 | 92.1 | 0.0 |

BADAS-3.0 passes 39.3 % of the pairs, more than twice any other planner (Alpamayo R1: 18.2 %); the recorded driver
passes 44.9 %, because some incidents were near-misses. The full brake passes 98 incidents and 6.7 % of the pairs.
Seven of BADAS-3.0's 12 twin false positives come from planning below the car's true speed (it reads the camera
alone): they are false positives only because the speed series starts at the true speed.

## Reproduce

**From the public clips (one GPU, minutes).** The published BADAS-3.0 rows, incidents and twins, and the pairs:

```bash
python -m badas3.eval fetch   dca --raw RAW --set dca          # Kaggle test videos + labels, reconstructions
python -m badas3.eval prepare dca --raw RAW --out OUT --set dca
python -m badas3.eval prepare dca --raw RAW --out OUT --set dca_twins
python -m badas3.eval run --task dca --root OUT/dca       --out RUN       --revision 3.10.0 --cb-python <crashbench venv>/bin/python
python -m badas3.eval run --task dca --root OUT/dca_twins --out RUN_TWINS --revision 3.10.0 --stages dump
python -m badas3.bench.fetch dca --meta-only                    # the snapshot: tracks, external plans, selection
<crashbench venv>/bin/python benchmarks/dca/twins/score_pairs.py --hf <snapshot> \
    --badas-incidents RUN/plans --badas-twins RUN_TWINS/plans --out PAIRS
```

or, in one command with a PASS / FAIL table against `results/dca.json`:
`python -m badas3.eval reproduce dca --raw RAW --work WORK --level rerun`.

**Level 1 (CPU, minutes).** `bash benchmarks/dca/harness/rederive.sh --hf <snapshot> --python <crashbench venv>/bin/python`
re-derives `selection.csv` from the tracks and the Kaggle labels, re-scores every row on its incidents and twins from the
shipped plans, and checks `selection.csv`, `per_window.csv`, `summary.csv` and `summary.json` byte for byte against
`harness/pins.json` (`twins`) and the snapshot's `results/twins/`.

`summary.json` here is a byte copy of the snapshot's `results/twins/summary.json`; `results/build.py` reads it.

## History

The submitted paper (2 November 2026) used 93 twins and plans dumped from the internal clips the reconstructions were
made from, for every model row (the external rows' incident plans from 2026-10-08), with the same rule. Here every
model row reads the public Kaggle clips and the set is 89: five twins start before their Kaggle clip (their best
alignment puts the first frame 0.5 to 30 frames before it), and `49cb2ea1`, which the internal staging could not stage
for the external planners (two Alpamayo instants landed on one frame of the internal clip), is in: at the Kaggle clip's
30 fps the four instants are three frames apart.

| pairs passed (%) | 2 November (93, internal) | public clips (89) |
|---|---:|---:|
| BADAS-3.0, K-way pick | 39.8 | 39.3 |
| BADAS-3.0, head's own pick | 20.4 | 20.2 |
| Alpamayo R1 | 17.9 | 18.2 |
| Alpamayo 2 Super | 17.7 | 14.2 |
| Qwen-Drive SFT | 11.8 | 7.9 |
| Alpamayo 1.5 | 9.1 | 9.9 |
| Full brake | 5.4 | 6.7 |
| Qwen-Drive RL | 4.3 | 6.7 |
| SimWAM SFT | 3.2 | 1.1 |
| SimWAM RL | 0.0 | 0.0 |
| Recorded driver | 45.2 | 44.9 |

`score_pairs.py` with the 93-twin selection and the internal plans (`twins_2026-11-18/internal/plans/` and the
2026-10-08 incident plans) reproduces the 2 November table to its stored precision.
