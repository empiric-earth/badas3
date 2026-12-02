# Lens-matched presentation for the narrow-lens sets

BADAS-3 was trained on two front cameras, both 16:9 with the full frame squashed to 256x256: the Nexar dashcam (focal
length 0.60 of the frame width) and the PhysicalAI-AV front wide camera (0.48). The benchmark's Waymo, nuScenes and
Argoverse 2 cameras are narrower (0.79 to 1.15), so a plain squash shows the model a zoomed-in scene. With
`--lens-match 0.60` the builders place each native frame on a 16:9 canvas whose width makes the focal length 0.60 of it
(black bars; a centre crop where the frame is taller than the canvas) before the square resize. Nothing else changes:
windows, frame picks, poses, ground truth, model and scoring are the published ones.

The option is off by default; without it every output is byte-identical to before.

| Set | Camera | Frame | focal / width | Canvas / frame (wide x tall) |
|---|---|---|---|---|
| waymo | FRONT | 1920x1280 | 1.079 | 1.798 x 1.517 |
| nuscenes | CAM_FRONT | 1600x900 | 0.792 | 1.319 x 1.319 |
| av2-sensor | ring_front_center | 1550x2048 | 1.147 | 1.911 x 0.814 (crop) |
| av2-tbv | ring_front_center | 1550x2048 | 1.087 | 1.812 x 0.771 (crop) |

Cameras inside the training range (PhysicalAI, Nexar, KITTI with its existing 16:9 padding) are not touched. The rule
is described in `docs/INFERENCE.md`, "The source profile" (`badas3/presentation.py`; these four sets are the built-in
profiles `SourceProfile.for_set`); the constants are `badas3/eval/datasets/data/lens_match.json`, each the median of the
dataset's own calibration, re-derivable with `derive_constants.py`. The target, 0.60, is the training camera; it is not
fitted to benchmark results.

## Reproduce

```bash
pip install -e ".[all]"
RAW=/data/raw WORK=/data/work benchmarks/future_trajectory/lens_matched/run.sh            # all four sets
RAW=/data/raw WORK=/data/work benchmarks/future_trajectory/lens_matched/run.sh av2-sensor  # one set (about 1 GB)
```

`run.sh` runs, per set, exactly these commands (access, sizes and licences: `docs/EVALUATION.md`, "Datasets"):

```bash
python -m badas3.eval fetch   waymo --raw RAW/waymo --set waymo
python -m badas3.eval prepare waymo --raw RAW/waymo --set waymo --out WORK/prepared_lens_matched --lens-match 0.60
python -m badas3.eval run --task trajectory  --set waymo --root WORK/prepared_lens_matched --speed-source head --dtype bf16 --batch-size 8 --out camera.json
python -m badas3.eval run --task trajectory  --set waymo --root WORK/prepared_lens_matched --speed-source sensor --past-pose --dtype bf16 --batch-size 8 --out history.json
python -m badas3.eval run --task speed       --set waymo --root WORK/prepared_lens_matched --out speed.json
python -m badas3.eval run --task ego_pose_2s --set waymo --root WORK/prepared_lens_matched --out pose.json
```

`prepare` verifies every upstream file against its pins before cutting, and writes what it applied to
`prepare_report.json` (`notes.profile`). The 15 s sequence sets keep native-resolution videos, so there the option
is given to `run`: `python -m badas3.eval run --task ego_pose_long --set waymo-long --root WORK/prepared --lens-match 0.60 ...`.

## Results

`results.json` holds every cell from `run.sh` on the upstream data (BADAS-3.0, revision 3.10.0), next to the squashed
cells from the same commands without the option. minADE6 at 6.4 s (m), squashed -> lens-matched:

| Set | camera v0 | few-shot v0 | sensor v0 | sensor v0 + ego history |
|---|---|---|---|---|
| waymo | 6.004 -> 3.194 | 2.099 -> 1.538 | 1.501 -> 0.998 | 1.464 -> 0.987 |
| nuscenes | 1.454 -> 1.220 | 1.350 -> 1.191 | 1.029 -> 0.896 | 1.022 -> 0.894 |
| av2-sensor | 2.055 -> 1.441 | 1.346 -> 1.296 | 1.082 -> 1.010 | 1.083 -> 1.008 |
| av2-tbv | 1.869 -> 1.287 | 1.300 -> 1.076 | 1.003 -> 0.948 | 1.000 -> 0.951 |

Speed v0 (head, MAE m/s): waymo 2.785 -> 1.700, nuscenes 0.723 -> 0.499, av2-sensor 1.184 -> 0.831, av2-tbv
1.147 -> 0.749. Ego pose 2 s (median ATE, m): 2.318 -> 1.532, 0.577 -> 0.438, 1.326 -> 0.988, 1.217 -> 0.820.
Not better: av2-sensor few-shot speed (0.459 -> 0.474 m/s) and the shape-only (sim3) ego-pose error on waymo
(0.038 -> 0.040 m) and av2-sensor (0.025 -> 0.031 m). A one- or two-pixel change of the canvas moves a cell by 1 to 4%.

These cells were run on one NVIDIA B200. They are not the published values: `results/README.md` is generated from
the pinned `golden.json`, and a golden cell is a bit-exact run in the K-way environment on the reference GPU. On a
B200 the K-way environment does not reproduce the shipped ledgers bit for bit (nuscenes camera v0, shipped clips: no
window exact, cell mean 1.4535 against 1.4518), so the squashed column differs from `results/README.md` by millimetres.

## Publishing the lens-matched values

1. On the reference machine, in the K-way environment: `prepare --lens-match 0.60` for the four sets, then
   `rerun/run.sh` on that prepare root (the four K-way rows; the four rows without the selector come from the same
   forward), and the speed v0 and ego-pose tasks.
2. Mirror: the four sets' data tars, ledgers and predictions; a new dataset tag.
3. Results repo: the new cells, the cut description, `golden.json` regenerated; the re-cut tiers of the four sets
   re-measured against the new clips (`ids/<set>.clips.sha256`, tier C floors, tier D deltas).
4. This repo: `harness/pins.json` to the new tag and commit, `python results/build.py --fetch`, the reproduce tolerances.
