# Future trajectory benchmark: audit a release

Given the observed history ending at t0, predict the ego path: 64 waypoints at 10 Hz (6.4 s), K=6 candidates per window, in the window-start ego frame (the oldest present pose, about 1.9 s before t0). Only the three gold-eval-644 cells that run the 4cam cut (`ids/gold-eval-644.4cam.ids.parquet`) are in the t0 frame; score an outside model in the frame its cells use. The metric is minADE6 and minFDE6 at 1.0, 3.0, 4.0, 5.0 and 6.4 s, the best mode picked once by full-horizon ADE. 14 rows over eight sets (5,019 windows); a release made without some upstream datasets lists fewer sets in its `golden.json`, and every count and default set list of the harness follows it; the numbers are in `golden.json` on the dataset repo. This folder is how to check them.

Nothing here reads a GitHub checkout of the results repo. The public path needs the public dataset repo `nexar-ai/badas3-bench-future-trajectory` at a pinned commit, this checkout, and upstream data you download yourself: the repo ships our predictions and the window ids but no ground truth, so you rebuild the ground-truth poses from the upstream datasets and re-score against them. The two Nexar sets (`nexar_3d_recon`, `nexar_manual_gt`) are internal data and outside the public audit; their cells in `golden.json` are marked `reproducible: false`. The operator path (`--operator`, below) reads the private repo and our per-window ledgers; it is operator-only (internal), and every command that needs it says so.

## Identities

| identity | value | where it is pinned |
|---|---|---|
| `badas3` tag | the tag you cloned | `pyproject.toml` version, `git describe --tags --exact-match` |
| dataset repo | `nexar-ai/badas3-bench-future-trajectory` | `harness/pins.json` (`public.hf_repo`) |
| dataset tag | `v1.26-cvpr` | `harness/pins.json` (`public.hf_tag`) |
| dataset commit | `f440b8ba914b4220205af12a729d98986fc30e74` | `harness/pins.json` (`public.hf_dataset_commit`); `rescore_check.py` also checks the sha256 of `golden.json` against `public.files_sha256` and of each predictions file against the sha256 `golden.json` records |
| model weights revision | `3.10.0` (`nexar-ai/badas-3.0`, the 3.2.0 weights; `model.safetensors` sha256 `ef0e12517cbe...`) | `harness/pins.json` (`inputs.weights_revision`, `inputs.weights_sha256`); used by level 3, which checks the file's sha256 before loading |
| metric | `bench.py` from the internal results repository at `402fdd281721a78d0c009c07717345d4ea31ea56` | `harness/upstream/MANIFEST.json` (sha256) |
| environments | `harness/env/{python.json, rescore,kway,recut}-venv.lock` | `harness/pins.json` (sha256 per file); `tests/test_traj_pins.py` checks them |

The public repo holds `README.md` (the card), `golden.json` (the aggregates), `predictions/<family>_<set>.jsonl` (84 files, float16, our predictions for the six public sets) and `ids/<set>.ids.parquet` (the window ids; nuScenes also its scene, `t0_cam_us` and `clip_frames`) plus, from `v1.17-cvpr`, `ids/gold-eval-644.4cam.ids.parquet` (`uuid`, `window_idx` 0, `t0_s` 5.1: the t0-anchored windows A2S 34B, Alpamayo R1 10B and Alpamayo 1.5 ran). It has no frames, no ground-truth poses, no ledgers and no Nexar sets. Resolve a tag to its commit with `HfApi().dataset_info("nexar-ai/badas3-bench-future-trajectory", revision="<tag>").sha`, not `list_repo_refs`: for an annotated tag that returns the tag object id.

The private operator repo is pinned once, in an operator-only pins file (internal) that the public repo does not ship; every `--operator` path stops with a message without it. `inputs` in `pins.json` pins what the operator path reads from the private repo (the two tars, the weights revision, the env locks). Nothing reads either block unless the command says which.

## Get the snapshot

About 360 MB:

```bash
python -m badas3.bench.fetch trajectory --local-dir <snapshot>
```

Run it from the root of this checkout. It reads `harness/pins.json`'s `public` block, resolves the tag and stops unless it is `hf_dataset_commit`. `<snapshot>` below means the `--local-dir`. Operator: `--operator` reads the private repo instead, with `--include golden.json --include results.tar --include predictions.tar --include 'data/*/*.manifest.parquet'` for level 1 (about 1 GB; the manifests are needed only for `--predictions`), and a read token for the `nexar-ai` org.

## The levels

| level | question | needs | cost |
|---|---|---|---|
| 1. rebuild ground truth, re-score | does every public cell re-score from our shipped predictions, against ground truth you rebuilt from upstream, to the table | CPU, upstream pose files, no weights | AV2 (both sets) about 0.07 GB; nuScenes 0.46 GB of metadata; chunk99-eval-100 1.4 GB; gold-eval-644 20.1 GB; Waymo 73.2 GB; about 95 GB for all six sets and one to two hours, mostly Waymo and gold-eval-644. Without those two it is under 3 GB and under 15 minutes. `--sets` selects |
| 2. re-cut | do the frames and clips rebuild from upstream | CPU, full upstream frames | hundreds of GB and hours: about 5 hours and a peak near 215 GB with one set's raw download at a time; nuScenes alone is 162 GB. `recut/README.md` |
| 3. re-run on your re-cut | do the four `+ K-way` rows, run on the cuts you rebuilt, land within the tier-D deltas of the table | one L4-class GPU, `nexar-ai/badas-3.0` at tag `3.10.0` | about an hour for the 24 cells; about 6 GB of disk besides your cuts. `rerun/README.md` |

Credentials you bring yourself: the Waymo sets need a Google account that has accepted the Waymo Open Dataset terms (placed as in `recut/README.md`); the two NVIDIA sets (`gold-eval-644`, `chunk99-eval-100`) need a Hugging Face account that has accepted the `nvidia/PhysicalAI-Autonomous-Vehicles` terms. AV2 and nuScenes are anonymous S3.

What the public path does not check yet: pose and pixel commitments are deferred. A rebuild from the public ids is checked exactly for its window ids, window choice and, for nuScenes, the clip frames (tier A), but there is nothing published to compare the rebuilt poses or pixels with; the build report says `tier B: not available (commitments deferred)`, and it is reported, not failed. What ties the rebuilt poses to ours is the level-1 re-score: our predictions score within tolerance of the table on your ground truth or they do not. The exact checks (rebuilt poses against our shipped poses, clips against our shipped clips, per-window ledgers, bit-identical re-run) need the private repo and are the operator's, below.

### Level 1

Environment: `harness/env/python.json` "rescore" (CPython 3.10.19, python-build-standalone 20260211, sha256 in the file) and `harness/env/rescore-venv.lock`. On Linux x86_64, from the repo root. The commands create `py-rescore/` and `venv/` inside the checkout; `.gitignore` covers them. They work from any directory if you replace `benchmarks/future_trajectory/...` with the checkout's path.

```bash
curl -sSfL -o cpython-3.10.19+20260211-x86_64-unknown-linux-gnu-install_only.tar.gz https://github.com/astral-sh/python-build-standalone/releases/download/20260211/cpython-3.10.19%2B20260211-x86_64-unknown-linux-gnu-install_only.tar.gz
echo "0e16ab6f0f966475ae907e739dbc2001e97b9bdd6c9e3ee9233b76c0fcf34c2c  cpython-3.10.19+20260211-x86_64-unknown-linux-gnu-install_only.tar.gz" | sha256sum -c -
mkdir -p py-rescore && tar -xzf cpython-3.10.19+20260211-x86_64-unknown-linux-gnu-install_only.tar.gz -C py-rescore
py-rescore/python/bin/python3.10 -m venv venv
venv/bin/pip install -r benchmarks/future_trajectory/harness/env/rescore-venv.lock
```

The rebuild below runs the dataset adapters (`python -m badas3.eval fetch|prepare`, `badas3/eval/datasets/`), which want the `recut` environment (`python.json` "recut", `recut-venv.lock`; `recut/README.md` "Installing it"). The published ids ship with the package (`badas3/eval/datasets/ids/`); the snapshot's `ids/` holds the same files.

1. Rebuild the ground-truth poses of the sets you want. For each set, fetch only the pose files, then prepare the published ids:

```bash
venv-recut/bin/python -m badas3.eval fetch   av2 --set av2-sensor --poses-only --raw up/av2
venv-recut/bin/python -m badas3.eval prepare av2 --set av2-sensor --poses-only --raw up/av2 --out rebuilt
```

`fetch --poses-only` downloads the AV2 pose feathers (not the JPEGs) and the nuScenes metadata archive; the other sets need their whole files for poses (`fetch <adapter> --set <set> --raw ...`, plus `--opt gcloud=<pinned gcloud>` for Waymo). `prepare` first verifies every upstream file against `badas3/eval/datasets/ids/<set>.sources.tsv` and stops on any difference. `benchmarks/future_trajectory/recut/recut.py fetch|build <set>` does the same by set name. For `gold-eval-644` prepare a second set, `physicalai --set gold-eval-644.4cam`: it writes `rebuilt/gold-eval-644.4cam/`, the ground truth of the three external planners (A2S 34B, Alpamayo R1 10B, Alpamayo 1.5), which ran that set at NVIDIA's fixed anchor t0 = 5.1 s, not on the v3 window (`recut/README.md`, "The t0-anchored 4cam cut"; no extra download, the recipe needs scipy, in the recut lock since 3.8.0). It writes `rebuilt/<set>/manifest.parquet` (the ground truth) and `prepare_report.json`: tier A must be exact (every window of the ids rebuilds, nuScenes `clip_frames` equal), and tier B reads `not available (commitments deferred)`.

2. Re-score the shipped predictions against it:

```bash
venv/bin/python benchmarks/future_trajectory/harness/rescore_check.py --hf <snapshot> --rebuilt rebuilt [--sets av2-sensor,av2-tbv]
```

It first checks the vendored metric against `upstream/MANIFEST.json`, `golden.json` against `pins.json` and each predictions file against the sha256 `golden.json` records. Then, for each public cell: the predictions file is re-scored with `bench.py`'s `compute_metrics` against the manifest its cell's `hf.ids` names (`rebuilt/<set>/manifest.parquet` for the v3 ids, `rebuilt/gold-eval-644.4cam/manifest.parquet` for the three planners' gold-eval-644 cells), the window count must equal `n_ok`, and every metric must be within `golden.json` `rescore.predictions_float16_tolerance_m` of the golden mean (the row's tolerance, 0.9 to 11.0 mm; the float16 rounding and the oracle pick on ties are why it is not exact). Cells with `public: false` are skipped. It prints the worst deviation per cell and `<n>/<n> public cells re-score within tolerance`, `84/84` when all six sets are given, and exits non-zero otherwise. The ten `ade1_base` and `fde1_base` means are ledger-only and are listed as not compared.

Ten of the 14 rows are re-score-only: the four 3.0.0 BADAS-3.0 rows, A2S 34B, Alpamayo R1 10B, Alpamayo 1.5, Alpamayo 2 Edge 2B and Qwen-Drive sft and rl. They ran on Nexar's GPUs against checkpoints this release does not ship, so for them this re-score is the only check: our predictions score to the table on your ground truth, not that the model gives them again. Their harness is internal provenance and is not published. Only the four `+ K-way` rows, which are the shipped model, can be re-run (level 3). Tolerance headroom is thin for one cell: Qwen-Drive rl on `av2-tbv` re-scores at 0.99986 of its stated float16 tolerance (it reproduced the same value on a second platform in clean-room run 11).

Operator, level 1 exact: `rescore_check.py --operator --hf <snapshot> --cache <scratch dir>` re-scores all cells from the shipped ledgers in `results.tar` at the 3 decimals the tables print (`84/84 cells re-score to golden.json`; `--sets` picks other sets, the Nexar ones included; `--predictions` adds the float16 re-score against the shipped manifests). The snapshot must match the sha256 of `golden.json`, `results.tar` and `predictions.tar` in `pins.json` `inputs`.

### Level 2

Re-cut from upstream: see `recut/README.md`. Prepare without `--poses-only` and with `--ffmpeg` to cut the clips; the clips are checked for window identity (tier A) and reported against the clip sha256s in `badas3/eval/datasets/ids/<set>.clips.sha256` and the encoder fingerprint, with no pass or fail. Nothing public gates the pixels yet (commitments deferred), so an undetected pixel bug shows up only as a level-3 score shift. nuScenes is the long one: 162 GB, about 2 h to download at 20 to 35 MB/s. The Nexar columns in the results repo's tables are internal and outside the public reproduction, and the A100 runtime table in the results repo is timing outside every level.

### Level 3

`rerun/run.sh --bench <bench> --compare hf` runs this checkout's `python -m badas3.eval run --task trajectory` on the cuts you rebuilt (`<bench>/<set>/`, what `python -m badas3.eval prepare ... --out <bench>` writes) and the `nexar-ai/badas-3.0` weights at tag `3.10.0`, in the K-way environment (`harness/env/kway-venv.lock`), and gates each cell by `golden.json` `recut` tier D: the cell means against golden's, within the cell's delta, for ten metrics and the top-1 pair at 6.4 s. There are no shipped ledgers, so no per-window or byte comparison. `harness/recut_check.py <rebuilt root> --rerun <out> --tiers AD` and `rescore_check.py --hf <snapshot> --rerun <out> --recut` run the same gate on an existing re-run. Environment, command and runs: `rerun/README.md`.

**Another GPU generation.** Each GPU class is deterministic, and the published cells reproduce bit for bit on their machine of record (the four lens-matched sets: one NVIDIA B200). On another generation the six candidates drift by centimetres and the top-1 pick flips on 1 to 4 % of windows where two candidates are near-tied; a flip moves that window's top-1 error by metres, so on a small set the top-1 cell mean moves more than golden.json's 0.1 m floor (av2-sensor, 150 windows: up to 111 mm between A100 and B200; minADE6/minFDE6 stay within their deltas). `harness/cross_generation.json` holds that measurement (A100 vs B200 on av2-sensor, av2-tbv and nuscenes, clips sha256-equal to the shipped ones) and the top-1 delta golden.json's own rule gives from it. `recut_check.py` names the GPU (`--gpu`, default `nvidia-smi`) and gates a top-1 cell on that delta only when the run is on the other measured generation; the report says so on the row. On the machine of record, and on unmeasured sets or GPU classes, golden.json's delta stands. The yanked `charset-normalizer` pin of the shipped lock is replaced in `harness/env/kway-venv.lock`; the lock's header says so.

Operator: `rerun/run.sh --bench <bench> --operator --compare operator` re-runs on the prepared cuts and checks ledgers and summary metrics against the private snapshot (`rescore_check.py --operator --rerun`, `harness/rerun_compare.py`) and `predictions.jsonl` byte for byte. From `v1.20-cvpr` on (the operator mirror; nuscenes, av2-sensor, av2-tbv and waymo are the lens-matched cut there, `prepare --lens-match 0.60`), `golden.json` `rerun` states the rule: a cell reproduces bit for bit on the GPU class it was run on, and on another GPU generation the same environment must keep every cell mean within `rerun.tolerance`, one generic rule from `v1.22-cvpr` on: 1 cm or 2 % of the cell mean, whichever is larger; such a cell is reported as WITHIN TOLERANCE and its predictions are not byte-compared. `recut_check.py --shipped <mirror>` compares a re-cut with our shipped poses, clips and ledgers (tiers B and C, and tier D from ledgers). No code path downloads our shipped cuts.

## Layout

- `rerun/`: `run.sh` (level 3 public, level 2 operator), `README.md`.
- `harness/`: `pins.json`, `rescore_check.py`, `rerun_compare.py`, `recut_check.py`, `recut_measure.py`, `check_upstream.py`, `upstream/` (the vendored metric and `MANIFEST.json`), `env/` (interpreters and locks), `RUNS.md` (records of proofs). The shape matches `benchmarks/dca/harness/`.
- `tests/test_traj_pins.py`, `tests/test_traj_public.py`, `tests/test_recut_check.py`, `tests/test_tier_b_bound.py`: the first runs offline except the env and card comparisons (the env/ copies are in the private operator snapshot only: those tests skip unless `TRAJ_HF_SNAPSHOT` points at it or `TRAJ_HF_OPERATOR=1` with a token), the second is synthetic and needs no data; the last two need `TRAJ_HF_SNAPSHOT=<snapshot>` (for `golden.json`) and skip without it.
