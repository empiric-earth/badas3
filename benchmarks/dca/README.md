# DCA-Bench: audit a release

DCA-Bench (dashcam crash avoidance) asks one question of a planner: given the two seconds before a real crash was still avoidable, does its plan stay clear of every other road user? The 100 clips are real dashcam collisions from the Kaggle test split of the Nexar Dashcam Collision Prediction Challenge. Each was reconstructed in 3D, the other road users were annotated by hand, and the clip was cut at the last moment a full 6 m/s^2 brake along the recorded path still avoids the crash (roster frozen 2026-10-08). The model sees the 2 s before the cut and emits a plan. The plan is scored over the next 4 s on a 0.1 s grid, or the covered span for the 7 clips that have less. It fails if the ego box (4.5 x 1.9 m) comes within 0.3 m edge to edge of any reconstructed agent box. The metric is passes out of 100. Plans are scored as emitted, not driven. Eleven rows are scored: full brake (98), BADAS-3.0 with K-way pick on video camera v0 (54), the recorded human driver (45), BADAS-3.0 on video camera v0 (32), and seven external planners (11 to 20).

Nothing here reads a GitHub checkout of the results repo or any S3 path. The inputs are one snapshot of `nexar-ai/badas3-bench-dca`, a pinned tag, and this checkout.

## Identities

| identity | value | where it is pinned |
|---|---|---|
| `badas3` tag | `3.14.0` | the tag you cloned (`pyproject.toml` version, `git describe --tags --exact-match`); the dataset card at the pinned commit names it |
| dataset tag | `v1.4-cvpr` | `harness/pins.json`, this README |
| dataset commit | `854618f53823fd7a26562e19a40fd7b8f4146954` | `harness/pins.json` (`hf_dataset_commit`); both scripts stop when `v1.4-cvpr` does not resolve to it |
| model weights revision | `3.10.0` (`nexar-ai/badas-3.0`, the 3.2.0 weights; `model.safetensors` sha256 `ef0e12517cbe...`) | `harness/pins.json` (`weights_revision`, `weights_sha256`); used by level 2, which checks the file's sha256 before loading |

The scorer is the upstream scorer at commit `bec81a2c3a025ebe993b4a4bea529bf292ed40ff`, vendored under `harness/upstream/` (11 files, sha256 per file in `MANIFEST.json`).

Resolve the dataset tag to its commit with `HfApi().dataset_info("nexar-ai/badas3-bench-dca", revision="v1.4-cvpr").sha`, not `list_repo_refs`: for an annotated tag that returns the tag object id.

The dataset card at the pinned commit names this release (`3.14.0`) and the weights (`nexar-ai/badas-3.0` at tag `3.10.0`, the sha256 above).

## Get the snapshot

The snapshot needs no video for level 1, about 170 MB (169 MB in clean-room run 1):

```bash
export BADAS_BENCH_ROOT=/data/badas3_bench
python -m badas3.bench.fetch dca --meta-only
```

Run it from the root of this checkout with the scoring venv's python. It takes the repo, tag and commit from `harness/pins.json`, stops unless the tag resolves to `hf_dataset_commit`, downloads that commit, and prints the snapshot directory, `$BADAS_BENCH_ROOT/_hf/badas3-bench-dca`, which is `<snapshot>` below. `--meta-only` skips `final100_*/videos/*.mp4` (1.7 GB, level 2 only) and `external_*/assets/**` (110 MB). Without it the videos come too.

`<snapshot>` below means that directory. Level 1 reads these top-level files (added by the cut, nine files in all, none in `v1.0-cvpr`): `roster.csv`, `roster_freeze.json`, `frozen_thresholds.json`, `external_plans_SHA256SUMS` and `results/` (five files), plus the tracks, plans and `final100_2026-10-08_clean/SHA256SUMS` already under `final100_2026-10-08_clean/` and `external_2026-10-08/`.

## The levels

| level | question | cost | command |
|---|---|---|---|
| 1. rederive | do the shipped plans and tracks give the five result files byte for byte | CPU, under a minute | `bash benchmarks/dca/harness/rederive.sh --hf <snapshot> --python <crashbench venv>/bin/python` |
| 2. redump | does the released model on the shipped videos give the shipped plans and verdicts | one GPU, 2 minutes | `bash benchmarks/dca/redump/run.sh --gpu-python <gpu venv>/bin/python --cb-python <crashbench venv>/bin/python` (`redump/README.md`) |

Level 1 passes only when all five files are byte-identical to `pins.json`. `rederive.sh` deletes the files it regenerates once it has compared them; pass `--keep` to leave them in `<work>/out` for tracing a claim. Before it scores anything it checks the pinned top-level files and all 1,200 track and plan files against the two SHA256SUMS lists, and the vendored scorer against `upstream/MANIFEST.json`.

### Level 2

`redump/run.sh` calls `python -m badas3.eval run --task dca`: the released weights (the `weights_revision` of `harness/pins.json`) on the 100 shipped videos in fp16, one forward per clip, rescored through the vendored scorer, and compared with the shipped plans. It passes when both pass counts equal the shipped ones (54 and 32) and every verdict and every pick is unchanged. The cuDNN guard is the ncap one (`benchmarks/ncap/redump/env/check_cudnn.py`, `gpu-venv.lock`). Proof (internal run record, one L4, 2026-10-13): 54 and 32, 0 of 200 verdicts and picks changed.

### The published rows: the public clips

The two BADAS-3.0 rows are published from Nexar's public Kaggle clips (`nexar-ai/nexar_collision_prediction`) plus our metadata layer (`badas3/eval/datasets/ids/dca.kaggle.tsv`: per clip the Kaggle video, the 16 frame positions and the camera), through `python -m badas3.eval fetch|prepare dca` and `run --task dca` (`public/README.md`). Published: **56** (K-way pick) and **32** (head's own pick) of 100. The golden's 54 and 32 were made on the internal NRE clips, two other encodes of the same recordings with the timestamp band intact; level 2 above reproduces them exactly and is operator-only (the private mirror). Delta, public against internal: +2 and 0 passes, 9 and 9 verdicts changed in both directions; the Kaggle band (the burnt-in timestamp the dataset removed) accounts for 3 to 4 of them on its own. `public/README.md` has the levers tried, one at a time, and the controls.

### No level 3

NCAP has a third level because its frames are rendered from a scenario description, so they can be rendered again. DCA's clips are real video. The tracks come from a 3D reconstruction with hand-annotated agents, built with internal tooling on private data and reviewed by hand. Regenerating them is not an audit anyone could run from a release.

### The external rows

The two controls (full brake, recorded human) are computed from the roster and tracks. The seven external rows (Alpamayo R1, Alpamayo 1.5, A2S, Qwen-Drive sft and rl, SimWAM sft and rl; row ids in the table below) are published, like the BADAS-3.0 rows, from the public Kaggle clips: `external/stage_kaggle.py` cuts each planner's inputs from the same clips through the same metadata layer, and `external/run.sh` runs the planners with the pinned driving code vendored under `harness/upstream/`, each checkpoint at a pinned Hub commit (`external/README.md`). Their plans are shipped, so level 1 re-scores every row on CPU; re-running the planners needs their own environments (`external/env/`). The plans in the golden (`external_2026-10-08/`) were dumped from the internal clips and stay as the record of `v1.0-cvpr`.

The result files name rows by id, the docs by display name:

| display name | row id in `results/` and `pins.json` |
|---|---|
| BADAS-3.0, K-way pick | `badas3_320` (`scores.csv`); `badas3 3.2.0` in `redump_check.json` |
| BADAS-3.0, the head's own pick | `exp002` |
| Alpamayo R1 | `alpamayo_r1_front` |
| Alpamayo 1.5 | `alpamayo_15_front` |
| A2S | `alpamayo2_super_front` |
| Qwen-Drive sft, rl | `qwen_drive_sft_argmax`, `qwen_drive_rl_argmax` |
| SimWAM sft, rl | `simwam_sft_argmax`, `simwam_rl_argmax` |

## Twins

Every incident is also paired with a hazard-free twin, a window of normal driving cut from the same clip before the
hazard is visible, so that a planner that always brakes fails (the full brake passes 98 of 100 incidents). The twins are
computed from the public Kaggle clips, for every model row (89 of the 100 clips have one there). The rule,
the selection, the frames and the commands are in [`twins/README.md`](twins/README.md); level 1 (`rederive.sh`) also
re-derives the twin selection and the pair scores byte for byte.

## Layout

- `harness/`: level 1. `pins.json`, `rederive.sh`, `check_upstream.py`, `upstream/` (the vendored scorer and `MANIFEST.json`), `RUNS.md` (records of proofs). The shape matches `benchmarks/ncap/harness/`.
- `twins/`: the hazard-free twins. `select_twins.py`, `score_pairs.py`, `summary.json` (the record `results/build.py` reads), `README.md`.
- `redump/`: level 2. `run.sh`, `compare.py`, `README.md`. The GPU venv is `benchmarks/ncap/redump/env/`, referenced.
- `harness/env/` does not exist: the environment is `benchmarks/ncap/harness/env/` (CPython 3.10.12, `crashbench-venv.lock`), referenced by `rederive.sh`. DCA imports numpy, pandas and shapely only, all pinned there, so a copy would only be able to drift. If DCA ever needs a package the ncap lock lacks, give it its own `env/` and update `pins.json`.

## The inputs are the cleaned copy

The tier3 exports in the snapshot are not the files as scored: the ENU origin in Earth coordinates, every `position_lla` and the capture time in each frame name were taken out, and `valid_span.json` dropped. The scorer reads none of it. Level 1 on the cleaned copy reproduces the five files byte for byte, which is the check that the cleaning changed no score.

## Interpreter

Level 1 needs the interpreter `benchmarks/ncap/harness/env/python.json` pins; `benchmarks/ncap/harness/README.md` ("What it runs on") has the download, the sha256 check and the `PATH` line. Build the scoring venv from the lock, which also pins `huggingface_hub` for the fetcher:

```bash
python3.10 -m venv <dir>
<dir>/bin/pip install -r benchmarks/ncap/harness/env/crashbench-venv.lock
```

`rederive.sh` checks the versions against the lock and stops on a mismatch.

## Not here

The cleaning script that makes the mirror from the as-scored prefix reads the private S3 prefix. It is provenance, not a reproduce path, and stays in the internal results repository, with the folder builder, the tables and the paper.
