# Re-dump: the shipped frames to the shipped ledgers, for BADAS-3.0 3.2.0

`../harness/` reproduces the fixed-commit table from the shipped scoring ledgers. This
folder produces the two 3.2.0 ledgers themselves, from the shipped frames, with the model
as the HF package `nexar-ai/badas-3.0` ships it, and compares them with the shipped ones.
Together the two close the chain from the frames on the mirror to the table in the arm.

```bash
benchmarks/ncap/redump/run.sh --hf <snapshot> --gpu-python <torch venv>/bin/python --cb-python <crashbench venv>/bin/python
```

`--hf` is the HF snapshot directory. The fetch stage downloads what is missing into it: the `results/` metadata (`cells.json`, `rig_observability.csv`, `s3_file_sha256.txt`, `frozen_thresholds.json`, `fixed_commit/`), `scenarios/rigs/`, the stage, the shipped predictions and scores of the two rows, and the dashcam tars. A snapshot from `python -m badas3.bench.fetch ncap --meta-only` already has the metadata. Without `--hf` the snapshot goes to `<work>/hf`.

One GPU, about 25 GB of disk while the tars are down, access to the Hugging Face Hub, and
this repo. Nothing else is cloned or read. `run.sh` needs bash 4 or newer (associative
arrays); it has run on Linux only. On a GPU of the same model as GPU A (lettered under
"What a redump reproduces" below) the dump takes about 17 minutes per rig, then about four
minutes of scoring on CPU (measured in clean-room run 2). On the single L4 of
clean-room run 1 it took about 45 minutes per rig at 212 ms per window, about 97 minutes for
the whole redump including fetch and scoring. Both venvs are CPython
3.10.12, from the build `../harness/env/python.json` pins.

## What it does

| stage | what | from |
|---|---|---|
| fetch | the stage (roster, windows, poses, scenes), the shipped 3.2.0 predictions and scores, the commit-step clips of both dashcam rigs | mirror `nexar-ai/badas3-bench-ncap-crash-avoidance@v1.4-cvpr` |
| dump | one forward per commit-step window, 12,892 per rig; the K-way selector's argmax is the plan | package `nexar-ai/badas-3.0` at tag `3.10.0`, `badas3.eval run --task ncap` |
| score | the scorer and protocol scorer on each dump: `ledger.jsonl`, `pairs.csv`, `summary.csv`, protocol score | the same task, with `../harness/upstream/`, the upstream scorer vendored here, checked against its sha256 manifest |
| fixed | the fixed-commit scorer at lc −0.5, −0.25 and 0 s on the new ledgers, the two rows only | same |
| compare | plans against the shipped plans per window, verdicts against the shipped pairs, the two table rows against the snapshot's `results/fixed_commit/` | `compare.py` → `redump_check.json`, then `envelope.py` against `envelope.json` |

The weights are pinned twice: by the Hub tag `3.10.0` (`PKG_REV` in `run.sh`, `weights_revision` in
`../harness/pins.json`) and by their content, `model.safetensors` sha256 `ef0e12517cbe...` (`weights_sha256`).
A tag can move; `badas3.eval run` hashes the file before it loads it and stops when the two disagree. These are
the weights the shipped rows ran, first released as 3.2.0.

The `ncap` task of `badas3.eval` (`badas3/eval/tasks/ncap.py`; `docs/EVALUATION.md`) is what the upstream dump script did for the shipped rows,
through the package: the backbone under bf16 autocast with fp32 heads (the harness precision
split, `badas3.eval.run.BADAS3Runner`), the sensor speed from the poses, the GT ego history
as the head's past-pose input, the selector's argmax, and the plan written in the
window-start frame through the anchor pose. The package's own notes describe `badas3.eval` as a
re-implementation of the benchmark stack checked against the original code; this folder
does not verify that claim, it measures the result. The model code is not copied here.

## What reproduces and what does not

The plans are recomputed, not re-read, so this is not a byte check. Two things differ from
the run that produced the shipped rows: the numerics of the two stacks (the same weights,
bf16 on the backbone in both, but not the same kernels), and the video decoder (the package
reads clips with OpenCV; the original dataset used decord). `compare.py` reports what that
moved at each level rather than asserting a tolerance; `redump_check.json` is the record.

## What a redump reproduces

**Seven redumps exist, on at least two machines. Across them the verdicts were unchanged on
352 to 353 of 356 pairs on the 75° rig and on 351 to 355 of 356 on the 150° rig. The
fixed-commit means moved by up to 0.0085 from the shipped values. Those are the largest
differences seen so far, not a limit.** The sixth, run `l4-2026-10-12`, is the first through `badas3.eval run --task ncap` instead of the retired dump script: its `redump_check.json` is byte-identical to the first redump's, on the same driver, and inside the spread above. The seventh, run `cleanroom-l4-2026-10-12-r1`, is the level-2 record of the first clean-room run of the restructured release (badas3 3.5.2, dataset `v1.1-cvpr`). The other five are the first, committed redump; three runs
on one physical GPU (GPU A); and the earlier clean-room run. Every endpoint of the
envelope is a recorded run: 352/355 pairs unchanged and a 0.0049 mean move in the first
four redumps and run `l4-2026-10-12`, 353/351 pairs unchanged and a 0.0085 mean move in
run `cleanroom-l4-2026-10-12-r1`. That run reproduces exactly the values of the earlier
clean-room run, whose own record was never committed.

The first redump's machine is known only from `env/gpu-venv.lock`, captured with `pip freeze`
on that run and committed with it (7113f81). Its original header named GPU B with
driver 570.172.08, the same model and driver as the clean-room run. Whether it was the same
physical machine is not recorded. So two redumps on the same GPU model and driver disagree. The two L4 runs of 2026-10-12 show it with the same driver, venv lock, weights and eval code: run `l4-2026-10-12` gave 352 / 355 / 0.0049, run `cleanroom-l4-2026-10-12-r1` gave 353 / 351 / 0.0085.
The first matches GPU A on every verdict and table value. The clean-room run flips a
different set of pairs and moves the 150° lc 0 mean by 0.0085.

The flipped pairs vary between runs that are not on the same machine. The clean-room run's
five on 150° share none with the one in every other redump, and on 75° it shares two of its
three. On one machine a redump repeats: GPU A's three runs gave the same plans byte for byte,
and changing the batching on GPU A moved logits by about 1e-7 and swapped no candidate
(the diagnostic reruns, kept in the internal results repository, `benchmarks/ncap_crash_avoidance/redump/diagnostic/`). The cause of the clean-room run's different flips is the cuDNN it loaded.
The L4 box's login profile (`/etc/profile.d/dlami.sh`) puts `/usr/local/cuda-12.8/lib`, which holds cuDNN 9.10.2,
on `LD_LIBRARY_PATH`, and the loader takes it ahead of the venv's own 9.1.0.70 that `env/gpu-venv.lock` pins.
Both clean-room runs were launched through `bash -lc`; run `l4-2026-10-12` was not. Run 2 reported
`torch.backends.cudnn.version()` 91002 with the 9.10.2 sub-libraries mapped from `/usr/local/cuda-12.8/lib`.
Under `bash --noprofile --norc -c` the same venv reports 90100 and maps every libcudnn file from itself
(run `l4-2026-10-13-fix40` and its `cudnn.json`). That run redumped the 75° rig with the pinned cuDNN
forced: 352 pairs unchanged, and its plans, verdicts and candidate swaps equal run `l4-2026-10-12`'s exactly. One summary
float differs in its last digit. The pinned cuDNN reproduces the first redump's flips, and the other cuDNN
reproduces the clean-room run's. The 150° rig was not re-run under the pinned cuDNN, so its
351 against 355 is attributed to the same cause, not measured. Clean-room run 1 recorded
cuDNN 90100 from the lock and never measured it; its `bash -lc` launch and its numbers fit the same cause. The GPU A runs
and the first redump predate the measurement. They match the pinned-cuDNN numbers, and their cuDNN is the lock's by
construction (a venv built from the lock, no profile), not by a recorded probe. The cuDNN version is not the only place
machines can differ; it is the one that explained the two L4 runs.
`run.sh` now sets `LD_LIBRARY_PATH` to the venv's own libraries and stops before any dump unless torch
reports the lock's cuDNN from inside the venv (`env/check_cudnn.py`, which also writes `cudnn.json`).
On GPU A, 95% (75°) and 87% (150°) of the windows that pick a candidate other than the shipped one
have a top-two logit margin under 0.1, so a small numerical change is enough to flip them.

| redump | machine, driver | 75° pairs unchanged | 75° mean at lc −0.5 / −0.25 / 0 s | 150° pairs unchanged | 150° mean at lc −0.5 / −0.25 / 0 s | max \|Δ mean\| |
|---|---|---|---|---|---|---|
| shipped rows | | | 0.351 / 0.315 / 0.210 | | 0.403 / 0.423 / 0.264 | |
| first redump, `redump_check.json` | GPU B, 570.172.08 (per `env/gpu-venv.lock`) | 352 | 0.352 / 0.314 / 0.208 | 355 | 0.398 / 0.422 / 0.265 | 0.0049 |
| run `gpuA-2026-09-24-1` | GPU A, 580.95.05 | 352 | 0.352 / 0.314 / 0.208 | 355 | 0.398 / 0.422 / 0.265 | 0.0049 |
| run `gpuA-2026-09-24-2` | GPU A, 580.95.05 | 352 | 0.352 / 0.314 / 0.208 | 355 | 0.398 / 0.422 / 0.265 | 0.0049 |
| run `gpuA-2026-09-24-3` | GPU A, 580.95.05 | 352 | 0.352 / 0.314 / 0.208 | 355 | 0.398 / 0.422 / 0.265 | 0.0049 |
| run `l4-2026-10-12`, through `badas3.eval run --task ncap` | single-GPU box, 570.172.08 | 352 | 0.352 / 0.314 / 0.208 | 355 | 0.398 / 0.422 / 0.265 | 0.0049 |
| clean-room run 1, record never committed | GPU B, 570.172.08 | 353 | 0.352 / 0.315 / 0.208 | 351 | 0.402 / 0.427 / 0.272 | 0.0085 |
| run `cleanroom-l4-2026-10-12-r1`, badas3 3.5.2, `v1.1-cvpr` | single-GPU box, 570.172.08 | 353 | 0.352 / 0.315 / 0.208 | 351 | 0.402 / 0.427 / 0.272 | 0.0085 |
| run `l4-2026-10-13-fix40`, 75° rig only, cuDNN 9.1.0 forced | single-GPU box, 570.172.08 | 352 | 0.352 / 0.314 / 0.208 | not run | not run | 0.0025 (75°) |

Run records are kept internally; the run labels in this file name them.

A pair is unchanged when `crash_twin_avoided`, `nocrash_twin_intervened` and `paired_pass`
all match the shipped `pairs.csv`. The clean-room run 1 row comes from that run's report and
transcript (3 pairs changed on 75°, 5 on 150°); its own `redump_check.json` stayed on that machine,
and run `cleanroom-l4-2026-10-12-r1` is the recorded run with the same values.
GPU A's runs match the first redump on every swap count, verdict change and fixed-commit
value. Their plans differ from its plans from the fifth significant digit, and three 150°
summary fields differ (scenery contacts 33 against 32, and the mean reaction margin and its
ratio to full brake). GPU A's three runs differ from each other only in the last digit of two
summary floats. So `run.sh`'s byte comparison reports a difference even when no verdict
moved. The compare stage then runs `envelope.py`, which reads the fresh `redump_check.json`
against `envelope.json` (the pairs unchanged per rig and the 0.0085 on each fixed-commit mean,
as stated above) and prints each field as INSIDE or OUTSIDE, then one summary line. An OUTSIDE
field still exits 0, since the ranges are observed and not a limit; `run.sh --strict` exits 1 instead.

A guard in the internal folder builder keeps hardware names out of this arm's
markdown and field names, `redump/` included. Each run's `env.json` records the driver and
software versions; the internal run records name the hardware.

The diagnostic reruns, the swap-against-margin curve, and a Monte Carlo
that the clean-room run contradicts are analysis, not a reproduce path, and stay in
the internal results repository, `benchmarks/ncap_crash_avoidance/redump/diagnostic/`. The envelope above does not use the Monte Carlo.

## The first redump, 2026-09-24

A fresh directory on a Linux box under `env -i`: a clone of this branch, two venvs built
from PyPI and the HF package (`env/gpu-venv.lock` via `env/install_gpu_venv.sh`,
`../harness/env/crashbench-venv.lock`), an HF token, no AWS credentials, nothing else on the
machine reachable.

| | `badas3_3_2_0` (75°) | `badas3_3_2_0_3cam150` (150°) |
|---|---|---|
| windows | 12,892 | 12,892 |
| same candidate picked, deviation median / max | 7.8 cm / 98 cm | 8.9 cm / 100 cm |
| another candidate picked | 273 (2.1%) | 203 (1.6%) |
| their top-2 logit margin, median (elsewhere) | 0.004 (0.088) | 0.011 (0.141) |
| pairs whose `paired_pass` changed | 4 | 0 |
| pairs whose `nocrash_twin_intervened` changed | 1 | 1 |
| mean at lc −0.5 / −0.25 / 0 s, shipped → new | 0.351 → 0.352, 0.315 → 0.314, 0.210 → 0.208 | 0.403 → 0.398, 0.423 → 0.422, 0.264 → 0.265 |
| pairs passed at lc −0.5 / −0.25 / 0 s | 129 → 130, 111 → 112, 52 → 50 | 142 → 141, 127 → 127, 63 → 65 |

Read it in two parts. On 98% of windows both stacks pick the same candidate and the
driven plan differs by centimetres: the bf16 noise the package's own parity notes describe.
On the other 2% the two stacks rank the K-way selector's candidates differently; the six
candidates are metres apart, so the plan jumps. For 95% (75°) and 87% (150°) of those windows
the top two logits are within 0.1 of each other, a pick either stack could have made. The
rest, 14 and 27 windows, are disagreements with a clear margin, up to 2.5 logits, and are not
explained here. That is what moves a handful of verdicts, in both directions, and what moves
one pair's reaction margin by 3.75 s on the 150° rig (`reaction_margin_s_max_abs_dev` in the
record) while the row's mean moves by 0.006 s. Ranks do not move: on both rigs 3.2.0 keeps its place in
the table, and the 150° rig still leads the 75° one at every offset.

What this does not do: reproduce a byte, or replace the shipped ledgers as the arm's
source. They stay; this shows they come from the frames on the mirror and the model in the
package, to within the spread stated above.

## Files

- `run.sh`: the five stages, one command.
- No dump script: `run.sh` calls `python -m badas3.eval run --task ncap` with this checkout on `PYTHONPATH`, ahead of the `badas3` the GPU venv has installed, so the dump and score stages run this checkout's code on the pinned model revision.
- `extract_clips.py`: the mp4s out of the framestore tars, streamed, nothing else extracted (the task's own extraction, as a command).
- `compare.py`: the three-level comparison.
- `envelope.py`, `envelope.json`: a fresh `redump_check.json` against the spread above.
- `redump_check.json`: what the first redump found.
- Run records (internal, not in the public tree), one per later redump: `redump_check.json` and `env.json` (driver,
  torch, CUDA, cuDNN, package versions). The `env.json` of the three GPU A runs reads
  `hf_mirror_tag` `v1.0.3-cvpr`, the tag current when they were made; run `l4-2026-10-12` reads
  `v1.0.7-cvpr`, run `cleanroom-l4-2026-10-12-r1` reads `v1.1-cvpr` and run `l4-2026-10-13-fix40` reads `v1.3-cvpr`; the last also has `cudnn.json`, the cuDNN the run measured. Each record is of the
  run as made; none was re-run against a later tag.
- Not here: `diagnostic/` (determinism reruns, swap-against-margin curve, Monte Carlo), left in the internal results repository, `benchmarks/ncap_crash_avoidance/redump/diagnostic/`.
- `env/gpu-venv.lock`, `env/install_gpu_venv.sh`: the dump venv and the script that builds
  it (PyPI plus the HF package, installed `--no-deps`).
- `env/check_cudnn.py`: the check both `run.sh` files run before any dump, and the install script after the build: torch's cuDNN must equal the lock's, loaded from the venv.
