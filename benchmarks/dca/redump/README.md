# Level 2: redump the BADAS rows

Does the released model, run on the shipped videos, give the shipped plans and verdicts? One forward per
clip on one GPU, through `python -m badas3.eval run --task dca`, then a comparison with the shipped
plans.

```bash
benchmarks/ncap/redump/env/install_gpu_venv.sh <gpu venv>        # the GPU venv, shared with the ncap arm
benchmarks/dca/redump/run.sh --gpu-python <gpu venv>/bin/python --cb-python <scorer venv>/bin/python
```

One GPU, about 2 GB of disk. The GPU venv is the ncap redump's
(`install_gpu_venv.sh`: torch 2.6.0+cu124 and the package at tag 3.10.0), referenced and not
copied: DCA needs nothing else on the GPU side. The scorer venv is the one `../harness/rederive.sh` takes
(`benchmarks/ncap/harness/env/crashbench-venv.lock`, CPython 3.10.12).
Before anything runs, the script checks that `v1.4-cvpr` still resolves to `hf_dataset_commit` in
`../harness/pins.json`.

## What it does

| stage | what | from |
|---|---|---|
| fetch | tracks, videos and shipped plans; the dataset commit is checked against the pin; the 600 inputs against `final100_2026-10-08_clean/SHA256SUMS`; the roster against `pins.json` | mirror `nexar-ai/badas3-bench-dca` |
| dump | cuDNN check, then one fp16 forward per clip on the 16 frames at 8 fps ending at the cut, chosen by time through the reconstruction's own `image_ref` frames. The K-way pick is the 3.2.0 row, the head's own pick the exp002 row | `badas3/eval/tasks/dca.py`, the procedure of `dca_bench_plans.py` in `harness/upstream/`; package `nexar-ai/badas-3.0@3.10.0` (weights sha256-checked) |
| score | the new plans against the tracks | `harness/upstream/scripts/dca_bench_score.py`, checked against its manifest |
| compare | per row: pass counts, verdicts, picks, how far each plan moved | `compare.py` writes `redump_check.json` |

**Pass rule.** Both rows' pass counts equal the shipped ones (54 and 32), every verdict unchanged, every
pick unchanged. `compare.py` exits 1 otherwise. The plans are recomputed, so they match the shipped ones
to numerics, not bytes; the distance is reported, not gated.

**cuDNN guard.** The GPU python runs with `LD_LIBRARY_PATH` set to the venv's own `nvidia/*/lib` and
nothing else, and `check_cudnn.py` (from `benchmarks/ncap/redump/env/`) refuses to dump unless torch loads
the cuDNN `gpu-venv.lock` pins, from inside the venv. What it measured is in each run's `cudnn.json`. Launch
without the login profile, with the pinned interpreter first on `PATH`:

```bash
env -i HOME=$HOME PATH=$HOME/py310/python/bin:/usr/bin:/bin TMPDIR=<scratch dir> CUDA_VISIBLE_DEVICES=<gpu index> \
  bash --noprofile --norc -c '...'
```

`install_gpu_venv.sh` takes the first `python3.10` on `PATH`. With only `/usr/bin:/bin` that is the distribution's build (Ubuntu's 3.10.12), not the python-build-standalone one `benchmarks/ncap/harness/env/python.json` pins; `benchmarks/ncap/harness/README.md` ("What it runs on") unpacks the pinned build to `~/py310`. `env -i` also drops `TMPDIR` and `CUDA_VISIBLE_DEVICES`, so name them in the launch line. The internal run records show them set by a launch script that is not shipped.

**Shipped verdicts.** The snapshot's `results/scores.csv` is the shipped verdict file, and `fetch` downloads it. Level 1 proves it byte-identical to the pinned hash.

## Runs

| run | GPU, driver | cuDNN | K-way passes | head's own passes | verdicts changed | picks changed | plan max \|d\|, median per row / max over both | wall time |
|---|---|---|---:|---:|---:|---:|---|---|
| L4, 2026-10-13 | NVIDIA L4, 570.172.08 | 9.1.0.70 (90100), from the venv | 54 (shipped 54) | 32 (shipped 32) | 0 of 200 | 0 of 200 | 0.0098 m (3.2.0), 0.0095 m (exp002) / 0.2186 m | 1 min 38 s |
| L4, 2026-10-13, `v1.1-cvpr` | NVIDIA L4, 570.172.08 | 9.1.0.70 (90100), from the venv | 54 (shipped 54) | 32 (shipped 32) | 0 of 200 | 0 of 200 | 0.0098 m (3.2.0), 0.0095 m (exp002) / 0.2186 m | 1 min 23 s |

Earlier records of the same check, made with the plan script directly in the internal results repository: three L4 runs, all 54 and 32 with 0 of 200 verdicts and picks changed;
the first moved plans by up to 0.22 m, two clean-room runs reproduced every shipped plan byte for byte. The
same box, driver and package gave different plans between runs, so the distance above is what has been seen,
not a limit.

Each run record (kept internally) holds `env.json` (machine, versions, command, what was compared), `cudnn.json` (the measured
cuDNN), `redump_check.json` (the comparison), `row.json` (the two pass counts) and `summary.csv`
(the scorer's table for the new plans).
