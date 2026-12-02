# Re-derivation harness

The fixed-commit CSVs under `results/fixed_commit/` of the HF snapshot are the
arm's master score: twelve rows read at three instants of the same approach.
This folder holds what it takes to produce them again from the scoring ledgers
already shipped, and to check the result against the committed files byte for
byte. No GPU, no frames, no re-simulation: every row's ledger carries one
scored plan per commit step, and the fixed-commit rule only picks the step at
last chance minus the offset.

```bash
benchmarks/ncap/harness/rederive.sh --hf <snapshot> --python <venv>/bin/python
```

One command, about four minutes, on any machine with this checkout and an HF
snapshot of the mirror: `python -m badas3.bench.fetch ncap --meta-only` (3.0 GB, because
it brings `scenarios/*.tar` and `predictions/**` beside the ledgers) or just the twelve
`results/<row>/score/ledger.jsonl`, or a full snapshot. Nothing else is cloned
and nothing is read outside the snapshot. It checks the vendored scorer under
`upstream/` against `upstream/MANIFEST.json`, checks each ledger against the
sha256 in `results/s3_file_sha256.txt`, runs the pinned scorer at
`--offset 0.5`, `0.25` and `0`, and hands the six outputs to `compare.py`, which
reports two verdicts: byte-identical or not, and, when not, whether any number
actually moved. It exits non-zero unless every file is byte-identical.

`--ledgers`, `--work` and `--python` take a ledger tree other than
`<snapshot>/results`, a different scratch directory and a different interpreter. `--keep` leaves the regenerated
CSVs behind for inspection.

## What is pinned

`pins.json` carries the same pins in machine-readable form.

| pin | value |
|---|---|
| upstream | the upstream scorer at `1a792395dc0e379ea21fcaa330e5d5b4985de39f` (2026-09-22), vendored with sha256 manifests |
| scorer | `upstream/`, twenty-seven files from that commit (twenty of the scorer, seven of the CARLA renderer), sha256 per file in `upstream/MANIFEST.json`; entrypoint `scripts/ncap_bench_fixed_commit.py`, `e4b7d3cc6bc6d748` |
| ledgers | `nexar-ai/badas3-bench-ncap-crash-avoidance@v1.6-cvpr`, `results/<row>/score/ledger.jsonl`, twelve rows |
| environment | `env/crashbench-venv.lock`, CPython 3.10.12 |
| interpreter | CPython 3.10.12, python-build-standalone `20230726`, x86_64 Linux, sha256 in `env/python.json` |

The pinned commit is the one `results/SOURCE.md` in the snapshot copies the CSVs
from. It carries the step guards, so a row whose ledger lost the step at the
target instant aborts the run rather than being tabulated a step early, and it
is where upstream rewrote the six result files as one run of the scorer; before
that they were assembled from two runs and no environment reproduced them as
files, though every number in them was right.

`upstream/` is the scorer itself, copied verbatim from that commit at the
paths it has there: the entrypoint `scripts/ncap_bench_fixed_commit.py`, the
two scoring scripts it imports, the protocol scorer `redump/` runs, the
`badas_autonomy.evaluation.crash` package they pull in (nine files), the
`core.data` pose representations the pair scorer imports lazily (four files) and the certification grid
`docs/protocol/cafc_v12/ncap_certification_grid.csv`, which has no copy in
the snapshot. Beside the scorer sit the seven scripts of the CARLA renderer
`rerender/run.sh` runs (the 75° and 150° entrypoints and the five modules
they import), from the same commit. Twenty-seven files, each pinned by sha256
in `upstream/MANIFEST.json`; `check_upstream.py` refuses to run if any is
missing, edited or unlisted, and `rederive.sh`, `redump/run.sh` and
`rerender/run.sh` all start by calling it. It then assembles a scratch tree
with a copy of `upstream/`'s `scripts/`, `src/` and `docs/` and
the snapshot's `results/cells.json`, `results/rig_observability.csv` and
`scenarios/rigs/` at the places the entrypoints expect, so the code runs
unmodified and every input is a file the snapshot or this checkout ships. That is what keeps "the same protocol on the same population"
from being an assumption, and it is what makes the harness runnable by someone
with no access to the upstream repository.

## What it runs on

The ledgers are 1.84 GB (1.71 GiB), under `results/` on the HF mirror, and `--hf` points at the snapshot that holds them. They were copied there
from an internal S3 prefix, and the sha256 check is against that
prefix's inventory, so a mirror copy that drifted from the source fails the run.
Everything else the scorer reads is in this checkout or the snapshot: the
certification grid under `upstream/`, `cells.json` and `rig_observability.csv`
under the snapshot's `results/`, the rig files under `scenarios/rigs/`.

`env/crashbench-venv.lock` is the box venv the bench was scored in, frozen.
Only numpy, pandas, scipy and shapely are reached on this path; the file lists
the venv as it stands rather than a pruned reconstruction. There is no torch in
it, which is the "no GPU" claim made checkable.

The arm's three venvs (this one, the dump venv `../redump/env/gpu-venv.lock`
that `install_gpu_venv.sh` builds, and the render venv
`../rerender/env/carla-venv.lock`) are all CPython 3.10.12. `env/python.json` pins where that interpreter
comes from:

```bash
curl -fL -o py310.tar.gz https://github.com/astral-sh/python-build-standalone/releases/download/20230726/cpython-3.10.12%2B20230726-x86_64-unknown-linux-gnu-install_only.tar.gz
echo "a476dbca9184df9fc69fe6309cda5ebaf031d27ca9e529852437c94ec1bc43d3  py310.tar.gz" | sha256sum -c
mkdir -p ~/py310 && tar xzf py310.tar.gz -C ~/py310
export PATH="$HOME/py310/python/bin:$PATH"   # install_gpu_venv.sh looks for python3.10 here
python3.10 -m venv <venv dir>
```

`uv python install 3.10.12` draws from the same project and is an acceptable
alternative, unverified here; the tarball above is the reference.

## Last run

See `REDERIVATION.md`.
