# Re-run the K-way rows (public level 3, operator level 2)

Do the four `BADAS-3.0 + K-way` rows reproduce from the released weights? One GPU, this checkout's
`python -m badas3.eval run --task trajectory`, then a comparison. Two modes, by `--operator`:

- public (default): on the cuts you prepared from the official sources (`--bench <root>`, `recut/README.md`), compared
  with `golden.json` by the tier-D deltas of its `recut` block (`--compare hf`). A set not prepared is an error.
- `--operator`: on the same prepared cuts, compared with the shipped ledgers and predictions of the private snapshot
  (`--compare operator`). No mode downloads a cut.

Everything below describes the operator mode unless it says public.

The code is this checkout. The weights are `nexar-ai/badas-3.0` at tag `3.10.0`
(the weights the shipped rows ran, first released as 3.2.0), passed as `--revision`; `run.sh` checks `model.safetensors` against
the hash `golden.json` names. The clips are the ones `python -m badas3.eval prepare` wrote under `--bench`; the snapshot
compared with is the `public` block of `../harness/pins.json` (or, with `--operator`, the operator-only pins file, internal), and
its tag is resolved to its commit before any download, refusing a mismatch. Nothing is read from a results-repo checkout,
a release index or S3. Eight sets are in the grid; the audit runs the six public ones (24 cells). The
two Nexar sets are internal data and are not fetchable.

## Environment

The shipped rows ran in one venv, and outside it per-window minADE6 drifts by up to 0.5 m, so `run.sh` stops
unless the interpreter is that environment.

```bash
# CPython 3.10.12 from python-build-standalone 20230726 (sha256 in ../harness/env/python.json "kway")
A=cpython-3.10.12+20230726-x86_64-unknown-linux-gnu-install_only.tar.gz
curl -sSfL -o $A https://github.com/astral-sh/python-build-standalone/releases/download/20230726/cpython-3.10.12%2B20230726-x86_64-unknown-linux-gnu-install_only.tar.gz
echo "a476dbca9184df9fc69fe6309cda5ebaf031d27ca9e529852437c94ec1bc43d3  $A" | sha256sum -c -
mkdir -p py-kway && tar -xzf $A -C py-kway
PATH=$PWD/py-kway/python/bin:/usr/bin:/bin py-kway/python/bin/python3.10 -m venv venv-kway
venv-kway/bin/pip install --only-binary :all: -r benchmarks/future_trajectory/harness/env/kway-venv.lock
venv-kway/bin/pip install --only-binary :all: --no-deps --force-reinstall nvidia-cudnn-cu12==9.10.2.21
venv-kway/bin/pip check
```

The second `pip install` is not optional: `nvidia-cudnn-cu12` and `-cu13` both write `nvidia/cudnn/`, and the
lock's header explains why the cu12 files must be the last ones installed. The lock pins `charset-normalizer`
3.4.9, not the 3.4.8 of the venv that ran the rows: PyPI has yanked 3.4.8, and the package is not on the numeric
path. The header of the lock has the 3.4.8 wheel's sha256. The proof below was made in a venv built from this
file.

## Run

Launch without the login profile of the box: a DLAMI profile puts a newer cuDNN on `LD_LIBRARY_PATH`. The
pinned interpreter goes on `PATH` (the bare `python3.10` of the system is another build), and `TMPDIR` and
`CUDA_VISIBLE_DEVICES` are passed, because `env -i` drops them.

```bash
env -i HOME=$HOME PATH=$PWD/py-kway/python/bin:/usr/bin:/bin TMPDIR=<scratch>/tmp CUDA_VISIBLE_DEVICES=0 \
  bash --noprofile --norc -c 'benchmarks/future_trajectory/rerun/run.sh --python venv-kway/bin/python \
    --bench <bench> --work <scratch>/work --operator --compare operator --repeat nuscenes:head'
```

Public mode, on your own cuts (no `--operator`; the cuts are `<bench>/<set>/` from `python -m badas3.eval prepare <adapter> --set <set> --out <bench>`):

```bash
env -i HOME=$HOME PATH=$PWD/py-kway/python/bin:/usr/bin:/bin TMPDIR=<scratch>/tmp CUDA_VISIBLE_DEVICES=0 \
  bash --noprofile --norc -c 'benchmarks/future_trajectory/rerun/run.sh --python venv-kway/bin/python \
    --bench <bench> --work <scratch>/work --compare hf --repeat nuscenes:head'
```

`<scratch>/tmp` must exist. An HF token, when one is needed (operator mode), comes from `HF_TOKEN`, `HF_TOKEN_PATH` or the cached
login under `$HOME`; it is never printed. Public mode reads the public dataset repo and `nexar-ai/badas-3.0`, no token needed. About 6 GB of disk: the weights cache (3.9 GB), the six public cuts, the outputs and the HF
snapshot (`predictions.tar` is 1 GB). `run.sh --help` lists the options (`--sets`, `--rows`, `--bench`).

What it does, in order:

| step | what |
|---|---|
| environment | every package `kway-venv.lock` names is checked against the venv; CPython equals `python.json` "kway"; `LD_LIBRARY_PATH` and `LD_PRELOAD` are unset |
| cuDNN guard | `benchmarks/ncap/redump/env/check_cudnn.py` loads cuDNN in the venv and refuses unless torch reports the lock's 9.10.2.21 and every mapped `libcudnn` is under the venv. The measurement is `cudnn.json` |
| pins | the dataset tag resolves to `hf_dataset_commit`; `model.safetensors` is the shipped file; `badas3` imports from this checkout |
| sets | nothing is fetched; a set missing under `--bench` stops the run |
| run | per set and row: `--dtype bf16 --batch-size 8`, speed source per row, `--past-pose` for the ego-history row |
| compare, public (`--compare hf`) | `rescore_check.py --rerun --recut`: each cell mean against `golden.json`, within `recut.tier_d` (and `tier_d_top1`) deltas; no ledgers, so no per-window numbers and no byte comparison |
| compare, operator (`--compare operator`) | `rescore_check.py --operator --rerun`: every window and every metric of the ledgers equal to the shipped ones (`|diff|` = 0), every summary metric equal to `golden.json`; then `predictions.jsonl` against `predictions.tar`, byte for byte. A cell that is not exact passes as WITHIN TOLERANCE when every cell mean is within `golden.json` `rerun.tolerance` over the same windows: 1 cm or 2 % of the cell mean, whichever is larger (operator mirror, from `v1.22-cvpr` on) (the same environment on another GPU generation than the cell's, `rerun.machines`); its predictions are then not required to be byte-identical |
| repeat (`--repeat S:R`) | the cell once more; max `|diff|` 0 and identical predictions |
| fetch only (`--fetch-only`) | the dataset tag is checked against its pinned commit, the sets are checked to be prepared and, with `--compare`, the comparison snapshot is fetched by `python -m badas3.bench.fetch trajectory` (`--operator` for the private repo), and the script stops before the environment check, the weights and every model step; `--python` then needs only `huggingface_hub` |

It exits 1 on any difference. `--compare <dir>` takes a directory of shipped ledgers instead and compares
ledgers only. The recut driver calls this script for tier D as
`run.sh --python <py> --bench <root> --work <dir> --sets <set>`; it needs no other option.

Outputs under `<work>/out/`: `results/` as `badas3.eval` writes them, `results_local/` under the names
`golden.json` cites, `environment.json`, `cudnn.json`, `compare.json`, `repeat.json`.

## Runs

Each run record (internal, not in the public tree) holds `environment.json` (versions, GPU, driver, lock hash, the checkout, `TMPDIR`,
`CUDA_VISIBLE_DEVICES`, the command), `cudnn.json`, `compare.json` (24 cells), `repeat.json`, `predictions.txt`
(the byte comparison) and `README.md` (what the run saw).

| run | box | checkout | cells | ledgers and summaries vs shipped | `predictions.jsonl` vs shipped | repeat | wall time |
|---|---|---|---:|---|---|---|---|
| L4, 2026-10-13 | L4 (driver 570.172.08), torch 2.10.0+cu128, cuDNN 9.10.2.21 (91002) from the venv | `faf72b2` (badas3 3.6.0) | 24 | 24/24 equal, max \|diff\| 0, 60/60 summary keys each | 24/24 byte-identical | nuscenes camera v0: 272/272, max \|diff\| 0, predictions identical | 52 min 35 s |
