# Euro NCAP crash avoidance: audit a release

This folder re-derives the NCAP crash-avoidance numbers from what Hugging Face ships. Nothing here reads a GitHub checkout of the results repo or any S3 path. The inputs are one snapshot of `nexar-ai/badas3-bench-ncap-crash-avoidance`, a pinned tag, and this checkout.

The bundle is this repo at a tag plus the dataset repo at a tag, plus the model repo at a revision. Three identities name it, and the dataset tag has a fourth value, the commit it resolves to:

| identity | value | where it is pinned |
|---|---|---|
| `badas3` tag | `3.14.0` | the tag you cloned (`pyproject.toml` version, `git describe --tags --exact-match`); the dataset card must name it |
| dataset tag | `v1.6-cvpr` | `harness/pins.json`, `redump/run.sh`, `rerender/run.sh`, this README |
| dataset commit | `4e0682b7c2c65ccf3b88ea472553ef28d5bc6f54` | `harness/pins.json` (`hf_dataset_commit`); `redump/run.sh` and `rerender/run.sh` stop when the tag no longer resolves to it |
| model weights revision | `3.10.0` (`nexar-ai/badas-3.0`, the 3.2.0 weights; `model.safetensors` sha256 `ef0e12517cbe...`) | `harness/pins.json` (`weights_revision`, `weights_sha256`), `redump/run.sh`, `rerender/run.sh`, `redump/env/install_gpu_venv.sh`; checked before loading |

Resolve the dataset tag to its commit with `HfApi().dataset_info("nexar-ai/badas3-bench-ncap-crash-avoidance", revision="v1.6-cvpr").sha`. Do not use `list_repo_refs`: for an annotated tag it returns the tag object id, which is not the commit.

The dataset card at the pinned commit matches this table: the same `badas3` tag, the same dataset tag, and the weights as `nexar-ai/badas-3.0` at tag `3.10.0` with the sha256 above. A mismatch fails level 0.

`golden.json` in the dataset repo carries `"version": "v1.9-cvpr"`. That is the release name of the results repo the tables were first built in, a separate namespace from the dataset tag. The dataset tag above is the one to use.

## Get the snapshot

```bash
export BADAS_BENCH_ROOT=/data/badas3_bench
python -m badas3.bench.fetch ncap --meta-only
```

Run it from the root of this checkout with the crashbench venv's python (`harness/env/crashbench-venv.lock`), which pins `huggingface_hub`; the fetcher imports no torch. It takes the repo, tag and commit from `harness/pins.json`, stops unless the tag resolves to `hf_dataset_commit`, downloads that commit, and prints the snapshot directory, `$BADAS_BENCH_ROOT/_hf/badas3-bench-ncap-crash-avoidance`. Below, `<snapshot>` means that directory. `--meta-only` skips the frame tars and still downloads the twelve scoring ledgers (1.84 GB) that level 1 needs, along with `scenarios/*.tar` and `predictions/**`: 3.0 GB in all, as measured in clean-room run 3 at `v1.3-cvpr`. `--set <name>` fetches one frame set; no flag fetches everything and unpacks the tars under `$BADAS_BENCH_ROOT`. `--revision <tag> --expect-commit <40-hex>` fetch another tag, checked against that commit.

The scripts read `<snapshot>/results/` (`cells.json`, `rig_observability.csv`, `s3_file_sha256.txt`, `frozen_thresholds.json`, `fixed_commit/`, the ledgers) and `<snapshot>/scenarios/rigs/`. Levels 2 and 3 also fetch frame tars into the same directory.

## The three levels

| level | question | cost | command |
|---|---|---|---|
| 1. rederive | do the shipped ledgers give the shipped fixed-commit tables byte for byte | CPU, about four minutes | `bash benchmarks/ncap/harness/rederive.sh --hf <snapshot> --python <crashbench venv>/bin/python` |
| 2. redump | does the released model on the shipped frames give the shipped ledgers | one GPU, about 25 GB | `bash benchmarks/ncap/redump/run.sh --hf <snapshot> --gpu-python <torch venv>/bin/python --cb-python <crashbench venv>/bin/python` |
| 3. rerender | does a fresh CARLA render of a sample of pairs give the shipped frames and verdicts | one GPU, CARLA 0.9.16 | `bash benchmarks/ncap/rerender/run.sh --hf <snapshot> --carla <CARLA_0.9.16> --carla-python <carla venv>/bin/python --gpu-python <torch venv>/bin/python --cb-python <crashbench venv>/bin/python` |

Level 1 passes only when every file is byte-identical. Levels 2 and 3 are judged against the observed spread in `envelope.json`, because a GPU redump and a CARLA render do not repeat bit for bit across machines. Each README says what was measured and how.

## The data and its licence

Every pixel of this bench is ours: Vector's OpenSCENARIO NCAP scenarios (`github.com/vectorgrp/OSC-NCAP-scenarios` at `15365d18`, Mozilla Public License 2.0) expanded into crash/no-crash twins by our generator, replayed in esmini 3.7.2 and rendered by us in CARLA 0.9.16. MPL-2.0 permits redistributing the scenario files and modified versions of them in source form under the same licence, so the catalogue derived from them (`scenarios/catalogue.tar`) stays hosted, with the attribution in `NOTICE`; the renders, stage and results are Nexar's. The dataset adapter `badas3.eval.datasets.ncap` (`python -m badas3.eval fetch|prepare ncap`) reads the mirror at the pinned commit, checks each file against `badas3/eval/datasets/ids/ncap.sources.tsv` and lays out the set `--task ncap` reads; level 3 regenerates the pixels from the catalogue, so no number depends on the hosted renders being taken on trust.

## Layout

- `harness/`: level 1, the pins, the interpreter and environment locks, and `upstream/`, the upstream scorer, vendored here at one pinned commit with sha256 manifests. `check_upstream.py` refuses to run unless all files in `upstream/` match `upstream/MANIFEST.json`.
- `redump/`: level 2.
- `rerender/`: level 3.

## Environments

Three venvs, all CPython 3.10.12. `harness/env/` has the scoring lock and the interpreter pin. `redump/env/` has the dump lock and the script that builds it. `rerender/env/` has the CARLA lock. `harness/README.md` shows how to get the interpreter.

## Not here

`redump/diagnostic/` (determinism reruns, Monte Carlo) is analysis, not a reproduce path. It stays in the internal results repository.
