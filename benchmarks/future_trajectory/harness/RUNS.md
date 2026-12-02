# Level 1 runs

> 2026-10-14: the operator snapshot repo, then called `nexar-ai/badas3-bench-future-trajectory`, was renamed; tags and commits did not change. The records below say "the private operator repo" for it.

## 2026-10-13, the real `v1.15-cvpr` snapshot, Linux x86_64

The release proof. The snapshot is `nexar-ai/badas3-bench-future-trajectory` at `v1.15-cvpr`, `dataset_info().sha` `692eb0beaeab5394b8cd41ea3a474c2a1bf6207b`, downloaded with `golden.json`, `results.tar`, `predictions.tar` and `data/*/*.manifest.parquet` only. The checkout is at `0b78925`, shipped to the box as a git bundle. No results-repo checkout, no S3, `HF_HUB_OFFLINE=1`.

| item | value |
|---|---|
| host | L4 dev workspace, Linux x86_64, CPU only |
| interpreter | CPython 3.10.19, the python-build-standalone `20260211` asset `python.json` pins, sha256 checked |
| venv | `harness/env/rescore-venv.lock`, `pip check` clean |
| command | `rescore_check.py --hf <snapshot> --cache <dir> --predictions` |
| pins | snapshot matches `pins.json` (sha256 of `golden.json`, `results.tar`, `predictions.tar`); vendored `bench.py` matches `MANIFEST.json` |
| result | `78/78 cells re-score to golden.json at 3 dp from their ledgers`, exit 0 |

The per-cell report (ledger match, window count, float16 worst deviation) is identical to the macOS run below, to the last bit.

## 2026-10-13, the same snapshot, macOS arm64 (earlier run)

The release proof of the level 1 tooling from a snapshot and this checkout alone. The snapshot is `nexar-ai/badas3-bench-future-trajectory` at `v1.15-cvpr`, `dataset_info().sha` `692eb0beaeab5394b8cd41ea3a474c2a1bf6207b`, downloaded with `golden.json`, `results.tar`, `predictions.tar` and `data/*/*.manifest.parquet` only. No results-repo checkout, no S3, `HF_HUB_OFFLINE=1`.

| item | value |
|---|---|
| host | macOS, arm64  |
| interpreter | CPython 3.10.19, python-build-standalone macOS arm64 build (`uv python install 3.10.19`), not the Linux x86_64 asset `python.json` pins; version and project are the same |
| venv | `harness/env/rescore-venv.lock`, `pip check` clean |
| command | `rescore_check.py --hf <snapshot> --predictions` |
| pins | snapshot matches `pins.json` (sha256 of `golden.json`, `results.tar`, `predictions.tar`); vendored `bench.py` matches `MANIFEST.json` |
| result | `78/78 cells re-score to golden.json at 3 dp from their ledgers`, exit 0 |

With `--predictions` the worst float16 deviation per row, in mm, rounded up to 0.1, equals the tolerance the results repo's README states for every row (camera v0 0.7, few-shot v0 18.7, sensor v0 1.1, ego history 1.5, K-way camera v0 1.6, few-shot v0 1.2, sensor v0 2.0, ego history 1.2, A2S 1.3, Alpamayo R1 9.3, Alpamayo 1.5 1.9, Qwen-Drive sft 1.0 and rl 1.6).

## 2026-10-14, through `python -m badas3.bench.fetch`, Linux x86_64 (badas3 step 2a)

The snapshot was fetched from a fresh root by the one fetcher (`python -m badas3.bench.fetch trajectory --operator --include golden.json --include results.tar --include predictions.tar --include 'data/*/*.manifest.parquet'`, `BADAS_BENCH_ROOT` set, the venv's python, no torch), which resolved the pinned tag to the pinned commit before downloading by that commit. The checkout is the step 2a PR branch, copied over as a git bundle.

| item | value |
|---|---|
| host | L4 dev workspace, Linux x86_64, CPU only |
| snapshot | the private operator repo at `v1.15-cvpr` (the `operator` block), commit `692eb0beaeab5394b8cd41ea3a474c2a1bf6207b` |
| interpreter | CPython 3.10.19, the python-build-standalone asset `python.json` pins (sha256 checked), venv from `harness/env/rescore-venv.lock` |
| command | `rescore_check.py --hf <snapshot> --cache <scratch dir>` |
| result | `78/78 cells re-score to golden.json at 3 dp from their ledgers`, exit 0 |

Run once more on macOS arm64 (uv CPython 3.10.19, venv from the same lock) with the same result.
