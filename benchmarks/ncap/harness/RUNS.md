# Level 1 runs

## 2026-10-14, through `python -m badas3.bench.fetch`, Linux x86_64 (badas3 step 2a)

The snapshot was fetched from a fresh root by the one fetcher (`python -m badas3.bench.fetch ncap --meta-only`, `BADAS_BENCH_ROOT` set, the venv's python, no torch), which resolved the pinned tag to the pinned commit before downloading by that commit. The checkout is the step 2a PR branch, copied over as a git bundle.

| item | value |
|---|---|
| host | L4 dev workspace, Linux x86_64, CPU only |
| snapshot | `nexar-ai/badas3-bench-ncap-crash-avoidance` at `v1.3-cvpr`, commit `335e935c27cb7fb4c9ca0a540ac474bc227b5a7c`, meta-only (2.9 GB) |
| interpreter | CPython 3.10.12, the python-build-standalone asset `python.json` pins (sha256 checked), venv from `env/crashbench-venv.lock` |
| command | `benchmarks/ncap/harness/rederive.sh --hf <snapshot> --python <venv>/bin/python` |
| result | all six `fixed_commit_*` files byte-identical, "twelve rows at three offsets" |

Run once more on macOS arm64 (uv CPython 3.10.12, venv from the same lock) with the same result.
