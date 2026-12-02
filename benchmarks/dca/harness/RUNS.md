# Level 1 runs

## 2026-10-13, staged tree, macOS arm64 (before the dataset cut)

Proof that `rederive.sh` reproduces the five result files from a snapshot alone. The snapshot is the `v1.0-cvpr` tree of `nexar-ai/badas3-bench-dca` (commit `1134c3311b0883fe63ff93caf136971d4fcc578b`) without videos, plus the nine files the dataset cut will add at its top level, laid out as the cut will publish them. `hf_dataset_commit` was still the placeholder, so the run used `--staged`; without the flag the script stops, which was checked.

| item | value |
|---|---|
| host | macOS 15.7.3, arm64 |
| interpreter | CPython 3.10.12 (`uv venv --python 3.10.12`), numpy 2.2.6, pandas 2.3.3, shapely 2.1.2, as `benchmarks/ncap/harness/env/crashbench-venv.lock` |
| scorer | the vendored upstream scorer at `bec81a2c3a025ebe993b4a4bea529bf292ed40ff`, 11 files match `MANIFEST.json` |
| inputs | 5 pinned files and 1,200 listed inputs match, 0 differ |
| result | all five result files byte-identical to `pins.json` and to the staged `results/` |

Rows: full brake 98, BADAS-3.0 K-way 54, recorded human 45, BADAS-3.0 32, Alpamayo R1 20.00, A2S 19.50, Qwen-Drive rl 12, Qwen-Drive sft 12, SimWAM sft 12, Alpamayo 1.5 11.33, SimWAM rl 11.

## 2026-10-13, the real `v1.1-cvpr` snapshot, macOS arm64

The release proof. The snapshot is `nexar-ai/badas3-bench-dca` at `v1.1-cvpr`, `dataset_info().sha` `5ab09fbd3886e9a1a026c3dde5063cb28b541e12`, downloaded without `*.mp4`, external assets, dumps and slices. No `--staged`: that flag no longer exists.

| item | value |
|---|---|
| host | macOS, arm64 |
| interpreter | CPython 3.10.12, numpy 2.2.6, pandas 2.3.3, shapely 2.1.2 |
| command | `benchmarks/dca/harness/rederive.sh --hf <snapshot> --python <venv>/bin/python` |
| result | `summary.csv`, `summary.json`, `scores.csv`, `external/summary.csv` and `external/per_draw.csv` identical |

`all five result files are byte-identical: eleven rows over 100 clips`. The same command was run again after the pre-cut scaffolding was removed from the script (3.6.0), with the same result.

## 2026-10-14, through `python -m badas3.bench.fetch`, Linux x86_64 (badas3 step 2a)

The snapshot was fetched from a fresh root by the one fetcher (`python -m badas3.bench.fetch dca --meta-only`, `BADAS_BENCH_ROOT` set, the venv's python, no torch), which resolved the pinned tag to the pinned commit before downloading by that commit. The checkout is the step 2a PR branch, copied over as a git bundle.

| item | value |
|---|---|
| host | L4 dev workspace, Linux x86_64, CPU only |
| snapshot | `nexar-ai/badas3-bench-dca` at `v1.1-cvpr`, commit `5ab09fbd3886e9a1a026c3dde5063cb28b541e12`, without videos and external assets |
| interpreter | CPython 3.10.12, the python-build-standalone asset `python.json` pins (sha256 checked), venv from `benchmarks/ncap/harness/env/crashbench-venv.lock` |
| command | `benchmarks/dca/harness/rederive.sh --hf <snapshot> --python <venv>/bin/python` |
| result | `summary.csv`, `summary.json`, `scores.csv`, `external/summary.csv` and `external/per_draw.csv` identical: "all five result files are byte-identical: eleven rows over 100 clips" |

Run once more on macOS arm64 (uv CPython 3.10.12, venv from the same lock) with the same result.

## 2026-11-18/19, the twins and the external rows from the public clips, Linux x86_64 (before the `v1.4-cvpr` cut)

Proof that every row of DCA-Bench, incidents and twins, reproduces from public data. The snapshot is `v1.3-cvpr`
(`7358f3f2`) plus the files the cut adds (`public_2026-11-18/`, `twins_2026-11-18/`, `twins_SHA256SUMS`,
`results/twins/`), laid out as the cut will publish them; `pins.json` `inputs` still name `v1.3-cvpr`, whose tag check
passes because every file of it is unchanged.

| item | value |
|---|---|
| host | Linux x86_64, A100-SXM4-80GB |
| scoring interpreter | CPython 3.10.12, numpy 2.2.6, pandas 2.3.3, shapely 2.1.2, as `crashbench-venv.lock` |
| GPU interpreter | CPython 3.10.12, torch 2.6.0+cu124, cuDNN 9.1.0, numpy 2.2.6, opencv-python-headless 5.0.0.93, as `gpu-venv.lock` |
| level 1 | `rederive.sh`: the five incident files identical; 3,119 twin inputs and the two Kaggle label files (fetched from `nexar-ai/nexar_collision_prediction` at the pinned revision) match; `selection.csv`, `per_window.csv`, `summary.csv`, `summary.json` identical |
| BADAS-3.0, clean room (88 twins, 2026-11-18) | `git archive` of the twins commit; a new RAW (`fetch dca --set dca` and `--set dca_twins`); `prepare`: frame arrays 100/100 and 88/88 equal the pins; `run --task dca` (56 and 32 of 100) and `--stages dump` on the twins on another GPU; `select_twins.py` and `score_pairs.py` byte-identical to the pins of that commit |
| BADAS-3.0, 89 twins | `prepare dca --set dca_twins` again: 88 of 89 frame arrays equal to the 88-twin pins, the 89th (`49cb2ea1`) pinned |
| external planners | `stage_kaggle.py` again on 10 incidents: every frame and JPEG sha256 equal to the production staging; `run.sh --rows "r1 qwen_sft simwam_sft"` on another A100 (GPU 0; production GPUs 7, 6, 5): 30 of 30 plan arrays byte-identical |
| the paper's table | `score_pairs.py` with the 93-twin selection of 2026-11-02, the internal twin plans (`twins_2026-11-18/internal/plans/`) and the 2026-10-08 incident plans: every rate within 5e-5 of the submitted `dca_twins.json` |

Twins: 89 of 100. Pairs passed: BADAS-3.0 K-way 39.3 %, head's own pick 20.2 %, Alpamayo R1 18.2 %, A2S 14.2 %,
Alpamayo 1.5 9.9 %, Qwen-Drive sft 7.9 %, full brake 6.7 %, Qwen-Drive rl 6.7 %, SimWAM sft 1.1 %, SimWAM rl 0.0 %;
recorded driver 44.9 %.
