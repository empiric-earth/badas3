# DCA-Bench external planners from the public clips

The seven external rows of DCA-Bench (Alpamayo-R1, Alpamayo 1.5, Alpamayo 2 Super, Qwen-Drive SFT and RL, SimWAM SFT and
RL) are run on inputs cut from the public Kaggle clips, the same clips the BADAS-3.0 rows read, for the 100 incidents and
their twins (`../twins/`). Their plans are shipped in the dataset repo (incidents under `public_2026-11-18/plans/`, twins
under `twins_2026-11-18/plans/`), so every external number re-scores on CPU (`../harness/rederive.sh`); this folder
re-runs the planners themselves.

## 1. Stage the inputs (`stage_kaggle.py`, CPU)

```bash
python -m badas3.eval fetch dca --raw RAW --set dca            # Kaggle test videos + the reconstructions
python -m badas3.eval fetch dca --raw RAW --set dca_twins
python benchmarks/dca/external/stage_kaggle.py --raw RAW --set dca       --out STAGE_INC
python benchmarks/dca/external/stage_kaggle.py --raw RAW --set dca_twins --out STAGE_TWIN
```

Run with the GPU venv's python (`benchmarks/ncap/redump/env/`). Each planner reads one front camera:

| planner | frames | history |
|---|---|---|
| Alpamayo R1, 1.5, 2 Super | t - 0.3, -0.2, -0.1, 0 s, 576 x 320 | 16 poses at 10 Hz |
| Qwen-Drive | t - 1.5, -1.0, -0.5, 0 s, 1280 x 720 (the front frame fills the two side slots) | the same |
| SimWAM | the cut frame, 1280 x 720 | velocity and acceleration from the same poses |

Each instant is mapped to a Kaggle position by linear interpolation between the window's 16 positions in the metadata
layer (`ids/dca.kaggle.tsv`, `ids/dca_twins.kaggle.tsv`; BADAS-3.0's input frames), on the half-frame grid, so the cut
frame is the one BADAS-3.0 sees. Frames are decoded, blended and undistorted exactly as `prepare dca` does them. The
poses come from the reconstruction's ego track, in the cut's frame. `STAGE/staged.json` records every frame's position
and the sha256 of each decoded frame and written JPEG; the dataset repo carries the same file for each set
(`public_2026-11-18/external_stage.json`, `twins_2026-11-18/external_stage.json`) to compare against.

## 2. Run the planners (`run.sh`, one GPU)

```bash
bash benchmarks/dca/external/run.sh --stage STAGE_INC --out RUN_INC \
    --alpamayo-python <alpamayo env>/bin/python --a2s-python <alpamayo2 env>/bin/python --a2s-src <NVlabs/alpamayo2 checkout> \
    --qwen-python <qwen-drive env>/bin/python --simwam-python <simwam env>/bin/python --models <dir for SimWAM's Wan models>
```

and the same with `STAGE_TWIN`. `--rows` runs a subset (`r1 r15 a2s qwen_sft qwen_rl simwam_sft simwam_rl`). Every
checkpoint is fetched from the Hugging Face Hub at the commit `pins.json` names; Alpamayo 2 Super needs a GPU with about
78 GiB free. The code that drives the planners is the pinned planning code vendored under `../harness/upstream/`
(`scripts/dump_predictions_*_ncap.py` and the adapters they load), checked against its `MANIFEST.json` before it runs.
`run.sh` writes `RUN/dumps/<row>.parquet` and `RUN/plans/<uuid>/<row id>.npy`, the dataset repo's layout.

Settings, those of every published external DCA row: one front camera; seed 0; Alpamayo six samples per window (the
six draws of its rows); SimWAM 20 inference steps; Qwen-Drive direct planning with SDPA attention.

## Environments (`env/`)

Each planner runs in its own environment, as its authors ship it; `env/<name>.lock` lists each one as it ran here
(`pip freeze`), and `pins.json` names the code and checkpoint revisions:

| lock | planners | Python, torch, transformers | planner code |
|---|---|---|---|
| `alpamayo.lock` | Alpamayo-R1, Alpamayo 1.5 | 3.12, 2.8.0, 4.57.1 | NVlabs/alpamayo `4b96c546`, NVlabs/alpamayo1.5 `36aeb4c5` |
| `alpamayo2_super.lock` | Alpamayo 2 Super | 3.12, 2.8.0+cu128, 4.57.1 | NVlabs/alpamayo2 `59776920` (`--a2s-src`) |
| `qwen_drive.lock` | Qwen-Drive SFT, RL | 3.12, 2.8.0+cu128, 5.14.1 | QwenLM/Qwen-Drive-1.0 `28091c15` |
| `simwam.lock` | SimWAM SFT, RL | 3.10, 2.7.1+cu128, 4.49.0 | H-EmbodVis/SimWAM `68b426c1` |

## Reproducibility

The planners sample (diffusion and flow-matching heads, Alpamayo's six draws) under seed 0. A check on 10 incidents
(2026-11-19, `../harness/RUNS.md`): staging them again from the Kaggle download gave every frame and JPEG byte for byte,
and re-running Alpamayo-R1, Qwen-Drive SFT and SimWAM SFT on another A100 gave every plan array byte for byte. Across
GPU models or library builds a sampled planner's plans can differ; the published numbers are the shipped plans scored
on CPU, which `rederive.sh` reproduces byte for byte.

## History

Until badas3 3.13.1 the external rows were dumped from the internal clips the reconstructions were made from (incidents
2026-10-08, `external_2026-10-08/` in the dataset repo; twins 2026-11-02, `twins_2026-11-18/internal/`) and published as
re-score-only. From 3.14.0 every model row of DCA-Bench reads the public clips.
