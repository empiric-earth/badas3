# Examples

Nine notebooks, in reading order, committed without outputs. Each one runs top to bottom on one GPU in a minute or two,
on Google Colab or in your own environment, against the Nexar sample clip in `data/` or one PhysicalAI-AV clip that the
notebook downloads with your own access (below).

| notebook | what you learn | Colab | GPU / CPU | time |
|---|---|---|---|---|
| [01_quickstart](01_quickstart.ipynb) | load the model and processor, one forward pass, every output explained, the frame convention | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/01_quickstart.ipynb) | GPU or CPU | 0.5 min (CPU: 2 min) |
| [02_speed_sources](02_speed_sources.ipynb) | the ladder of sensor dependence: speed head, few-shot calibration, sensor; saving the calibration as a source profile | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/02_speed_sources.ipynb) | GPU | 1 min |
| [03_long_trajectories](03_long_trajectories.ipynb) | the stitcher: from 2 s windows to a 20 s trajectory without GPS or IMU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/03_long_trajectories.ipynb) | GPU | 0.5 to 1 min |
| [04_streaming_and_risk](04_streaming_and_risk.ipynb) | real-time use: frame ring, risk timeline with the production smoother, snapshots before a collision | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/04_streaming_and_risk.ipynb) | GPU | 0.5 to 1 min |
| [05_deployment](05_deployment.ipynb) | warm once, run many: compiled PyTorch vs TensorRT, agreement and latency | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/05_deployment.ipynb) | GPU | 1 to 5 min (the compile; TensorRT cells skipped without an engine) |
| [06_evaluation](06_evaluation.ipynb) | rebuild a miniature benchmark set, score it, assemble a golden file | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/06_evaluation.ipynb) | GPU | 0.5 to 1 min |
| [07_finetune_a_head](07_finetune_a_head.ipynb) | fine-tune one task head with `badas3.training` and round-trip the result through `from_pretrained` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/07_finetune_a_head.ipynb) | GPU | 1 to 1.5 min |
| [08_video_overlay](08_video_overlay.ipynb) | the canonical video overlay: camera next to a heading-up map with the assembled trail, futures, speed and risk; inference session, pure `render_frame`, whole-clip render, the causal streaming form | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/08_video_overlay.ipynb) | GPU | 1.5 to 2 min |
| [09_where_the_risk_comes_from](09_where_the_risk_comes_from.ipynb) | where the collision risk comes from: the risk-head heatmap (three methods), the hazardous road user segmented automatically, the drawing and the `python -m badas3.hazard` CLI | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/09_where_the_risk_comes_from.ipynb) | GPU | about 1 min (the segmenter downloads once, about 180 MB) |

Times are measured 2026-11-13 in a Colab-equivalent environment (Python 3.13, torch 2.14.1+cu130, transformers 5.22.1,
numpy 2.4, the package installed exactly as the setup cell does) on one shared B200, in bfloat16 and in float32 (the
precision a T4 gets), with the model already downloaded (3.9 GB, once per runtime). A T4 is a slower GPU: expect
several times these numbers there. Peak memory in the same runs: at most 9 GB of GPU memory (07; the others 2 to 8 GB)
and 9 GB of host RAM (01 on the CPU; on a GPU at most 8 GB), inside a T4's 15 GB and the 12.7 GB of RAM of Colab's free
tier. The CPU time is one modern server core (about 25 s per forward pass); Colab's CPU runtime is slower.

## Before the first run: Hugging Face access

The model `empiricearth/badas-3.0` is gated: accept its terms on the [model page](https://huggingface.co/empiricearth/badas-3.0)
with your Hugging Face account and create a read token. Notebooks 01, 02, 03, 05, 06 and 07 also read one clip of the
gated NVIDIA dataset (below): accept its licence with the same account.

## On Google Colab

Open a notebook with its badge, pick a GPU runtime (*Runtime > Change runtime type > T4 GPU*), add your token as a
Colab secret named `HF_TOKEN` (key icon in the left bar) with notebook access, and run all cells. The first code cell
clones the release tag of this repository, installs `badas3` from it without touching Colab's PyTorch, moves into
`examples/`, logs in with the secret (or asks for the token) and downloads the NVIDIA clip where the notebook needs it.
On a T4, which has no bfloat16, the notebooks run in float32; on an A100, L4 or H100 in bfloat16.

## In your own environment

```bash
pip install -e ".[examples]"                    # badas3 + jupyter, matplotlib, pandas
hf auth login                                   # or export HF_TOKEN=...
export BADAS3_MODEL=empiricearth/badas-3.0          # or a local directory with model.safetensors
jupyter lab examples/
```

Open a notebook and pick the kernel of the environment where you installed `badas3`; the setup cell then installs
nothing. Every notebook reads `BADAS3_MODEL` (default `empiricearth/badas-3.0`) and runs on the GPU when there is one. To
execute them all from the command line:

```bash
cd examples && for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

`badas3_viz.py` holds the plotting helpers all notebooks share, so figures look the same everywhere.
Notebook 08 writes its session and overlay video to `examples/outputs/` (ignored by git); 05, 06 and 07 write their
engines, prepared sets and checkpoints under `$BADAS3_WORK` (default: a `badas3_examples` folder in the system temp
directory).

## Sample data

One short clip ships with the repository:

- `data/nexar_collision_sample/`: a 13 s excerpt of a Nexar dashcam video from the public Nexar
  Collision Prediction dataset (Kaggle challenge), ending 3 s after a labelled near-miss.

Notebooks 01, 02, 03, 05, 06 and 07 read a PhysicalAI-AV clip from `data/physicalai_sample/`. It is
not shipped: it is downloaded from NVIDIA's official repository with your own access. Accept the
[NVIDIA Autonomous Vehicle Dataset License Agreement](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/blob/main/LICENSE.pdf)
on the gated HF dataset
[nvidia/PhysicalAI-Autonomous-Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
with your own account (HF login or `HF_TOKEN`), then fetch one clip (about 15 MB, read out of the dataset's zips):

```bash
python examples/sample_data.py --fetch
```

It writes the four files the notebooks read (the folder is git-ignored):

- `front_wide.mp4`: the clip's `camera_front_wide_120fov` video.
- `frame_timestamps.parquet`: the video's frame timestamps, column `timestamp` in microseconds.
- `egomotion.parquet`: the clip's egomotion label (`timestamp`, `x`, `y`, `qz`, `qw`).
- `README.json`: with a `source` string of the form `clip <uuid>, ...` (notebooks 06 and 07 read the uuid).

The setup cell of each of these notebooks runs the same fetch (`sample_data.ensure_sample()`) when the folder is empty,
and stops with what to do when your token has no access to the dataset.

The Nexar folder's `README.json` records the exact source, licence and processing.
