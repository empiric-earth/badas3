# Re-render: fresh CARLA frames against the shipped ones, for BADAS-3.0 3.2.0

`../harness/` reproduces the table from the shipped ledgers and `../redump/` the ledgers
from the shipped frames. This folder asks the question under both: what a fresh render of
the scenarios is worth. It renders a sample of the pairs again with the pinned renderer,
dumps 3.2.0 on the fresh frames through the HF package, scores them with the vendored
scorer, and compares frames and verdicts with what shipped. The recorded finding is that a
fresh render does not reproduce the shipped frames, and by how much, as the spread over every
render on record; the arm README states it, every number read from `rerender_check.json` and
the internal run records.

```bash
benchmarks/ncap/rerender/run.sh --hf <snapshot> --carla <CARLA_0.9.16> \
    --carla-python <carla venv>/bin/python --gpu-python <torch venv>/bin/python --cb-python <crashbench venv>/bin/python
```

`--hf` is the HF snapshot directory. The fetch stage downloads what is missing into it: the `results/` metadata, `scenarios/rigs/`, the catalogue and stage tars, the dashcam tars and the shipped scores of the two rows. Without `--hf` the snapshot goes to `<work>/hf`.

## What it needs

- **This repo.** The renderer (seven scripts) and the scorer are vendored under
  `../harness/upstream/` from the upstream scorer at the pinned commit, each file pinned by
  sha256 in `MANIFEST.json`; `run.sh` refuses to start a stage unless they match. No other
  Nexar repo is cloned or read.
- **The HF mirror** `nexar-ai/badas3-bench-ncap-crash-avoidance` at `v1.6-cvpr`: the
  scenario catalogue (esmini logs), the stage, the shipped frames, clips and ledgers of the
  sampled pairs.
- **The HF package** `nexar-ai/badas-3.0` at tag `3.10.0` (the 3.2.0 weights, sha256-checked), the model, dumped by
  `badas3.eval run --task ncap` (`../redump/run.sh` calls the same task).
- **Vector's OpenSCENARIO set** `vectorgrp/OSC-NCAP-scenarios`, public, cloned at
  `15365d18`: the junction road (`xodr`) the four junction pairs of the sample are anchored on.
  It is the one thing fetched from outside HF; the commit is pinned in `run.sh` and checked
  after the clone.
- **CARLA 0.9.16**, the URL the
  [carla-simulator/carla 0.9.16 release notes](https://github.com/carla-simulator/carla/releases/tag/0.9.16)
  link:

  ```bash
  curl -L -o CARLA_0.9.16.tar.gz https://downloads.carlasim.com/Linux/CARLA_0.9.16.tar.gz
  echo "09e3ebb28df17962f0c997e66f4b914ad5ea6f1d6a6dbbf13c9f87eb38346d57  CARLA_0.9.16.tar.gz" | sha256sum -c -
  # macOS: shasum -a 256 -c - in place of sha256sum -c -
  mkdir -p <CARLA_0.9.16>
  tar xzf CARLA_0.9.16.tar.gz -C <CARLA_0.9.16>
  ```

  CARLA does not publish a checksum for this asset; the sha256 above was computed from a
  fresh download of `CARLA_0.9.16.tar.gz` on 2026-09-24 (8346095504 bytes, the server's
  content-length).

  Unpacked anywhere and passed as `--carla`. Its Python wheel sits inside the archive;
  `env/carla-venv.lock` says how to build the render venv from it.
- **The Vulkan loader and the NVIDIA ICD**, for CARLA. The archive does not ship
  `libvulkan.so.1` and the engine exits 1, silently, without it. Pinned in `env/system.json`:
  Ubuntu 22.04 `libvulkan1` 1.3.204.1-2. The box prerequisite is the NVIDIA driver's Vulkan ICD,
  `/etc/vulkan/icd.d/nvidia_icd.json` (or `/usr/share/vulkan/icd.d/`), which comes with the
  driver and is not pinned here. The loader needs no root: unpack it under `<work>/sys`, and
  `run.sh` puts it on `LD_LIBRARY_PATH` for CARLA (use the same `--work`):

  ```bash
  mkdir -p <work>/sys
  curl -fL -o <work>/sys/libvulkan1.deb http://archive.ubuntu.com/ubuntu/pool/main/v/vulkan-loader/libvulkan1_1.3.204.1-2_amd64.deb
  echo "192adcff489996b3398e7e7c0012b98e9586b46fe9a9eb13fb02c0feba88548b  <work>/sys/libvulkan1.deb" | sha256sum -c -
  dpkg -x <work>/sys/libvulkan1.deb <work>/sys
  ```

  `apt-get download libvulkan1=1.3.204.1-2` gives the same `.deb` on an Ubuntu 22.04 box; a
  system-wide `libvulkan1` works as well. Before the render stage `run.sh` checks that
  `libvulkan.so.1` loads and the ICD file exists, and stops naming this section if not. If CARLA
  itself dies, or is alive but never opens the RPC port in 180 s, `run.sh` stops with its exit code (or the port and pid) and the last 20 lines of
  `<work>/logs/carla_*.log`.
- **One GPU** for the dump, and for CARLA itself. About 30 GB of disk while the mirror's
  frame tars are down. The dump stages follow `CUDA_VISIBLE_DEVICES`; CARLA does not, and by
  default renders on whatever Vulkan adapter it picks, which on a shared multi-GPU box is not
  necessarily the one reserved. Pass `--carla-gpu <index>` to start `CarlaUE4.sh` with
  `-graphicsadapter=<index>`; either way, each CARLA session prints the GPU UUID it actually
  landed on (from `nvidia-smi`, best-effort) so a mismatch is visible.
- Three interpreters: the render venv (`env/carla-venv.lock`), the dump venv
  (`../redump/env/gpu-venv.lock`, built by `../redump/env/install_gpu_venv.sh`) and the
  scorer venv (`../harness/env/crashbench-venv.lock`). All three are CPython 3.10.12, from
  the build `../harness/env/python.json` pins.

## What it does

| stage | what | from |
|---|---|---|
| fetch | Vector's repo, the mirror snapshot, the shipped frames, clips and ledgers of the sample, the stage and the dump manifest cut to the sample | mirror, Vector |
| render | the 75° pass, then the 150° pass placed from the shipped 75° record (the placement the shipped 150° store was made from) and once more from the fresh record (pixels only) | `../harness/upstream/scripts/ncap_bench_render_frames.py`, `ncap_bench_render_cyl_frames.py` |
| dump | 3.2.0 on the fresh 75° and 150° clips, and the control: 3.2.0 on the shipped 75° clips | package `nexar-ai/badas-3.0@3.9.0`, `badas3.eval run --task ncap` |
| score | the scorer and protocol scorer on the three dumps | `../harness/upstream/` |
| check | `check.py`: pixels per frame against the shipped store, fixed-commit verdicts per pair on the fresh ledger against the shipped one, the table mean with the sample spliced in; then its self-test | `check.py` → `rerender_check.json`, then `envelope.py` against `envelope.json` |

run.sh polls the CARLA pid during each pass (`watch.sh`). If CARLA exits on its own, the pass is stopped and the run fails with CARLA's exit code and log tail; CARLA's own `Exiting abnormally (error code: 143)` line is not evidence of that, because run.sh's normal teardown makes the same line, and the log says `stopping pid <n> after its passes` just before it. After the passes, `check.py --render-complete` fails the render stage unless every sampled window is in every store, and `check.py` repeats that test before it scores. After a kill from outside, start again from a fresh `--work` and port.

The control separates the two sources of drift. A verdict that moves on the fresh frames but
not on the shipped clips is the render; one that moves on both is the dump (the bf16 and
candidate-swap noise `../redump/` measures over all 356 pairs).

After `check.py`, `envelope.py` reads the fresh `rerender_check.json` against `envelope.json`:
the control (89 of 90, +0.0009), the verdicts agreeing of 90, the spliced mean movement and the pixel median and PSNR per rig,
each as a range the renders so far showed, compared at the precision this README states it.
It prints each field as INSIDE or OUTSIDE, then one summary line. The ranges are observed, not
a limit, so an OUTSIDE field still exits 0; `run.sh --strict` exits 1 instead.

`sample.json` is the sample: two pairs from each of the fifteen protocol families, seed 16,
drawn by `sample.py` from `results/cells.json` of the snapshot. `fetch_shipped.py` pulls only the
sampled windows out of the mirror's frame tars.

## Files

- `run.sh`: the five stages, one command.
- `check.py`: the comparison, its `--self-test`, and `--render-complete`.
- `watch.sh`: the CARLA watchdog `run.sh` sources.
- `envelope.py`, `envelope.json`: a fresh `rerender_check.json` against the renders so far.
- `sample.py`, `sample.json`: the sample and how it was drawn.
- `fetch_shipped.py`: the shipped frames and clips of the sample, out of the tars.
- `env/carla-venv.lock`: the render venv.
- `env/system.json`: the pinned Vulkan loader and the ICD prerequisite.
- `rerender_check.json`: what the committed run of 2026-09-24 found.
- Run records (internal, not in the public tree): run `l4-2026-10-13-fix40-control`, the dump, score and check stages on clean-room run 2's frames with cuDNN 9.1.0 forced, with a measurement of what the login shell does to the loader path; and one per later render, its `rerender_check.json` and `env.json` (driver,
  CARLA, torch, CUDA, package versions, the command). Every such `env.json` reads
  `hf_mirror_tag` `v1.0.3-cvpr`, the tag current when these runs were made (the redump records
  name later tags). Each record is of the run as made; none was re-run
  against a later tag, and no committed render record is newer.

## What a re-render reproduces

**A fresh render does not reproduce the shipped frames, and the tolerance it leaves is one to
two verdicts in ten and about 0.01 of mean. Seven renders by `run.sh` exist, on at least two
machines, and all seven stay inside it on the render fields; six of them are sources of `envelope.json`: the verdicts agree on 74 to 78 of 90 (75°) and 81 to 85
of 90 (150°), and the fixed-commit means move by −0.004 to +0.000 (75°) and −0.011 to −0.007
(150°). Those are the largest differences seen so far, not a limit.** The six sources are the
committed run, clean-room run 2, three renders on GPU A and the L4 render with the pinned Vulkan loader; the seventh is the L4 clean-room render of 2026-10-13, which is not a source (below); the machines are
lettered as in `../redump/README.md`.

The 150° rig moves by a few verdicts between renders on the same box: the L4 render with the pinned Vulkan loader (run `l4-2026-10-12-fix29`) agreed on 81 of 90, and `envelope.json` takes it as a source.

No two renders give the same frames, and this holds on one machine too. GPU A's three renders
ran at the same time from one clone, one CARLA archive and the same venvs, each on its own GPU,
and no frame file in their 75° or 150° stores is byte-identical between any two of them. Their
75° pixel medians range from 1.08 to 1.18/255, and their verdicts and means vary about as much
as renders on different machines do. The control does repeat under the pinned environment: 3.2.0 on the shipped
clips gives 89 of 90 and a mean move of +0.0009 in all six sources, which is what `envelope.py` now tests
(`control_redump_on_shipped_frames`, 89 and +0.0009), so the spread comes from the frames. It holds only with
the cuDNN `../redump/env/gpu-venv.lock` pins: the L4 clean-room render of 2026-10-13
(run `cleanroom-l4-2026-10-13-r2`) got 88 and +0.0013 because its dump, launched through a login shell, loaded
cuDNN 9.10.2 from `/usr/local/cuda-12.8/lib` instead of the lock's 9.1.0.70, and
run `l4-2026-10-13-fix40-control` gave 89 and +0.0009 again on the same frames with the pinned one forced.
`run.sh` now refuses to dump with another cuDNN, and the 2026-10-13 clean-room record is not a source of
`envelope.json`. The cause inside CARLA is not identified here.

| render | machine | record (run records are internal) | 75° / 150° verdicts agreeing, of 90 | 75°, same placement, of 30 | mean move, 75° / 150° | 75° mean at lc −0.5 / −0.25 / 0 s | 150° mean at lc −0.5 / −0.25 / 0 s | 75° pixel median / 255 (dB) | 150° pixel median / 255 (dB) | control, of 90 (mean move) |
|---|---|---|---|---|---|---|---|---|---|---|
| shipped rows | | | | | | 0.351 / 0.315 / 0.210 | 0.403 / 0.423 / 0.264 | | | |
| committed run, 2026-09-24 | not GPU A; not recorded | `rerender_check.json` | 76 / 82 | 29 | −0.0034 / −0.0071 | 0.345 / 0.313 / 0.208 | 0.396 / 0.413 / 0.259 | 1.18 (40.2) | 11.9 (22.0) | 89 (+0.0009) |
| clean-room run 2, 2026-09-25 | GPU A | run `gpuA-2026-09-25-cleanroom` | 78 / 85 | 29 | −0.0031 / −0.0083 | 0.344 / 0.314 / 0.208 | 0.396 / 0.408 / 0.261 | 1.08 (40.8) | 11.9 (22.0) | 89 (+0.0009) |
| run `gpuA-2026-09-25-1` | GPU A | run `gpuA-2026-09-25-1` | 74 / 84 | 28 | +0.0000 / −0.0066 | 0.344 / 0.323 / 0.210 | 0.396 / 0.413 / 0.261 | 1.18 (40.2) | 11.9 (22.0) | 89 (+0.0009) |
| run `gpuA-2026-09-25-2` | GPU A | run `gpuA-2026-09-25-2` | 77 / 83 | 29 | −0.0040 / −0.0093 | 0.342 / 0.313 / 0.208 | 0.396 / 0.405 / 0.261 | 1.08 (40.8) | 11.9 (22.0) | 89 (+0.0009) |
| run `gpuA-2026-09-25-3` | GPU A | run `gpuA-2026-09-25-3` | 78 / 83 | 29 | −0.0031 / −0.0081 | 0.344 / 0.314 / 0.208 | 0.397 / 0.408 / 0.261 | 1.10 (40.8) | 11.9 (22.0) | 89 (+0.0009) |
| L4 render, 2026-10-12, pinned Vulkan loader | L4 | run `l4-2026-10-12-fix29` | 76 / 81 | 29 | −0.0019 / −0.0106 | 0.345 / 0.317 / 0.208 | 0.396 / 0.403 / 0.259 | 1.15 (40.4) | 11.9 (22.0) | 89 (+0.0009) |
| L4 clean-room render, 2026-10-13, cuDNN 9.10.2, not a source | L4 | run `cleanroom-l4-2026-10-13-r2` | 78 / 81 | 29 | −0.0031 / −0.0110 | 0.344 / 0.314 / 0.208 | 0.395 / 0.400 / 0.262 | 1.14 (40.4) | 11.9 (22.0) | 88 (+0.0013) |
| earlier render, 2026-09-23 | not GPU A; not recorded | internal history (`14f109e`) | 77 / 83 | 29 | −0.0017 / −0.0090 | 0.346 / 0.319 / 0.206 | 0.396 / 0.405 / 0.262 | 1.20 (40.4) | 11.9 (22.0) | exp002: 90 (+0.0000) |
| first record, 2026-09-22 | not GPU A; not recorded | internal history (`0adf127`) | 76 / 80 | 29 | −0.0040 / −0.0083 | 0.344 / 0.312 / 0.208 | 0.396 / 0.410 / 0.259 | 1.19 (40.3) | 11.9 (22.0) | exp002: 90 (+0.0000) |

The first five rows, the pinned-Vulkan L4 row and the cuDNN 9.10.2 row are `run.sh` as it stands, and `envelope.json` is the spread of the six that are sources. The cuDNN 9.10.2 row is inside every render field and outside the control fields; its 150° row mean move, −0.01101, is inside `envelope.json` only because the field rounds to 3 decimals, by design. The last two
came before it: rendered from an upstream checkout at the same pinned commit and dumped
with that repo's model code rather than the HF package, so their verdicts mix the render with a
different dump path. Their control column is exp002, not 3.2.0: exp002 dumped again on the
shipped 75° clips through that repo's code, which agrees on all 90. The earlier render is the
one this README used to cite at 77 and 83 of 90; it falls inside every range of `envelope.json`.
The first record is outside it on the 150° verdicts, 80 of 90, and inside the tolerance. The
three earlier records name no machine; they may or may not be one physical machine.

Per offset the spliced means move more than the row means do: the 150° mean at lc −0.25 s moves
by −0.010 to −0.021 across eight records (the six sources, the earlier render of 2026-09-23 and the first record of 2026-09-22), the 75° one at lc −0.25 s by −0.003 to +0.008; the cuDNN 9.10.2 render, not a source, gives −0.023 and −0.001. The
tolerance is stated on the row mean.

The pixel columns compare each render with the shipped frames. The 75° median at the shipped
placement spans 1.08 to 1.20/255 (40 to 41 dB), the 75° windows placed elsewhere 27/255 on every
render, the 150° median 11.9/255 (22 dB) on every render. The README used to say the earlier
render and the committed one had pixel distributions the same to the digit. They agree only at
the rounding it was stated at: the 75° median is 1.20 against 1.18, both 1.2 at one decimal.
Across GPU A's four renders the control is identical, and so are a few per-offset counts (75°
verdicts at lc 0 s, 27 of 30; 150° verdicts at lc −0.5 s, 30 of 30) and the p50, p90 and p99 of
the 150° per-frame maximum pixel error (the 75° ones differ). The pixel medians and means, both rows' verdict counts and
both spliced row means differ between at least two of them.

## The committed run, 2026-09-24

A fresh directory on a Linux box under `env -i`: a clone of this branch, the three venvs
built from PyPI, the HF package and the wheel out of the CARLA archive, an HF token, no AWS
credentials, nothing else on the machine reachable but a CARLA 0.9.16 install. Fetch to
check took 44 minutes, 23 of them the three render passes. On GPU A a render took 40 to 45
minutes from fetch to check, three at once on three GPUs.

| | `badas3_3_2_0` (75°) | `badas3_3_2_0_3cam150` (150°) |
|---|---|---|
| windows rendered at the shipped placement | 21 of 60 | 60 of 60 (placed from the shipped 75° record) |
| pixel error at that placement, median / 255 | 1.2 (40 dB) | 12 (22 dB) |
| verdicts agreeing, of 90 | 76 | 82 |
| on the 10 pairs whose placement did not move, of 30 | 29 | – |
| mean at lc −0.5 / −0.25 / 0 s, shipped → spliced | 0.351 → 0.345, 0.315 → 0.313, 0.210 → 0.208 | 0.403 → 0.396, 0.423 → 0.413, 0.264 → 0.259 |
| control: 3.2.0 on the shipped clips, verdicts agreeing | 89 of 90 (mean +0.001) | – |

These are one render's values; the table above has the spread. The control is the dump path
alone (`../redump/` measures it on all 356 pairs: 352 and 355 agree in one mode, 353 and 351 in the other, `../redump/README.md`; the cause is an unpinned cuDNN); everything above it is
the render. `check.py --self-test` passed on every render in the table above that has a
run record, and on the committed one.
