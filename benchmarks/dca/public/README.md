# DCA-Bench from the public clips: the published BADAS-3.0 rows

The two BADAS-3.0 rows of DCA-Bench are published from Nexar's public Kaggle clips plus our metadata layer, so that
anyone with the public dataset can reproduce them:

```bash
python -m badas3.eval fetch   dca --raw RAW --set dca         # Kaggle test videos (nexar-ai/nexar_collision_prediction) + our reconstructions
python -m badas3.eval prepare dca --raw RAW --out OUT --set dca # the 16 model frames per clip; every frame array checked against ids/dca.frames.sha256
python -m badas3.eval run --task dca --root OUT/dca --out <dir> \
    --revision 3.10.0 --cb-python <crashbench venv>/bin/python
```

| row | public clips (published) | internal NRE clips (golden.json) |
|---|---:|---:|
| BADAS-3.0 + K-way video, camera v0 (`badas3 3.2.0`) | **56** | 54 |
| BADAS-3.0 video, camera v0 (`exp002`, the head's own pick) | **32** | 32 |

`row.json`, `scores.csv`, `summary.csv`: this run (2026-11-18, badas3 3.14.0, the weights at revision 3.10.0, first
released as 3.2.0; fp16 mode; prepare and dump in the GPU venv of `benchmarks/ncap/redump/env/gpu-venv.lock`, numpy
2.2.6, opencv-python-headless 5.0.0.93, cuDNN 9.1.0; scored in the ncap scoring venv). Its plans are in the dataset repo
under `public_2026-11-18/plans/` (from `v1.4-cvpr`), which the twins pair with (`../twins/`). The first published run
(2026-11-01, weights tag 3.9.0) had the same verdicts, picks and pass counts; the 3.10.0 decode, which holds a stopping
candidate's speed at zero, moved the geometry of 86 of its 300 plan arrays and 10 min-gap cells.
`compare_internal_clips.json`: the plans and verdicts against the golden's, per clip: 9 verdicts differ on the K-way row
(5 to pass, 3 away from pass, 1 flagged to crash) and 9 on the head's row (4 to pass, 4 away, 1 flagged to crash), 17
and 27 picks.

## Same frames on any build

`prepare` checks every frame array against `ids/dca.frames.sha256`. Decoding is OpenCV's and gives the same frames on
the 4.13 and 5.0 wheels; `cv2.remap` does not (0 of 30 clips equal between them, from the same maps). So the half-frame
blend and the bilinear remap are float64 NumPy (`remap_bilinear`, rounded half up), and the arrays are equal across
OpenCV 4.13 / 5.0 and NumPy 2.2.6 / 2.4.6. A first table (55 and 34) was made with `cv2.remap` outside the pinned venv
and did not reproduce on another build; it is replaced by this one. The two rows move by a few passes between frames
that differ by one grey level, so the numbers hold for these exact frames.

## The metadata layer

`badas3/eval/datasets/ids/dca.kaggle.tsv`, one row per clip: the Kaggle video and its LFS sha256, the 16 frame positions
the model reads (a half position blends two frames), and the camera that maps the Kaggle frame to the reconstruction's
undistorted view (SimpleRadial f, cx, cy, k1, k2). The rows were made by content against the internal clips the golden's
plans ran on (`DCA.plan`, `refine`): a thumbnail match to the event, one time offset per clip, then the levers below.

## Levers, one at a time

PSNR is measured where the model looks: both frames squashed to 256 x 256, median over the 100 clips of the clip mean.
Each GPU row is one dump of all 100 clips against the golden's verdicts.

| frames | PSNR (dB) | K-way / head passes | verdicts changed |
|---|---:|---:|---:|
| integer frames, the NRE calibration, per-clip affine residual (previous table) | 24.5 | 54 / 31 | 11 / 12 |
| + fractional per-clip time shift | 25.6 above the band (from 25.4) | | |
| + per-frame time shift instead | 26.1 above the band | | |
| + per-frame affine and fractional shift | 25.1 | 53 / 31 | 12 / 12 |
| per-clip colour gain and offset | +0.05 | | |
| cubic interpolation | -0.1 | | |
| camera refit, global time offset | | 54 / 30 | 10 / 12 |
| **camera refit + per-frame half-frame positions (kept)**, cv2.remap | **27.6** | 55 / 34 | 10 / 9 |
| **the same, float64 NumPy remap (published)** | | **56 / 32** | **9 / 9** |
| camera refit + positions + affine residual | 27.6 | | |

The camera refit is the one lever that moved the pixels: the NRE deliveries are not at the default W1 calibration
(refitted focal 501 to 800 px against 612). Controls on the internal clips themselves bound what is reachable:

| control (internal clip frames, then) | PSNR (dB) | verdicts changed |
|---|---:|---:|
| unchanged | | 0 / 0 |
| re-encoded as JPEG quality 60 | 45.1 | 0 / 0 (3 / 9 picks) |
| bottom timestamp band replaced by the Kaggle band | 32.4 | 3 / 4 |

The Kaggle encode replaced the bottom rows, where the recording's date and time are burnt in, with a smear of the row
above. The model saw the timestamp; the public clips do not have it, and we do not restore it (the dataset removed it).
That band alone changes 3 to 4 verdicts. The rest of the difference is the two encodes of the same recording, which
differ by more than a re-encode (about 28 dB against 45 dB). The rows are sensitive at the 1-grey-level scale: the same
integer frames remapped with rounding (53 / 32) and with truncation (54 / 31) already differ.
