#!/usr/bin/env python3
"""badas3 3.2.0 plans at each DCA-Bench cut (GPU, the batch box).

    venv_b3/bin/python scripts/dca_bench_plans.py \
        --roster benchmarks/dca_bench/roster.csv --stage /mnt/data/cbv2 \
        --model /mnt/data/cbv2/models/badas3_release_3.2 --out /mnt/data/cbv2/plans

One forward pass on the 16-frame window (2 s at 8 fps) ending at the cut's
video frame gives two roster rows at once: ``trajectory_base_best`` is the
trajectory head's own pick (the exp002 lineage — 3.2.0's ``config.lineage``
says its trajectory head and backbone are exp002's) and ``trajectory_best`` is
the 3.2.0 K-way selector's pick. All six samples are kept for the any-of-6 row.

Writes ``<out>/<uuid>/{badas3_320,exp002,badas3_all6}.npy`` (40 steps of
0.1 s, window frame, first step 0.1 s after the cut) and ``plan_info.json``
(risk, logits, picks, frame indices). A clip whose ``plan_info.json`` exists is
skipped. Every input frame is chosen by time: the frame on screen at
``anchor_t - k / 8`` s for k = 15..0, read off the reconstruction's per-sample
``image_ref`` frames (``dca_bench.video_frame_at``) on its undistorted video
(``<stage>/videos/<uuid>.mp4``). A whole-clip frame-rate fit is off by up to
0.45 s on clips with uneven frame timing (#458 review).

Needs ``badas3`` (GitHub ``getnexar/badas3``, tag 3.9.0; the weights first released as 3.2.0). Use
``.to(device).eval()``, not ``.warmup()`` — warmup crashes on the box's torch.
GPU use is capped per process; the reconstruction batch may share the card.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from badas3 import BADAS3Model
from badas3.processing_badas3 import preprocess_frame_gpu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from badas_autonomy.evaluation.crash import dca_bench as dca  # noqa: E402


def read_frames(video: Path, idxs: list[int]):
    cap = cv2.VideoCapture(str(video))
    out, want, i, j = {}, sorted(set(idxs)), 0, 0
    while j < len(want):
        ok, frame = cap.read()
        if not ok:
            break
        if i == want[j]:
            out[i] = frame
            j += 1
        i += 1
    cap.release()
    missing = [k for k in idxs if k not in out]
    if missing:
        raise ValueError(f"frames not in video: {missing}")
    return [out[k] for k in idxs]


def input_frames(stage: Path, uuid: str, anchor_t: float, n: int, fps_m: float) -> list[int]:
    """The ``n`` video frames on screen at ``anchor_t - k / fps_m`` s, oldest first."""
    payload = json.load(open(stage / "T" / uuid / "tier3_export_smoothed.json"))
    ts = [anchor_t - k / fps_m for k in range(n - 1, -1, -1)]
    return [int(round(f)) for f in dca.video_frame_at(payload, np.asarray(ts))]


def plan(model, video: Path, idxs: list[int], out: Path, horizon_s: float = 4.0) -> dict:
    t0 = time.time()
    cfg = model.config
    cap = cv2.VideoCapture(str(video))
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    anchor_frame = idxs[-1]
    frames = read_frames(video, idxs)
    x = torch.stack([preprocess_frame_gpu(f, "cuda", True, int(cfg.image_size), list(cfg.image_mean),
                                          list(cfg.image_std), torch.float16) for f in frames], 0)
    x = x.permute(1, 0, 2, 3)[None].contiguous()                                    # (1, 3, T, S, S)
    with torch.inference_mode():
        o = model(x)
    steps = int(round(horizon_s / float(cfg.dt)))
    best = o.trajectory_best[0, :steps].float().cpu().numpy()
    base = o.trajectory_base_best[0, :steps].float().cpu().numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "badas3_320.npy", best)
    np.save(out / "exp002.npy", base)
    np.save(out / "badas3_all6.npy", o.trajectory_xy[0, :, :steps].float().cpu().numpy())
    info = dict(video=str(video), anchor_frame=anchor_frame, fps_video=fps_v, window_frames=idxs,
                risk_prob=float(o.risk_prob[0]),
                speed_mps=float(o.speed_mps[0]) if getattr(o, "speed_mps", None) is not None else None,
                logits=o.trajectory_logits[0].float().cpu().tolist(),
                base_logits=o.trajectory_base_logits[0].float().cpu().tolist(),
                pick=int(o.trajectory_logits[0].argmax()), base_pick=int(o.trajectory_base_logits[0].argmax()),
                seconds=round(time.time() - t0, 1))
    json.dump(info, open(out / "plan_info.json", "w"), indent=1)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", required=True, help="csv with uuid, anchor_t")
    ap.add_argument("--stage", required=True, help="holds T/<uuid>/ and videos/<uuid>.mp4")
    ap.add_argument("--model", required=True, help="badas3 3.2.0 release directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mem-fraction", type=float, default=0.3)
    a = ap.parse_args()
    stage, out = Path(a.stage), Path(a.out)
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    model = BADAS3Model.from_pretrained(a.model).to("cuda").eval().half()
    failed = []
    for r in pd.read_csv(a.roster).itertuples():
        if (out / r.uuid / "plan_info.json").exists():
            continue
        try:
            idxs = input_frames(stage, r.uuid, float(r.anchor_t), int(model.config.backbone["frames_per_clip"]),
                                float(model.config.fps))
            info = plan(model, stage / "videos" / f"{r.uuid}.mp4", idxs, out / r.uuid)
            print(r.uuid, f"risk {info['risk_prob']:.3f}", f"{info['seconds']} s", flush=True)
        except Exception as e:  # one bad video must not stop the batch
            failed.append(r.uuid)
            print(r.uuid, "FAILED", e, file=sys.stderr, flush=True)
    print(f"done; {len(failed)} failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
