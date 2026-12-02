"""A custom benchmark from your own videos, in one call: prepare (the `video` adapter) -> run the tasks -> one report.

    from badas3.eval import evaluate
    report = evaluate("my_clips/", "work/", tasks=("risk", "trajectory", "ego_pose_2s", "speed"),
                      labels="labels.csv")          # the encoder: imageio-ffmpeg's, or ffmpeg="/abs/path/ffmpeg"
    report["cells"]["risk"]["metrics"]["auc_roc"]

The same three commands on the command line (docs/EVALUATION.md, "Evaluate your own videos"):

    python -m badas3.eval prepare video --raw my_clips/ --out work/prepared --set video --labels labels.csv
    python -m badas3.eval run --task trajectory --set video --root work/prepared --out work/trajectory.json   # poses
    python -m badas3.eval risk run --set video --data work/prepared --out work/risk                         # labels

Inputs as `prepare video` reads them: a folder, a video, or a .txt / .csv list; GT ego poses as
`<video stem>.poses.csv|.parquet` beside each video (or the list's `poses` column) enable trajectory, ego_pose_2s
and speed; labels (clip_id,target,time_of_event) enable risk. Every task is the benchmark's own task module on the
prepared set, so the cells have the schema of the published ones; `report.json` collects them the way a golden.json
holds a model's results: {"benchmark", "model", "revision", "cells": {task: cell}, "prepare": prepare_report}.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

TASKS = ("risk", "trajectory", "ego_pose_2s", "speed")


def evaluate(videos, work, tasks: Sequence[str] = ("risk", "trajectory"), labels=None, stride: float = 1.0,
             model: str = "nexar-ai/badas-3.0", revision: Optional[str] = None, device: Optional[str] = None,
             dtype: str = "bf16", ffmpeg: Optional[str] = None, speed_source: str = "head", name: str = "custom") -> dict:
    """Prepare `videos` into WORK/prepared/video/ (reference preprocessing: the benchmark format), run each task of
    `tasks` that the inputs support (risk needs labels, the others GT poses) and write WORK/report.json."""
    import torch
    from .datasets import get_adapter
    work = Path(work)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if not str(device).startswith("cuda"):
        dtype = "fp32"
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        raise ValueError(f"unknown task(s) {unknown}; tasks: {TASKS}")
    prepared = work / "prepared"
    rep = get_adapter("video").prepare_set(Path(videos), prepared, "video", ffmpeg=ffmpeg, stride=stride,
                                           labels=Path(labels) if labels else None)
    notes = rep.notes or {}
    cells, skipped = {}, {}
    for task in tasks:
        if task == "risk":
            if not notes.get("labels"):
                skipped[task] = "no labels (pass labels= or the list file's target column)"
                continue
            from .tasks.risk import main as risk_main
            risk_main(["run", "--set", "video", "--data", str(prepared), "--out", str(work / "risk"), "--model", model,
                       "--device", str(device), "--dtype", "bf16" if dtype == "bf16" else "fp32",
                       *(["--revision", revision] if revision else [])])
            cells[task] = json.loads((work / "risk" / "cell.json").read_text())
            continue
        if not notes.get("gt_poses"):
            skipped[task] = "no GT ego poses (<video stem>.poses.csv beside each video)"
            continue
        from .run import RunConfig, TASKS as RUN
        cfg = RunConfig(model=model, set_name="video", root=str(prepared), task=task, out=str(work / f"{task}.json"),
                        device=str(device), dtype=dtype, speed_source=speed_source, revision=revision, source="v3",
                        dataset_label="video")
        RUN[task](cfg)
        cells[task] = json.loads((work / f"{task}.json").read_text())
    report = {"benchmark": name, "model": model, "revision": revision, "cells": cells, "skipped": skipped,
              "prepare": {"windows": rep.built, "videos": len(notes.get("videos", [])), "labels": notes.get("labels"),
                          "gt_poses": notes.get("gt_poses"), "index_sha256": (rep.index or {}).get("sha256")}}
    (work / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    return report


__all__ = ["evaluate", "TASKS"]
