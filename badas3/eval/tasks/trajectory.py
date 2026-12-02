"""The trajectory task: K = 6 futures per V3 window, scored against the window's GT (bench_argmax/bench.py +
bench_adapters/badas*.py).

    python -m badas3.eval run --task trajectory --set av2-tbv --root OUT --speed-source head --dtype bf16 --out r.json

Reads only a locally prepared set (`python -m badas3.eval prepare ...`, badas3.eval.datasets). Modes are ordered by
logit, transformed to the window frame and scored with oracle minADE/minFDE; writes <out>.json (summary), <out>.jsonl
(per-window ledger) and preds_<out stem>/predictions.jsonl. --model defaults to nexar-ai/badas-3.0 at tag 3.10.0
(--revision; model.safetensors sha256-checked), run by this checkout's code. When the model has a K-way selector, the head's own ranking is scored beside
it in the same run (ade1_base_* / fde1_base_*), and the candidates in the head's order go to predictions_base.jsonl.

Speed source: head = the model's own speed (camera v0); sensor = finite difference of the last two GT poses (sensor v0);
fewshot = the head speed scaled by one factor: the `speed` factor of --profile, or --speed-factor, or fitted on the first
N windows (tasks.calibrate_fewshot), which are then not scored. The factor and the whole source profile
of the run are recorded in the summary's config (`fewshot`, `profile`). `--past-pose` feeds the 20-pose ego history (the "video + ego history" row).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from ..formats import V3Manifest
from ..metrics import compute_metrics, summarize_trajectory
from ..model import BADAS3Runner
from . import batched, calibrate_fewshot, fewshot_factor, fewshot_note, resolve_set, source_profile

K_MODES = 6


def run_trajectory(cfg, runner: Optional[BADAS3Runner] = None) -> dict:
    set_dir = resolve_set(cfg.root, cfg.set_name)
    manifest = V3Manifest(set_dir, limit=cfg.limit)
    dataset = cfg.dataset_label or manifest.dataset
    runner = runner or BADAS3Runner(cfg.model, cfg.device, cfg.dtype, cfg.tf32, cfg.revision)
    out_path = Path(cfg.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = out_path.with_suffix(".jsonl")
    pred_dir = Path(cfg.predictions_dir) if cfg.predictions_dir else out_path.parent / f"preds_{out_path.stem}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    done, records = set(), []
    if cfg.resume and ledger_path.exists():
        for line in open(ledger_path):
            if line.strip():
                rec = json.loads(line); done.add((rec["uuid"], rec.get("window_idx", 0))); records.append(rec)
    elif ledger_path.exists():
        ledger_path.unlink()
        (pred_dir / "predictions.jsonl").unlink(missing_ok=True)
        (pred_dir / "predictions_base.jsonl").unlink(missing_ok=True)
    model_name = f"badas3/{cfg.speed_source}" + ("+history" if cfg.past_pose else "")
    print(f"[run] {model_name} on {dataset}: {len(manifest)} windows ({cfg.dtype})", flush=True)
    skipped: List[dict] = []
    t_start = time.time()
    # ---- the speed factor: the profile's, --speed-factor, or fitted on the first windows in order until N usable (head,
    # sensor) speed pairs are collected (those are then not scored)
    prof, k, first = source_profile(cfg, set_dir), 1.0, 0
    if cfg.speed_source == "fewshot":
        k, first = fewshot_factor(cfg, prof, "speed", lambda: calibrate_fewshot(
            (manifest[i] for i in range(len(manifest))), lambda w: runner.speed_head(w.frames(rgb=True)),
            lambda w: w.v0_sensor, cfg.fewshot_n, min_pairs=cfg.fewshot_min, key=lambda w: list(w.key),
            on_error=lambda w, e: skipped.append({"uuid": w.uuid, "window_idx": w.window_idx, "error": repr(e)[:200]})))
        print(f"[run] few-shot k = {k:.3f} ({fewshot_note(prof.calibration['speed'])}) from {first} calibration windows (not scored)", flush=True)
        if cfg.fit_only:
            return prof
    idxs = [i for i in range(first, len(manifest)) if manifest[i].key not in done]
    n_new = 0
    for batch in batched(idxs, cfg.batch_size):
        wins, frames = [], []
        for i in batch:
            w = manifest[i]
            try:
                frames.append(w.frames(rgb=True)); wins.append(w)
            except Exception as e:  # noqa: BLE001
                skipped.append({"uuid": w.uuid, "window_idx": w.window_idx, "error": repr(e)[:200]})
        if not wins:
            continue
        t_b = time.time()
        x = runner.pixels(frames)
        speed = torch.tensor([w.v0_sensor for w in wins], dtype=torch.float32) if cfg.speed_source == "sensor" else None
        past = torch.from_numpy(np.stack([w.past_pose_ego for w in wins])).to(runner.device) if cfg.past_pose else None
        out = runner.forward(x, cfg.speed_source, speed, past, k)
        logits = out.trajectory_logits.cpu().numpy(); xy = out.trajectory_xy.cpu().numpy()
        # the head's own ranking beside the shipped one, when they differ (a selector is present): the
        # same-run ablation arm, written per window as ade1_base_* / fde1_base_*
        base_logits = (out.trajectory_base_logits.cpu().numpy()
                       if runner.model.trajectory_head.selector is not None and out.trajectory_base_logits is not None else None)
        el = (time.time() - t_b) / len(wins)
        for b, w in enumerate(wins):
            order = logits[b].argsort()[::-1][:K_MODES]                 # mode 0 = argmax
            pred_ws = w.to_window_frame(xy[b][order])                    # (K, 64, 2) float32, window frame
            m = compute_metrics(pred_ws, w.gt_xy, K_MODES)
            if not m:
                continue
            if base_logits is not None:
                kb = int(base_logits[b].argmax())
                mb = compute_metrics(w.to_window_frame(xy[b][[kb]]), w.gt_xy, 1)
                m.update({k.replace("ade1_", "ade1_base_").replace("fde1_", "fde1_base_"): v
                          for k, v in mb.items() if k.startswith(("ade1_", "fde1_"))})
                m["base_pick_differs"] = int(kb != int(order[0]))
            m.update({"uuid": w.uuid, "window_idx": w.window_idx, "elapsed_s": round(el, 3)})
            with open(ledger_path, "a") as f:
                f.write(json.dumps(m, separators=(",", ":")) + "\n")
            with open(pred_dir / "predictions.jsonl", "a") as f:
                f.write(json.dumps({"uuid": w.uuid, "window_idx": w.window_idx, "K": int(pred_ws.shape[0]),
                                    "T": int(pred_ws.shape[1]), "modes_xy": pred_ws.astype(np.float16).ravel().tolist()},
                                   separators=(",", ":")) + "\n")
            if base_logits is not None:     # the same candidates in the head's own order: the rows without the selector
                base_ws = w.to_window_frame(xy[b][base_logits[b].argsort()[::-1][:K_MODES]])
                with open(pred_dir / "predictions_base.jsonl", "a") as f:
                    f.write(json.dumps({"uuid": w.uuid, "window_idx": w.window_idx, "K": int(base_ws.shape[0]),
                                        "T": int(base_ws.shape[1]), "modes_xy": base_ws.astype(np.float16).ravel().tolist()},
                                       separators=(",", ":")) + "\n")
            records.append(m); n_new += 1
        if n_new % (cfg.batch_size * 5) < cfg.batch_size:
            key = f"minade{K_MODES}_6.4s"
            vals = [r[key] for r in records if key in r]
            print(f"  [{len(records)}/{len(manifest) - first}] running minade6@6.4 = {np.mean(vals):.4f} m  "
                  f"{(time.time() - t_start) / 60:.1f} min", flush=True)
    summary = {"model": model_name, "dataset": dataset, "K": K_MODES, "n_ok": len(records), "n_skip": len(skipped),
               "elapsed_s": round(time.time() - t_start, 1), "oracle_selection": "full_horizon",
               "manifest": str(manifest.manifest_path), "metrics": summarize_trajectory(records), "skipped": skipped[:50],
               "config": {**asdict(cfg), "fewshot": prof.calibration.get("speed") if cfg.speed_source == "fewshot" else None,
                          "profile": prof.to_dict(),
                          "calibration_windows": first, "package": "badas3.eval", "predictions": str(pred_dir / "predictions.jsonl")}}
    json.dump(summary, open(out_path, "w"), indent=2)
    key = f"minade{K_MODES}_6.4s"
    print(f"[run] {model_name} on {dataset}: minade6@6.4s = {summary['metrics'].get(key, float('nan')):.4f} m  "
          f"n_ok={len(records)} n_skip={len(skipped)} -> {out_path}", flush=True)
    return summary
