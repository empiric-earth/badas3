"""The speed task (`--task speed`, the ego_speed_v0 benchmark): v0, the ego speed at the end of a 2 s window, from the
window alone. Port of speed_v0_bench.py and score_speed_v0.py.

Windows: exactly the 2 s ego-pose windows of the set (tasks.ego_pose's sources), in id order. Ground truth per window:
|gt_xy[-1] - gt_xy[-2]| / (t[-1] - t[-2]) (metrics.speed_v0_gt). One head pass per window gives both BADAS rows:
`badas:speed_head` (zero-shot, every window) and `badas:speed_fewshot` (the head times one k per set, fitted on the first
10 windows with tasks.calibrate_fewshot(count="windows"), or --speed-factor, or the `speed` factor of --profile; scored
on windows 10+ in every case). Every row is also aggregated on the
few-shot windows (`on_fewshot_windows`), the paired comparison. Metrics: metrics.speed_v0_aggregate.

`score_predictions` re-scores our published prediction files (results/predictions/ego/speed_v0: rows of key, v0_pred,
v0_pred_3; the baselines' v0 is the finite difference of their own predicted track) against the GT of the locally prepared windows: the metric VO rows are
reproduced from our published predictions, never re-run here.

Result JSON: {"<set>/<method>": {aggregate..., n_failed, [k, calibration_windows, fewshot], rows, on_fewshot_windows}};
`fewshot` (also in `_run`) is the fit: tasks.fewshot_record.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional

from ..metrics import speed_v0_aggregate, speed_v0_gt
from ..model import BADAS3Runner, bgr_to_rgb
from . import calibrate_fewshot, fewshot_factor, resolve_set, source_profile

FEWSHOT_N = 10
WIN = 16


def _ego_windows(cfg, with_frames: bool = True):
    from .ego_pose import _ego_source
    return _ego_source(cfg, with_frames)


def score_rows(set_name: str, rows_by_method: dict, fewshot_keys: Optional[set] = None) -> dict:
    """{"<set>/<method>": aggregate + rows} with the paired subset (windows the few-shot row scored) for every method."""
    out = {}
    for m, rows in rows_by_method.items():
        scored = [r for r in rows if r.get("v0_pred") is not None]
        cell = dict(speed_v0_aggregate(scored), n_failed=len(rows) - len(scored), rows=rows)
        alt = [dict(r, v0_pred=r["v0_pred_3"]) for r in rows if r.get("v0_pred_3") is not None]
        if alt:
            cell["estimator_0p25s"] = speed_v0_aggregate(alt)
        if fewshot_keys is not None:
            cell["on_fewshot_windows"] = speed_v0_aggregate([r for r in scored if r["key"] in fewshot_keys])
        out[f"{set_name}/{m}"] = cell
    return out


def run_speed(cfg, runner: Optional[BADAS3Runner] = None) -> dict:
    windows, src = _ego_windows(cfg)
    runner = runner or BADAS3Runner(cfg.model, cfg.device, cfg.dtype, cfg.tf32, cfg.revision)
    dataset = cfg.dataset_label or cfg.set_name
    t0 = time.time()
    preds = []
    for w in windows:
        g, dt = speed_v0_gt(w.gt_xy, w.t)
        preds.append(dict(key=w.key, v0_gt=g, dt_gt=dt, v0_pred=runner.speed_head(bgr_to_rgb(w.frames[-WIN:]))))
    prof = source_profile(cfg, resolve_set(cfg.root, cfg.set_name) if src == "v3" else None)
    k, _ = fewshot_factor(cfg, prof, "speed", lambda: calibrate_fewshot(
        iter(preds), lambda r: r["v0_pred"], lambda r: r["v0_gt"], FEWSHOT_N, count="windows",
        min_pairs=cfg.fewshot_min, key=lambda r: r["key"]))
    rec = prof.calibration["speed"]
    if cfg.fit_only:
        return prof
    zero = [dict(r, method="badas:speed_head") for r in preds]
    few = [dict(r, method="badas:speed_fewshot", v0_pred_zeroshot=r["v0_pred"], v0_pred=r["v0_pred"] * k, k=k)
           for r in preds[FEWSHOT_N:]]
    res = score_rows(dataset, {"badas:speed_head": zero, "badas:speed_fewshot": few}, {r["key"] for r in few})
    res[f"{dataset}/badas:speed_fewshot"].update(k=k, calibration_windows=FEWSHOT_N, fewshot=rec)
    sec = (time.time() - t0) / max(len(preds), 1)
    for v in res.values():
        v.update(sec_per_window=sec, metric=True)
    res["_run"] = {**asdict(cfg), "source": src, "fewshot": rec, "profile": prof.to_dict(), "package": "badas3.eval"}
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(cfg.out, "w"), indent=1)
    for key, v in res.items():
        if not key.startswith("_"):
            print(f"[run] {key}: n={v['n']} MAE {v.get('mae_mps', float('nan')):.4f} m/s  scale {v.get('scale_bias', float('nan')):.3f}"
                  f" -> {cfg.out}", flush=True)
    return res


def score_predictions(cfg, predictions: Iterable[Path]) -> dict:
    """Re-score published per-window predictions ({"method", "set", "rows": [{key, v0_pred, v0_pred_3}]}) against the GT of
    the prepared windows. The few-shot keys (the paired subset) are the windows after the first FEWSHOT_N, in id order."""
    windows, _ = _ego_windows(cfg, with_frames=False)
    gt, order = {}, []
    for w in windows:
        g, dt = speed_v0_gt(w.gt_xy, w.t)
        gt[w.key] = (g, dt)
        order.append(w.key)
    dataset = cfg.dataset_label or cfg.set_name
    rows_by_method = {}
    from .ego_pose import read_published
    for p in predictions:
        d = read_published(p)
        if d["set"] != dataset:
            continue
        rows = []
        for r in d["rows"]:
            if r["key"] not in gt:
                raise KeyError(f"{p}: window {r['key']} is not a window of the prepared {dataset}")
            g, dt = gt[r["key"]]
            rows.append(dict(r, v0_gt=g, dt_gt=dt, method=d["method"]))
        rows_by_method[d["method"]] = rows
    res = score_rows(dataset, rows_by_method, set(order[FEWSHOT_N:]))
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(cfg.out, "w"), indent=1)
    return res


__all__ = ["run_speed", "score_predictions", "score_rows", "FEWSHOT_N"]
