#!/usr/bin/env python3
"""Unified trajectory prediction benchmark.

One harness, one metrics implementation, one output format.
Models plug in via bench_adapters/.

Output per run:
  <out>.json   — aggregate summary (model, dataset, K, metrics mean/std)
  <out>.jsonl  — per-window ledger (uuid, window_idx, all metrics, elapsed_s)
                 append-only; supports --resume

Metrics:
  Oracle minADE@K / minFDE@K at horizons [1.0, 3.0, 5.0, 6.4]s.
  Best mode selected ONCE by full-horizon (6.4s) ADE, reused for all
  sub-horizons (NVIDIA's compute_minade convention).

Usage:
  python bench.py --model const_velocity --manifest m.parquet --out cv.json
  python bench.py --model badas_f2 --manifest m.parquet --out f2.json --ckpt /p --resume
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DT = 0.1
N_FUTURE = 64
# Seconds only; the index into a trajectory is derived from that
# trajectory's own sample rate (see compute_metrics), so a model predicting at
# 2 Hz is scored at the same wall-clock horizons as one predicting at 10 Hz.
HORIZON_S = [1.0, 3.0, 4.0, 5.0, 6.4]
HORIZONS = [(s, int(round(s * 10))) for s in HORIZON_S]   # 10 Hz, back-compat


def compute_metrics(pred_xy: np.ndarray, gt_xy: np.ndarray, K: int,
                    rate_hz: float = 10.0) -> dict:
    """Oracle minADE/minFDE with full-horizon mode selection.

    pred_xy: (K, T, 2) float — predicted XY positions
    gt_xy:   (T, 2)   float — ground truth XY positions
    K: int — used in metric key names (minade{K}_...)
    """
    # The ground truth is a 10 Hz grid whose sample i is at (i + 1) / 10 s.
    # A prediction at a lower rate is compared against the GT samples that fall
    # on its own timestamps rather than against the first T of them.
    if abs(rate_hz - 10.0) > 1e-9:
        step = 10.0 / float(rate_hz)
        idx = np.round((np.arange(pred_xy.shape[1]) + 1) * step).astype(int) - 1
        idx = idx[idx < gt_xy.shape[0]]
        gt_xy = gt_xy[idx]
        pred_xy = pred_xy[:, :len(idx)]

    T = min(pred_xy.shape[1], gt_xy.shape[0])
    if T == 0:
        return {}
    diff = np.linalg.norm(
        pred_xy[:, :T].astype(np.float64) - gt_xy[None, :T].astype(np.float64),
        axis=-1,
    )  # (K, T)
    best_k = int(diff.mean(axis=1).argmin())

    m = {}
    for sec in HORIZON_S:
        t = int(round(sec * rate_hz))
        if t > T or t < 1:
            continue
        m[f"minade{K}_{sec}s"] = float(diff[best_k, :t].mean())
        m[f"minfde{K}_{sec}s"] = float(diff[best_k, t - 1])
        m[f"ade1_{sec}s"] = float(diff[0, :t].mean())
        m[f"fde1_{sec}s"] = float(diff[0, t - 1])
    return m


def load_manifest(path: Path) -> list[dict]:
    tbl = pq.read_table(str(path))
    cols = tbl.schema.names
    n = tbl.num_rows
    arrays = {c: tbl.column(c).to_pylist() for c in cols}
    return [{c: arrays[c][i] for c in cols} for i in range(n)]


def extract_gt_xy(row: dict) -> np.ndarray:
    """(N_FUTURE, 2) float64 ground truth XY in window-start frame."""
    future = np.array(row["future_pose_ego"], dtype=np.float64)
    return future[:N_FUTURE, :2]


def load_ledger(path: Path) -> tuple[set, list[dict]]:
    done, records = set(), []
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done.add((rec["uuid"], rec.get("window_idx", 0)))
                records.append(rec)
    return done, records


def append_ledger(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")


def write_summary(out_path: Path, model: str, dataset: str, K: int,
                  records: list[dict], skipped: list, elapsed_s: float,
                  manifest_path: str) -> None:
    agg: dict[str, list[float]] = {}
    for rec in records:
        for key, val in rec.items():
            if key.startswith(("minade", "minfde")):
                agg.setdefault(key, []).append(val)

    metrics = {}
    for key in sorted(agg):
        arr = np.array(agg[key])
        metrics[key] = float(arr.mean())
        metrics[f"{key}_std"] = float(arr.std())

    summary = {
        "model": model,
        "dataset": dataset,
        "K": K,
        "n_ok": len(records),
        "n_skip": len(skipped),
        "elapsed_s": round(elapsed_s, 1),
        "oracle_selection": "full_horizon",
        "manifest": manifest_path,
        "metrics": metrics,
        "skipped": skipped[:50],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)


def save_predictions(pred_dir: Path, uuid: str, window_idx: int,
                     pred_xy: np.ndarray) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "uuid": uuid,
        "window_idx": window_idx,
        "K": int(pred_xy.shape[0]),
        "T": int(pred_xy.shape[1]),
        "modes_xy": pred_xy.astype(np.float16).ravel().tolist(),
    }
    with open(pred_dir / "predictions.jsonl", "a") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def get_adapter(model_name: str, args):
    from bench_adapters import REGISTRY
    if model_name not in REGISTRY:
        print(f"Unknown model: {model_name}")
        print(f"Available: {', '.join(sorted(REGISTRY))}")
        raise SystemExit(1)
    module_path, class_name = REGISTRY[model_name]
    import importlib
    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)
    return cls(model_name, args)


def main():
    ap = argparse.ArgumentParser(
        description="Unified trajectory benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True, help="Path to manifest parquet")
    ap.add_argument("--data-dir", help="Root for relative paths (default: manifest parent)")
    ap.add_argument("--out", required=True, help="Summary JSON output")
    ap.add_argument("--ledger", help="Per-window JSONL (default: <out>.jsonl)")
    ap.add_argument("--predictions-dir", help="Save raw (K,T,2) predictions")
    ap.add_argument("--limit", type=int, help="Max windows")
    ap.add_argument("--pred-rate-hz", type=float, default=10.0,
                    help="sample rate of the adapter's output; "
                         "GT is subsampled to match (default 10)")
    ap.add_argument("--dataset", help="Dataset name for summary (default: manifest parent dir)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", action="store_true")

    # Adapter-specific (unused args silently ignored by adapters that don't need them)
    ap.add_argument("--ckpt", help="Checkpoint path")
    ap.add_argument("--conditioning", choices=["uncond", "goal"], default="uncond")
    ap.add_argument("--n-gpus", type=int, default=1)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--diffusion-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--input-format", choices=["v3", "4cam"], default="v3")
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    data_dir = Path(args.data_dir) if args.data_dir else manifest_path.parent
    out_path = Path(args.out)
    ledger_path = Path(args.ledger) if args.ledger else out_path.with_suffix(".jsonl")
    pred_dir = Path(args.predictions_dir) if args.predictions_dir else None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"manifest: {manifest_path}", flush=True)
    rows = load_manifest(manifest_path)
    if args.limit:
        rows = rows[:args.limit]
    n_total = len(rows)
    print(f"  {n_total} windows", flush=True)

    done_keys, prior_records = set(), []
    if args.resume:
        done_keys, prior_records = load_ledger(ledger_path)
        if done_keys:
            print(f"  resuming: {len(done_keys)} already done", flush=True)

    adapter = get_adapter(args.model, args)
    print(f"model: {adapter.name} (K={adapter.K})", flush=True)
    adapter.setup(args.device, manifest_path=manifest_path, data_dir=data_dir)

    dataset_name = args.dataset or manifest_path.parent.name
    records = list(prior_records)
    skipped: list[dict] = []
    t0 = time.time()
    n_new = 0

    for i, row in enumerate(rows, 1):
        uuid = row["uuid"]
        widx = row.get("window_idx", 0)

        if (uuid, widx) in done_keys:
            continue

        t_win = time.time()
        try:
            result = adapter.predict(row, data_dir)
        except Exception as e:
            skipped.append({"uuid": uuid, "window_idx": widx, "error": repr(e)[:200]})
            if len(skipped) <= 5:
                print(f"  SKIP {uuid} w{widx}: {e!r:.80}", flush=True)
            continue

        if result is None:
            continue

        pred_xy = result
        gt_xy = extract_gt_xy(row)
        m = compute_metrics(pred_xy, gt_xy, adapter.K, rate_hz=args.pred_rate_hz)
        if not m:
            continue
        m["uuid"] = uuid
        m["window_idx"] = widx
        m["elapsed_s"] = round(time.time() - t_win, 3)

        append_ledger(ledger_path, m)
        records.append(m)
        n_new += 1

        if pred_dir is not None:
            save_predictions(pred_dir, uuid, widx, pred_xy)

        ade_key = f"minade{adapter.K}_6.4s"
        if n_new % 5 == 0 or i == n_total:
            vals = [r[ade_key] for r in records if ade_key in r]
            mean_ade = np.mean(vals) if vals else float("nan")
            print(
                f"  [{len(done_keys)+n_new}/{n_total}] {uuid[:12]}..  "
                f"minade{adapter.K}@6.4={m.get(ade_key, float('nan')):.4f}  "
                f"running={mean_ade:.4f}m  {(time.time()-t0)/60:.1f}min",
                flush=True,
            )

    elapsed_total = time.time() - t0
    write_summary(out_path, adapter.name, dataset_name, adapter.K,
                  records, skipped, elapsed_total, str(manifest_path))

    ade_key = f"minade{adapter.K}_6.4s"
    vals = [r[ade_key] for r in records if ade_key in r]
    final_ade = np.mean(vals) if vals else float("nan")
    print(
        f"\n{adapter.name} on {dataset_name}: "
        f"minade{adapter.K}@6.4s = {final_ade:.4f}m  "
        f"n_ok={len(records)} n_skip={len(skipped)}  "
        f"{elapsed_total/60:.1f}min",
        flush=True,
    )
    print(f"  summary: {out_path}", flush=True)
    print(f"  ledger:  {ledger_path}", flush=True)

    adapter.teardown()


if __name__ == "__main__":
    main()
