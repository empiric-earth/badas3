"""Assemble a golden.json from a directory of result files (the cell schema of build_benchmarks_folder.py).

    python -m badas3.eval golden --results results/ --benchmark future_trajectory --out golden.json

Result files are recognised by shape:
  * trajectory summaries (`model`, `dataset`, `K`, `n_ok`, `metrics`) become one cell each;
  * ego-pose result files ({"<set>/<method>": {... "ate_sim3": {...}}}) become one cell per key.
A cell records n_ok (or n_windows_scored), n_windows from the datasets table, coverage, the
metrics, source_file, manifest / source_key, run_utc and, when given, hf pointers. Cells with
fewer than MIN_N windows are dropped as smoke files, and `partial` marks coverage below 95 percent,
the two rules the benchmark applies. Newer files win when two describe the same cell.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
from pathlib import Path
from typing import Dict, Optional, Sequence

MIN_N = 20
PARTIAL_BELOW = 0.95
ALIGN = ("none", "se3", "sim3")
HORIZONS_S = [1.0, 3.0, 4.0, 5.0, 6.4]

DEFAULT_DATASETS = {
    "future_trajectory": {
        "nuscenes":         {"source": "nuScenes v1.0 val", "windows": 272, "ground_truth": "survey-grade localisation"},
        "av2-sensor":       {"source": "Argoverse 2 Sensor", "windows": 150, "ground_truth": "survey-grade localisation"},
        "av2-tbv":          {"source": "Argoverse 2 TbV", "windows": 532, "ground_truth": "survey-grade localisation"},
        "waymo":            {"source": "Waymo Open", "windows": 404, "ground_truth": "survey-grade localisation"},
        "gold-eval-644":    {"source": "NVIDIA PhysicalAI-AV, 644-clip gold split", "windows": 644, "ground_truth": "provider ego tracks"},
        "chunk99-eval-100": {"source": "NVIDIA PhysicalAI-AV chunk 99, 100 clips x 12", "windows": 1200, "ground_truth": "provider ego tracks"},
        "nexar_3d_recon":   {"source": "Nexar, structure-from-motion GT", "windows": 1076, "ground_truth": "3D reconstruction"},
        "nexar_manual_gt":  {"source": "Nexar, curated GPS+IMU GT", "windows": 741, "ground_truth": "curated GPS + IMU"},
    },
    "ego_pose_2s": {
        "nuscenes":        {"source": "nuScenes v1.0 val", "windows": 272, "ground_truth": "survey-grade localisation", "resolution": "256x256 product stream"},
        "av2-sensor":      {"source": "Argoverse 2 Sensor", "windows": 150, "ground_truth": "survey-grade localisation", "resolution": "256x256 product stream"},
        "av2-tbv":         {"source": "Argoverse 2 TbV", "windows": 532, "ground_truth": "survey-grade localisation", "resolution": "256x256 product stream"},
        "waymo":           {"source": "Waymo Open", "windows": 404, "ground_truth": "survey-grade localisation", "resolution": "256x256 product stream"},
        "kitti":           {"source": "KITTI odometry", "windows": 112, "ground_truth": "OXTS GPS + IMU", "resolution": "native"},
        "nvidia-native":   {"source": "NVIDIA PhysicalAI-AV", "windows": 200, "ground_truth": "provider ego tracks", "resolution": "native 1920x1080"},
        "nexar_3d_recon":  {"source": "Nexar, structure-from-motion GT", "windows": 1076, "ground_truth": "3D reconstruction", "resolution": "native"},
        "nexar_manual_gt": {"source": "Nexar, curated GPS+IMU GT", "windows": 741, "ground_truth": "curated GPS + IMU", "resolution": "native"},
    },
    "ego_pose_full_video": {
        "nvidia-native": {"source": "NVIDIA PhysicalAI-AV", "windows": 100, "ground_truth": "provider ego tracks", "resolution": "native 1920x1080"},
        "av2-long":      {"source": "Argoverse 2 Sensor, 15 s segments", "windows": 148, "ground_truth": "survey-grade localisation", "resolution": "native"},
        "waymo-long":    {"source": "Waymo Open, 15 s segments", "windows": 100, "ground_truth": "survey-grade localisation", "resolution": "native"},
        "nexar-long":    {"source": "Nexar, 15 s segments", "windows": 68, "ground_truth": "3D reconstruction", "resolution": "native"},
    },
}
PROTOCOL = {
    "future_trajectory": {
        "task": "predict the ego future path from the observed history ending at t0; GT = driven trajectory, 64 waypoints at 10 Hz (6.4 s), ego frame at t0",
        "candidates_per_window": 6,
        "metrics": {"minade6": "min over K=6 of mean displacement over waypoints up to horizon h, metres",
                    "minfde6": "min over K=6 of displacement at horizon h, metres",
                    "_std": "standard deviation across windows of the per-window minimum"},
        "horizons_s": HORIZONS_S,
        "coverage_rule": f"a cell is partial when n_ok < {PARTIAL_BELOW} x windows; cells with n_ok < {MIN_N} are smoke files, not results",
    },
    "ego_pose_2s": {
        "task": "ego-pose over stateless 2 s windows, 16 frames at 8 Hz, front camera only",
        "metric": "ATE in metres after alignment; median/mean/p90 over windows",
        "alignments": {"none": "nothing fitted; metric scale counts", "se3": "rotation and translation fitted, scale kept",
                       "sim3": "similarity (7-DoF): scale fitted away, shape only"},
        "coverage_rule": f"partial when n < {PARTIAL_BELOW} x windows; n < {MIN_N} is a smoke file, not a result",
        "reference_row": "badas:oracle receives GT speed; never a column winner",
    },
    "ego_pose_full_video": {
        "task": "ego-pose over 15 s segments at native resolution",
        "metric": "ATE in metres after alignment; median/mean/p90 over segments",
        "alignments": {"none": "nothing fitted; metric scale counts", "se3": "rotation and translation fitted, scale kept",
                       "sim3": "similarity (7-DoF): scale fitted away, shape only"},
        "coverage_rule": f"partial when n < {PARTIAL_BELOW} x windows; n < {MIN_N} is a smoke file, not a result",
        "reference_row": "badas:stitcher_oracle / badas:oracle receive GT speed; never a column winner",
    },
}


def utc(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%Y-%m-%d")


def _coverage(n: int, full: Optional[int]):
    if not full:
        return None, None
    return round(n / full, 4), bool(n < PARTIAL_BELOW * full)


def traj_cell(summary: dict, path: str, full: Optional[int], hf: Optional[dict] = None) -> dict:
    """One trajectory cell from a bench.py-schema summary."""
    n = int(summary["n_ok"])
    cov, partial = _coverage(n, full)
    cell = {"family": summary.get("model"), "n_ok": n, "n_windows": full, "coverage": cov, "partial": partial,
            "manifest": summary.get("manifest"), "source_file": os.path.abspath(path), "run_utc": utc(os.path.getmtime(path)),
            "metrics": summary["metrics"]}
    if "config" in summary:
        cell["config"] = summary["config"]
    if hf:
        cell["hf"] = hf
    return cell


def ego_cell(entry: dict, key: str, path: str, full: Optional[int], display: Optional[str] = None,
             hf: Optional[dict] = None) -> dict:
    """One ego-pose cell from a "<set>/<method>" entry of a run.py-schema result."""
    n = int(entry["n"])
    cov, partial = _coverage(n, full)
    cell = {"display": display or key.split("/", 1)[1], "n_windows_scored": n, "n_windows": full, "coverage": cov,
            "partial": partial, "source_file": os.path.abspath(path), "source_key": key, "run_utc": utc(os.path.getmtime(path)),
            "sec_per_window": entry.get("sec_per_window"),
            "metrics": {a: entry[f"ate_{a}"] for a in ALIGN if f"ate_{a}" in entry}}
    if isinstance(entry.get("scale"), dict):
        cell["sim3_scale"] = entry["scale"]
    if hf:
        cell["hf"] = hf
    return cell


def parse_key(k: str):
    """(method, dataset) from "<set>/<method>" or the blessed "S:<method>|<set>" form."""
    if "|" in k:
        m, _, d = k.partition("|")
        for p in ("S:", "L:", "short|", "long|"):
            if m.startswith(p):
                m = m[len(p):]
        return m, d
    d, _, m = k.partition("/")
    return m, d


def collect_cells(results_dir: str, benchmark: str, datasets: Dict[str, dict], model_of: Optional[Dict[str, str]] = None):
    """Scan *.json under results_dir -> {model: {set: cell}}; newest file wins per (model, set)."""
    files = sorted(glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True), key=os.path.getmtime)
    cells: Dict[str, Dict[str, dict]] = {}
    for f in files:
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if not isinstance(j, dict):
            continue
        if benchmark == "future_trajectory":
            if not ({"model", "dataset", "n_ok", "metrics"} <= set(j)):
                continue
            if int(j["n_ok"]) < MIN_N:
                continue
            model = (model_of or {}).get(j["model"], j["model"])
            d = j["dataset"]
            cells.setdefault(model, {})[d] = traj_cell(j, f, datasets.get(d, {}).get("windows"))
        else:
            for k, v in j.items():
                if not (isinstance(v, dict) and "ate_sim3" in v):
                    continue
                m, d = parse_key(k)
                if not m or int(v.get("n", 0)) < MIN_N:
                    continue
                if benchmark == "ego_pose_full_video" and d not in datasets:
                    continue
                model = (model_of or {}).get(m, m)
                cells.setdefault(model, {})[d] = ego_cell(v, k, f, datasets.get(d, {}).get("windows"))
    return cells


def build_golden(results_dir: str, benchmark: str, out: Optional[str] = None, datasets: Optional[Dict[str, dict]] = None,
                 models_config: Optional[Dict[str, dict]] = None, hf: Optional[dict] = None,
                 harness: Optional[dict] = None, extra_protocol: Optional[dict] = None) -> dict:
    if benchmark not in DEFAULT_DATASETS:
        raise ValueError(f"benchmark must be one of {sorted(DEFAULT_DATASETS)}")
    datasets = datasets or DEFAULT_DATASETS[benchmark]
    cells = collect_cells(results_dir, benchmark, datasets)
    golden = {
        "benchmark": f"BADAS-3.0 {benchmark.replace('_', ' ')} benchmark",
        "version": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        "generator": "badas3.eval.golden",
        "protocol": {**PROTOCOL[benchmark], **(extra_protocol or {})},
        "hf": hf or {}, "harness": harness or {"package": "badas3.eval", "entry": "python -m badas3.eval run"},
        "datasets": datasets,
        "models": {m: {"config": (models_config or {}).get(m, {}), "results": cells[m]} for m in sorted(cells)},
    }
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(golden, open(out, "w"), indent=1)
    return golden


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="directory scanned recursively for result JSON files")
    ap.add_argument("--benchmark", choices=sorted(DEFAULT_DATASETS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", help="JSON table {set: {source, windows, ground_truth[, resolution]}} (default built in)")
    ap.add_argument("--models-config", help="JSON {model: {...configuration facts...}}")
    a = ap.parse_args(argv)
    datasets = json.load(open(a.datasets)) if a.datasets else None
    models_config = json.load(open(a.models_config)) if a.models_config else None
    g = build_golden(a.results, a.benchmark, a.out, datasets, models_config)
    n = sum(len(v["results"]) for v in g["models"].values())
    print(f"[golden] {len(g['models'])} models, {n} cells -> {a.out}", flush=True)
    return g


if __name__ == "__main__":
    main()
