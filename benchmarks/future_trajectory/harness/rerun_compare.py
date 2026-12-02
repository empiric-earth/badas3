#!/usr/bin/env python3
"""Compare a re-run of the K-way rows with the shipped ledgers, window for window.

The level-2 rule (benchmarks/future_trajectory/README.md, "Re-running the K-way rows";
golden.json `rerun`): in the shipped K-way environment, on the GPU class a cell was run on,
a re-run is bit-identical to the shipped per-window ledgers, so the comparison is exact by
default. On another GPU generation the same environment moves the cell means by millimetres:
golden.json `rerun.tolerance` is the rule there: every cell mean within 1 cm or 2 % of its
value, whichever is larger (compare_means).
Outside that environment it drifts, and the drift is not a match.

Two callers share this module: benchmarks/future_trajectory/rerun/run.sh --compare (a local
directory of shipped ledgers) and benchmarks/future_trajectory/harness/rescore_check.py --rerun (the
ledgers golden.json cites on the HF mirror, plus golden.json's summary metrics).
Standard library only, so it runs under either environment's interpreter.

    python benchmarks/future_trajectory/harness/rerun_compare.py <re-run dir> <shipped ledger dir> [--sets "A B"] [--rows "A B"] [--atol M]

<re-run dir> is what rerun/run.sh writes: its <work>/out, or the results_local/
or results/ directory inside it. <shipped ledger dir> holds <family>_<set>.jsonl, as in
the mirror's results.tar under results/local/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# launcher row -> the family golden.json and results.tar name
FAMILY = {"head": "kway_camv0_video_wp", "fewshot": "kway_camv0fs_video_wp",
          "sensor": "kway_sensor_video_wp", "history": "kway_sensor_pose_wp"}
ROW = {f: r for r, f in FAMILY.items()}
NOT_METRICS = ("window_idx", "elapsed_s")


def find(rerun_dir: Path, family: str, dataset: str, ext: str) -> Path | None:
    """The re-run's file for one cell, under the name golden.json cites (results_local/) or
    the one badas3.eval writes (results/kway_<row>_<set>)."""
    for d in (rerun_dir, rerun_dir / "results_local", rerun_dir / "out" / "results_local"):
        if (p := d / f"{family}_{dataset}{ext}").exists():
            return p
    for d in (rerun_dir, rerun_dir / "results", rerun_dir / "out" / "results"):
        if (p := d / f"kway_{ROW[family]}_{dataset}{ext}").exists():
            return p
    return None


def load_ledger(path: Path) -> dict[tuple[str, int], dict]:
    recs = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs[(r["uuid"], r.get("window_idx", 0))] = r
    return recs


def compare_ledgers(new: dict, old: dict, atol: float = 0.0) -> dict:
    """Every numeric field of every window; a window matches when no field differs by more than atol."""
    common = set(new) & set(old)
    mets = sorted({k for w in old.values() for k, v in w.items()
                   if isinstance(v, (int, float)) and k not in NOT_METRICS})
    worst, where, matched, minade6 = 0.0, None, 0, 0.0
    for key in common:
        ok = True
        for m in mets:
            a, b = new[key].get(m), old[key][m]
            d = float("inf") if a is None else abs(a - b)
            if d > atol:
                ok = False
            if d > worst:
                worst, where = d, (key, m, a, b)
            if m == "minade6_6.4s":
                minade6 = max(minade6, d)
        matched += ok
    return {"windows": len(old), "windows_new": len(new), "windows_common": len(common),
            "windows_match": matched, "metrics": len(mets), "max_abs_diff": worst, "worst": where,
            "max_abs_diff_minade6_6.4s": minade6,
            "ok": len(common) == len(new) == len(old) and matched == len(common)}


def compare_summary(new: dict, golden: dict, atol: float = 0.0) -> dict:
    """Every key of golden's summary metrics, the _std ones included."""
    diffs = {k: (abs(new[k] - v) if k in new else float("inf")) for k, v in golden.items()}
    bad = sorted(k for k, d in diffs.items() if d > atol)
    worst = max(diffs, key=diffs.get, default=None)
    return {"keys": len(golden), "keys_match": len(golden) - len(bad), "bad": bad,
            "max_abs_diff": diffs[worst] if worst else 0.0, "worst": worst, "ok": not bad}


def compare_means(new: dict, golden: dict, tol: dict) -> dict:
    """The cross-machine rule of golden.json `rerun`: every cell mean of golden (the _std keys are not means) within the
    tolerance. `tol` is golden's `rerun.tolerance`, {"abs_m": A, "rel": R}: |diff| <= max(A, R x value), one generic rule
    for every metric (1 cm or 2 % of the cell mean, whichever is larger). The rule for a re-run in the K-way environment
    on another GPU generation than the cell's. `max_abs_diff_m` is by metric family (the name up to its first underscore)."""
    worst, bad = {}, []
    for k, v in golden.items():
        if k.endswith("_std"):
            continue
        fam = k.split("_", 1)[0]
        d = abs(new[k] - v) if k in new else float("inf")
        worst[fam] = max(worst.get(fam, 0.0), d)
        if d > max(float(tol.get("abs_m", 0.0)), float(tol.get("rel", 0.0)) * abs(v)):
            bad.append(k)
    return {"tolerance": dict(tol), "max_abs_diff_m": worst, "bad": sorted(bad), "ok": not bad}


def tolerance_text(tol: dict) -> str:
    """The rule `tol` states, for the report line."""
    return (f"rerun.tolerance (every cell mean within {float(tol.get('abs_m', 0.0)) * 100:g} cm or "
            f"{float(tol.get('rel', 0.0)) * 100:g} % of its value, whichever is larger")


def table(rows: list[dict]) -> str:
    """rows: {name, set, ledger: compare_ledgers | None, summary: compare_summary | None, error: str | None}."""
    out = ["| cell | set | windows match | metrics | max |diff| minADE6@6.4s (m) | max |diff| any metric (m) | summary keys match | verdict |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        led, summ = r.get("ledger"), r.get("summary")
        if r.get("error"):
            out.append(f"| {r['name']} | {r['set']} | - | - | - | {r['error']} | - | FAIL |")
            continue
        w = led["worst"]
        worst = f"{led['max_abs_diff']:.3e}" + (f" ({w[1]})" if w else "")
        n = f"{led['windows_match']}/{led['windows']}"
        if not led["windows_new"] == led["windows_common"] == led["windows"]:
            n += f" (re-run {led['windows_new']}, common {led['windows_common']})"
        s = f"{summ['keys_match']}/{summ['keys']}" if summ else "-"
        ok = led["ok"] and (summ is None or summ["ok"])
        out.append(f"| {r['name']} | {r['set']} | {n} | {led['metrics']} | {led['max_abs_diff_minade6_6.4s']:.3e} | {worst} | {s} | "
                   f"{'MATCH' if ok else 'WITHIN TOLERANCE' if (r.get('tolerance') or {}).get('ok') else 'DIFFERS'} |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rerun_dir", type=Path)
    ap.add_argument("shipped_dir", type=Path)
    ap.add_argument("--sets", default="nuscenes av2-sensor av2-tbv waymo gold-eval-644 chunk99-eval-100 nexar_3d_recon nexar_manual_gt")
    ap.add_argument("--rows", default="head sensor fewshot history")
    ap.add_argument("--atol", type=float, default=0.0, help="metres; 0 (the default) is the level-2 rule")
    a = ap.parse_args()
    rows, fails = [], 0
    for s in a.sets.split():
        for r in a.rows.split():
            fam = FAMILY[r]
            new_p, old_p = find(a.rerun_dir, fam, s, ".jsonl"), a.shipped_dir / f"{fam}_{s}.jsonl"
            row = {"name": fam, "set": s}
            if new_p is None or not old_p.exists():
                row["error"] = f"no {'re-run' if new_p is None else 'shipped'} ledger"
            else:
                row["ledger"] = compare_ledgers(load_ledger(new_p), load_ledger(old_p), a.atol)
            fails += bool(row.get("error")) or not row["ledger"]["ok"]
            rows.append(row)
    print(table(rows))
    print(f"\n{len(rows) - fails}/{len(rows)} cells match the shipped ledgers"
          f"{' exactly' if a.atol == 0 else f' within {a.atol} m'}, every window and every metric")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
