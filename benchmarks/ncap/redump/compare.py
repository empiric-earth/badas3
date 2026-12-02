#!/usr/bin/env python3
"""Compare a re-dumped row with the shipped one at three levels: the plans, the pair
verdicts and the fixed-commit table.

    python compare.py --rows badas3_3_2_0 badas3_3_2_0_3cam150 \
        --new <work>/rows --shipped <work>/hf --fixed-new <work>/fixed --fixed-shipped <hf>/results/fixed_commit \
        --out <work>/redump_check.json

Layouts: `<new>/<row>/preds.parquet`, `<new>/<row>/score/{ledger.jsonl,pairs.csv,summary.csv}`;
`<shipped>/predictions/<row>/preds.parquet`, `<shipped>/results/<row>/score/...` (the HF mirror).

Nothing here is a tolerance: every level reports what moved and by how much, and the
verdict line says whether the re-dump reproduces the shipped verdicts exactly, or to
within how many pairs. A missing row or a window count that does not match is an error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERDICT_COLS = ("crash_twin_avoided", "nocrash_twin_intervened", "paired_pass", "cell_band")
TABLE_COLS = ("norm", "fp", "pairs_pass", "green", "inframe")
OFFSETS = ("0.5", "0.25", "0")


def plans(new: Path, shipped: Path) -> dict:
    a = pd.read_parquet(new).set_index(["uuid", "window_idx"]).sort_index()
    b = pd.read_parquet(shipped).set_index(["uuid", "window_idx"]).sort_index()
    if len(a) != len(b) or not a.index.equals(b.index):
        raise SystemExit(f"{new}: {len(a)} windows against {len(b)} shipped, or different keys")
    if set(a.model) != set(b.model):
        raise SystemExit(f"{new}: plan {set(a.model)} against shipped {set(b.model)}")
    xa = np.stack([np.asarray(list(v), dtype=np.float64) for v in a.pred_xy])
    xb = np.stack([np.asarray(list(v), dtype=np.float64) for v in b.pred_xy])
    d = np.linalg.norm(xa - xb, axis=-1)          # (N, 64) metres per step
    per_window = d.max(axis=1)
    final = d[:, -1]
    ct_ok = bool(np.allclose(a.commit_time.values, b.commit_time.values))
    q = lambda v, p: float(np.quantile(v, p))
    return {
        "windows": int(len(a)), "commit_time_identical": ct_ok,
        "max_dev_m": {"median": q(per_window, .5), "p90": q(per_window, .9), "p99": q(per_window, .99),
                      "max": float(per_window.max())},
        "endpoint_dev_m": {"median": q(final, .5), "p90": q(final, .9), "max": float(final.max())},
        "windows_within_1cm": int((per_window < 0.01).sum()),
        "windows_within_10cm": int((per_window < 0.10).sum()),
        "windows_over_1m": int((per_window >= 1.0).sum()),
        "worst": [{"uuid": k[0], "window_idx": int(k[1]), "max_dev_m": float(v)}
                  for k, v in sorted(zip(a.index, per_window), key=lambda kv: -kv[1])[:10]],
    }


def swaps(new_preds: Path, shipped_preds: Path, modes: Path, cut_m: float = 1.0) -> dict | None:
    """Split the deviating windows into two kinds using the dump's own K logits: a window
    whose plan moved more than `cut_m` picked a different candidate (the six candidates
    are metres apart; numeric noise on one candidate is centimetres), and the top-two
    logit margin says whether that pick was a near-tie. No shipped logits exist, so this
    reads only the new dump's margins."""
    if not modes.is_file():
        return None
    a = pd.read_parquet(new_preds).set_index(["uuid", "window_idx"]).sort_index()
    b = pd.read_parquet(shipped_preds).set_index(["uuid", "window_idx"]).sort_index()
    m = pd.read_parquet(modes).set_index(["uuid", "window_idx"]).sort_index()
    xa = np.stack([np.asarray(list(v), dtype=np.float64) for v in a.pred_xy])
    xb = np.stack([np.asarray(list(v), dtype=np.float64) for v in b.pred_xy])
    dev = np.linalg.norm(xa - xb, axis=-1).max(axis=1)
    lg = np.stack(m.logits.values); srt = np.sort(lg, axis=1); margin = srt[:, -1] - srt[:, -2]
    sw = dev > cut_m
    q = lambda v, p: float(np.quantile(v, p)) if len(v) else None
    return {
        "cut_m": cut_m, "swapped_windows": int(sw.sum()), "swapped_share": float(sw.mean()),
        "margin_swapped": {"median": q(margin[sw], .5), "p90": q(margin[sw], .9), "max": float(margin[sw].max()) if sw.any() else None},
        "margin_others": {"median": q(margin[~sw], .5), "p10": q(margin[~sw], .1)},
        "swapped_with_margin_under_0.1": float((margin[sw] < 0.1).mean()) if sw.any() else None,
        "swapped_with_margin_under_0.3": float((margin[sw] < 0.3).mean()) if sw.any() else None,
        "same_candidate_dev_m": {"median": q(dev[~sw], .5), "p99": q(dev[~sw], .99), "max": float(dev[~sw].max())},
    }


def verdicts(new: Path, shipped: Path, plan: str) -> dict:
    a = pd.read_csv(new); b = pd.read_csv(shipped)
    a = a[a.plan == plan].set_index("pair").sort_index()
    b = b[b.plan == plan].set_index("pair").sort_index()
    if len(a) == 0 or not a.index.equals(b.index):
        raise SystemExit(f"{new}: {len(a)} pairs for {plan} against {len(b)} shipped, or different pairs")
    out = {"pairs": int(len(a)), "changed": {}, "changed_pairs": []}
    for c in VERDICT_COLS:
        diff = a[c].values != b[c].values
        out["changed"][c] = int(diff.sum())
        for p in a.index[diff]:
            out["changed_pairs"].append({"pair": p, "column": c, "new": _py(a.at[p, c]), "shipped": _py(b.at[p, c])})
    for c in ("cell_subscore", "reaction_margin_s"):
        if c in a and c in b:
            d = np.abs(a[c].astype(float).values - b[c].astype(float).values)
            d = d[np.isfinite(d)]
            out[f"{c}_max_abs_dev"] = float(d.max()) if len(d) else None
    return out


def summary(new: Path, shipped: Path, plan: str) -> dict:
    a = pd.read_csv(new); b = pd.read_csv(shipped)
    a = a[a.plan == plan].iloc[0]; b = b[b.plan == plan].iloc[0]
    only = set(a.index) ^ set(b.index)
    if only:
        raise SystemExit(f"{new}: summary columns differ from the shipped file: {sorted(only)}")
    cols = [c for c in a.index if c != "plan" and pd.api.types.is_number(a[c])]
    return {c: {"new": _py(a[c]), "shipped": _py(b[c])} for c in cols if not np.isclose(float(a[c]), float(b[c]), equal_nan=True)}


def table(fixed_new: Path, fixed_shipped: Path, rows: list[str]) -> dict:
    out = {}
    for off in OFFSETS:
        f = f"fixed_commit_lc{off}.csv"
        a = pd.read_csv(fixed_new / f).set_index("row"); b = pd.read_csv(fixed_shipped / f).set_index("row")
        out[f"lc-{off}"] = {}
        for r in rows:
            if r not in a.index or r not in b.index:
                raise SystemExit(f"{f}: row {r} missing")
            out[f"lc-{off}"][r] = {c: {"new": _py(a.at[r, c]), "shipped": _py(b.at[r, c]),
                                       "delta": _py(a.at[r, c] - b.at[r, c])} for c in TABLE_COLS}
    return out


def _py(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--new", required=True, type=Path)
    ap.add_argument("--shipped", required=True, type=Path)
    ap.add_argument("--fixed-new", type=Path)
    ap.add_argument("--fixed-shipped", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    rep = {"rows": {}}
    for row in a.rows:
        plan = f"{row}_argmax"
        n, s = a.new / row, a.shipped
        r = {"plans": plans(n / "preds.parquet", s / "predictions" / row / "preds.parquet"),
             "candidate_swaps": swaps(n / "preds.parquet", s / "predictions" / row / "preds.parquet", n / "modes.parquet"),
             "verdicts": verdicts(n / "score/pairs.csv", s / "results" / row / "score/pairs.csv", plan),
             "summary_changes": summary(n / "score/summary.csv", s / "results" / row / "score/summary.csv", plan)}
        rep["rows"][row] = r
        p, v = r["plans"], r["verdicts"]
        print(f"== {row}")
        print(f"   plans: {p['windows']} windows; max deviation median {p['max_dev_m']['median']:.4f} m, "
              f"p90 {p['max_dev_m']['p90']:.4f} m, max {p['max_dev_m']['max']:.3f} m; "
              f"{p['windows_within_1cm']} within 1 cm, {p['windows_over_1m']} over 1 m")
        if r["candidate_swaps"]:
            c = r["candidate_swaps"]
            print(f"   candidates: {c['swapped_windows']} windows ({c['swapped_share']:.1%}) picked another candidate; "
                  f"their top-2 logit margin median {c['margin_swapped']['median']:.3f} vs {c['margin_others']['median']:.3f} elsewhere, "
                  f"{c['swapped_with_margin_under_0.1']:.0%} under 0.1; same-candidate windows deviate "
                  f"median {c['same_candidate_dev_m']['median'] * 100:.1f} cm, max {c['same_candidate_dev_m']['max'] * 100:.0f} cm")
        print(f"   verdicts: {v['pairs']} pairs; changed " +
              ", ".join(f"{c} {v['changed'][c]}" for c in VERDICT_COLS))
        for c, d in r["summary_changes"].items():
            print(f"   summary {c}: {d['shipped']} -> {d['new']}")
    if a.fixed_new and a.fixed_shipped:
        rep["fixed_commit"] = table(a.fixed_new, a.fixed_shipped, a.rows)
        print("== fixed-commit table")
        for off, rows in rep["fixed_commit"].items():
            for r, cols in rows.items():
                print(f"   {off:8s} {r:24s} " + "  ".join(f"{c} {cols[c]['shipped']:.3f}->{cols[c]['new']:.3f}"
                                                       if isinstance(cols[c]['new'], float) else f"{c} {cols[c]['shipped']}->{cols[c]['new']}"
                                                       for c in ("norm", "fp", "pairs_pass")))
    changed = sum(sum(r["verdicts"]["changed"].values()) for r in rep["rows"].values())
    rep["verdict"] = ("every pair verdict reproduced" if changed == 0
                      else f"{changed} verdict cells differ from the shipped rows (see changed_pairs)")
    print(f"   VERDICT: {rep['verdict']}")
    print("   (a byte comparison against the fixed-commit table, not the pass/fail criterion "
          "-- envelope.py against envelope.json decides that; see README's 'What a redump "
          "reproduces')")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
