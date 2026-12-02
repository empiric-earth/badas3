#!/usr/bin/env python3
"""Compare re-run badas3 plans and verdicts with the shipped ones.

Reports, for the two BADAS rows (badas3_320, the K-way pick, and exp002, the head's own pick): how far
each clip's plan moved (max abs difference, metres), how many clips picked a different candidate, which
verdicts changed, and the pass counts against the shipped ones. Writes the full record to --out and exits 0
only when, for both rows, the pass count is equal, no verdict changed and no pick changed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = (("badas3_320", "badas3 3.2.0", "pick"), ("exp002", "exp002", "base_pick"))


def compare(new_plans: Path, shipped_plans: Path, new_scores: str, shipped_scores: str):
    new, old = pd.read_csv(new_scores), pd.read_csv(shipped_scores)
    assert list(new.uuid) == list(old.uuid), "the two score files cover different clips"
    rec, ok = {}, True
    for key, label, pick_key in ROWS:
        dmax, picks = [], 0
        for u in old.uuid:
            p, q = np.load(new_plans / u / f"{key}.npy"), np.load(shipped_plans / u / f"{key}.npy")
            dmax.append(float(np.abs(p - q).max()))
            picks += (json.load(open(new_plans / u / "plan_info.json"))[pick_key]
                      != json.load(open(shipped_plans / u / "plan_info.json"))[pick_key])
        col = f"{key}_verdict"
        flipped = [dict(uuid=u, shipped=o, new=n) for u, o, n in zip(old.uuid, old[col], new[col]) if o != n]
        p_new, p_old = int((new[col] == "pass").sum()), int((old[col] == "pass").sum())
        ok &= p_new == p_old and not flipped and not picks
        rec[label] = dict(passes_new=p_new, passes_shipped=p_old, verdicts_changed=len(flipped), flipped=flipped,
                          picks_changed=int(picks),
                          plan_max_abs_m=dict(median=float(np.median(dmax)), max=float(max(dmax))))
        print(f"   {label:14s} passes {p_new} (shipped {p_old})  verdicts changed {len(flipped)}  "
              f"picks changed {picks}  plan |d| median {np.median(dmax):.4f} m, max {max(dmax):.4f} m")
    return rec, ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-plans", type=Path, required=True)
    ap.add_argument("--shipped-plans", type=Path, required=True)
    ap.add_argument("--new-scores", required=True)
    ap.add_argument("--shipped-scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec, ok = compare(a.new_plans, a.shipped_plans, a.new_scores, a.shipped_scores)
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"   record: {a.out}")
    print("== both rows reproduce the shipped pass counts, verdicts and picks" if ok
          else "FAIL: a pass count, a verdict or a pick moved")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
