#!/usr/bin/env python3
"""Score the DCA-Bench roster: every row at one fixed contact threshold.

    python scripts/dca_bench_score.py \
        --roster benchmarks/dca_bench/roster.csv \
        --inputs /path/to/final100_2026-10-08 \
        --out-dir benchmarks/dca_bench/results

``--inputs`` holds ``T/<uuid>/tier3_export_smoothed.json`` (the
reconstruction) and ``plans/<uuid>/{exp002,badas3_320}.npy``
(``dca_bench_plans.py``); the S3 copy is named in the bench README. Rows:
recorded (the human), full brake, exp002 and badas3 3.2.0. The bench has one
metric: passes out of the 100 roster clips. A flagged plan is not a pass.

Writes ``scores.csv`` (one row per clip) and ``summary.csv``/``summary.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from badas_autonomy.evaluation.crash import dca_bench as dca  # noqa: E402
from badas_autonomy.evaluation.crash import tier3  # noqa: E402

SUMMARY_ROWS = [("recorded", "human (recorded)"), ("full_brake", "full brake"),
                ("exp002", "exp002"), ("badas3_320", "badas3 3.2.0")]


def score_clip(r, inputs: Path, tol: float) -> dict:
    U = r.uuid
    clip = tier3.parse_tier3(inputs / "T" / U / "tier3_export_smoothed.json", uuid=U)
    w = dca.scoring_window(clip, U, float(r.anchor_t), float(r.horizon_s))
    P = inputs / "plans" / U
    plans = {n: dca.model_plan(np.load(P / f"{n}.npy"), w) for n in ("exp002", "badas3_320")}
    s = dca.score_window(w, float(r.v0_ms), plans, tol=tol)
    return dict(uuid=U, anchor_t=r.anchor_t, horizon_s=r.horizon_s, contact_tol_m=tol, **s)


def summarise(d: pd.DataFrame) -> pd.DataFrame:
    """Passes out of the roster, one number per row."""
    return pd.DataFrame([dict(row=label, passes=int((d[f"{k}_verdict"] == "pass").sum()),
                              clips=len(d)) for k, label in SUMMARY_ROWS])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--contact-tolerance-m", type=float, default=dca.CONTACT_TOLERANCE_M)
    a = ap.parse_args()
    inputs, out = Path(a.inputs), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    roster = pd.read_csv(a.roster)
    d = pd.DataFrame([score_clip(r, inputs, a.contact_tolerance_m) for r in roster.itertuples()])
    d.to_csv(out / "scores.csv", index=False)
    s = summarise(d)
    s.to_csv(out / "summary.csv", index=False)
    json.dump(dict(contact_tolerance_m=a.contact_tolerance_m, clips=len(d),
                   rows=s.to_dict(orient="records")), open(out / "summary.json", "w"), indent=1)
    print(s.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
