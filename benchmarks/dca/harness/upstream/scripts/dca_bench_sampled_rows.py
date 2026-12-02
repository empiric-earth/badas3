#!/usr/bin/env python3
"""DCA-Bench rows for the external planners: Alpamayo, Qwen-Drive, SimWAM (#459).

    # SageMaker dump parquets -> plans/<uuid>/<label>.npy, (K, 40, 2)
    python scripts/dca_bench_sampled_rows.py collect \
        --preds shards/preds_alpamayo_r1_front_seed0_shard*.parquet \
        --poses-manifest stage/slice/manifest.parquet --label alpamayo_r1_front --K 6 \
        --out /tmp/dca/plans

    # every draw at the bench's one threshold -> per_draw.csv, summary.csv
    python scripts/dca_bench_sampled_rows.py score \
        --roster benchmarks/dca_bench/roster.csv --inputs /tmp/dca \
        --rows alpamayo_r1_front alpamayo_15_front --out-dir benchmarks/dca_bench/results/external

The bench has one metric, passes out of the 100 roster clips. A sampled row
is its passes averaged over the K draws, with the min–max over draws written
beside it (#357); a single-draw row (K=1) is just its passes. Each draw is one
plan scored exactly like the badas3 rows (``dca_bench.model_plan`` then
``dca_bench.check``; a flagged plan is not a pass).

``collect`` checks that the staged cut pose is the identity, so ``pred_xy`` is
already in the cut's frame for a dump run on this staging; the dump itself
carries no pose to check against.
"""
from __future__ import annotations

import argparse
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from badas_autonomy.evaluation.crash import dca_bench as dca  # noqa: E402
from badas_autonomy.evaluation.crash import tier3  # noqa: E402

N_STEPS = int(round(dca.HORIZON_S / dca.DT))          # 40


def collect(a) -> int:
    files = sorted({f for pat in a.preds for f in glob(pat)})
    if not files:
        raise SystemExit(f"no parquet matches {a.preds}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    poses = pd.read_parquet(a.poses_manifest).set_index("uuid")
    for u, p in poses.present_pose_ego.items():
        if not np.allclose(np.stack(p)[-1], [0, 0, 0, 0, 0, 0, 1], atol=1e-9):
            raise AssertionError(f"{u}: cut pose is not the identity; pred_xy is not in the cut frame")
    # A sampled dump names its draws <label>_k<k>; a single-draw one (SimWAM,
    # Qwen-Drive: the vendor calls infer once, #357) names its plan <label>.
    names = [a.label] if a.K == 1 else [f"{a.label}_k{k}" for k in range(a.K)]
    df_all = df[df.model.str.startswith(f"{a.label}_k") | (df.model == a.label)]
    df = df_all[df_all.model.isin(names)]
    if df.duplicated(["uuid", "model"]).any():
        raise ValueError("a (clip, draw) appears twice across the shard files")
    out, n = Path(a.out), 0
    for u, g in df.groupby("uuid"):
        g = g.set_index("model")
        missing = [m for m in names if m not in g.index]
        if missing:
            raise ValueError(f"{u}: draws {missing} missing")
        xy = np.stack([np.stack(g.loc[m, "pred_xy"])[:N_STEPS] for m in names])   # (K, 40, 2)
        (out / u).mkdir(parents=True, exist_ok=True)
        np.save(out / u / f"{a.label}.npy", xy)
        n += 1
    extra = sorted(set(df_all.model) - set(names))
    if extra:
        raise ValueError(f"the dump carries draws beyond --K {a.K}: {extra[:3]}...")
    if a.expect_clips is not None and n != a.expect_clips:
        raise ValueError(f"{n} clips collected, expected {a.expect_clips}")
    print(f"{a.label}: {n} clips x {a.K} draws from {len(files)} file(s) -> {out}")
    return 0


def score(a) -> int:
    inputs, out = Path(a.inputs), Path(a.out_dir)
    plans_dir = Path(a.plans) if a.plans else inputs / "plans"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in pd.read_csv(a.roster).itertuples():
        clip = tier3.parse_tier3(inputs / "T" / r.uuid / "tier3_export_smoothed.json", uuid=r.uuid)
        w = dca.scoring_window(clip, r.uuid, float(r.anchor_t), float(r.horizon_s))
        for name in a.rows:
            f = plans_dir / r.uuid / f"{name}.npy"
            if not f.exists():
                raise FileNotFoundError(f"{f}: every roster clip needs every row's plans")
            for k, xy in enumerate(np.load(f)):
                v = dca.check(dca.model_plan(xy, w), w, a.contact_tolerance_m)
                rows.append(dict(uuid=r.uuid, row=name, draw=k, horizon_s=r.horizon_s,
                                 verdict=v.verdict, min_gap=round(float(v.min_distance_m), 2)))
    d = pd.DataFrame(rows)
    d.to_csv(out / "per_draw.csv", index=False)
    summary = []
    for name, g in d.groupby("row", sort=False):
        by_k = (g.verdict == "pass").groupby(g.draw).sum()
        summary.append(dict(row=name, passes=round(by_k.mean(), 2), passes_min=int(by_k.min()),
                            passes_max=int(by_k.max()), draws=len(by_k), clips=g.uuid.nunique()))
    s = pd.DataFrame(summary)
    s.to_csv(out / "summary.csv", index=False)
    print(s.to_string(index=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--preds", nargs="+", required=True, help="dump parquets or globs")
    c.add_argument("--poses-manifest", required=True, help="the staged slice/manifest.parquet")
    c.add_argument("--label", required=True)
    c.add_argument("--K", type=int, default=6)
    c.add_argument("--out", required=True, help="plans directory")
    c.add_argument("--expect-clips", type=int, help="fail unless exactly this many clips (the roster)")
    s = sub.add_parser("score")
    s.add_argument("--roster", required=True)
    s.add_argument("--inputs", required=True, help="holds T/<uuid>/")
    s.add_argument("--plans", help="plans directory (default <inputs>/plans)")
    s.add_argument("--rows", nargs="+", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--contact-tolerance-m", type=float, default=dca.CONTACT_TOLERANCE_M)
    a = ap.parse_args()
    return collect(a) if a.cmd == "collect" else score(a)


if __name__ == "__main__":
    sys.exit(main())
