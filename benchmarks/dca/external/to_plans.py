#!/usr/bin/env python3
"""The external planners' dumps (run.sh: OUT/dumps/<row>.parquet) as plan arrays: OUT/plans/<uuid>/<row id>.npy,
(draws, 40, 2) float64, the first 4 s at 10 Hz in the cut's frame, the layout of the dataset repo's external plans.

    python to_plans.py --dumps OUT/dumps --roster STAGE/slice/roster.csv --out OUT/plans
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# dump file -> (row id, draws); a sampled row's draws are its models <row id>_k0 .. _k5
ROWS = {"r1": ("alpamayo_r1_front", 6), "r15": ("alpamayo_15_front", 6), "a2s": ("alpamayo2_super_front", 6),
        "qwen_sft": ("qwen_drive_sft_argmax", 1), "qwen_rl": ("qwen_drive_rl_argmax", 1),
        "simwam_sft": ("simwam_sft_argmax", 1), "simwam_rl": ("simwam_rl_argmax", 1)}
STEPS = 40


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dumps", required=True, type=Path)
    ap.add_argument("--roster", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    uuids = pd.read_csv(a.roster).uuid.tolist()
    n = 0
    for f, (row, k) in ROWS.items():
        p = a.dumps / f"{f}.parquet"
        if not p.is_file():
            continue
        d = pd.read_parquet(p)
        names = [row] if k == 1 else [f"{row}_k{i}" for i in range(k)]
        for u in uuids:
            g = d[d.uuid == u].set_index("model")
            missing = [m for m in names if m not in g.index]
            if missing:
                raise SystemExit(f"{p.name}: {u} has no {missing}")
            arr = np.stack([np.stack(g.loc[m, "pred_xy"])[:STEPS] for m in names]).astype(np.float64)
            if arr.shape != (k, STEPS, 2) or not np.isfinite(arr).all():
                raise SystemExit(f"{p.name}: {u} plan shape {arr.shape} or non-finite values")
            (a.out / u).mkdir(parents=True, exist_ok=True)
            np.save(a.out / u / f"{row}.npy", arr)
            n += 1
    print(f"wrote {n} plan arrays for {len(uuids)} windows -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
