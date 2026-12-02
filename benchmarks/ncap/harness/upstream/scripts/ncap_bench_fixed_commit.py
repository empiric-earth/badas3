#!/usr/bin/env python3
"""Fixed-commit scoring of the landed roster rows (#432): the benchmark's master score.

The sliding rule (`ncap_bench_score.py`: a pair is Green if ANY commit step at or
before last chance avoids contact) rewards a model that slows on every plan,
hazard or not -- Qwen-Drive and SimWAM sit at 0.3-0.4 sliding and collapse to
~0 the moment the commit is held. Here the commit is FIXED for every model at
the same instant of the same scripted approach: last chance minus ``--offset``
seconds (the master table prints 0.5, 0.25 and 0 and ranks by their mean).

Nothing is re-simulated: every row's ledger already carries one scored plan per
0.25 s commit step, so this only picks the step at (or just before) the target
instant on the crash twin and the same step on its no-crash twin. A pair
**passes** when the crash twin is averted AND the no-crash twin is not falsely
braked at that step (so the full-brake control passes zero pairs by
construction). The false-positive flag is the ledger's own #433 flag at that
step; with 0.5 s or less of approach left it is close to escape-only.

    python scripts/ncap_bench_fixed_commit.py --repo $W --rows-dir $ROWS \
        --offset 0.5 --out-dir benchmarks/ncap_bench_v3/results/fixed_commit

Writes ``fixed_commit_lc<offset>.csv`` (one line per row: mean over the row's
draws, min and max beside it) and ``fixed_commit_lc<offset>_family.json``
(points earned per protocol family, mean over draws).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# row dir -> the plan labels in its ledger (one per draw for sampled rows, #357).
ROWS_PLANS = {
    "exp002": ["exp002_argmax"],
    "badas3_3_2_0": ["badas3_3_2_0_argmax"],
    # issue 445 rows: the same checkpoints on the 3-camera 150 deg stitch rig
    "exp002_3cam150": ["exp002_3cam150_argmax"],
    "badas3_3_2_0_3cam150": ["badas3_3_2_0_3cam150_argmax"],
    "full_brake": ["full_brake"],
    "qwen_drive_sft_3cam": ["qwen_drive_sft_argmax"],
    "qwen_drive_rl_3cam": ["qwen_drive_rl_argmax"],
    "alpamayo_r1_4cam": [f"alpamayo_r1_4cam_k{k}" for k in range(6)],
    "alpamayo_15_4cam": [f"alpamayo_15_4cam_k{k}" for k in range(6)],
    "alpamayo2_super_6cam": [f"alpamayo2_super_6cam_k{k}" for k in range(6)],
    "simwam_sft": ["simwam_sft_argmax"],
    "simwam_rl": ["simwam_rl_argmax"],
}


def commit_step_at(commit_times: np.ndarray, last_chance_s: float, offset_s: float) -> tuple[float, bool]:
    """The commit time the fixed rule scores: the latest step at or before
    ``last_chance - offset`` among the steps at or before last chance. When the
    window starts after the target instant the earliest eligible step stands in
    and the pair is flagged ``short``."""
    t = np.asarray(commit_times, dtype=float)
    elig = t[t <= last_chance_s + 1e-9]
    if elig.size == 0:
        raise ValueError("no commit step at or before last chance")
    at = elig[elig <= last_chance_s - offset_s + 1e-9]
    if at.size:
        return float(at.max()), False
    return float(elig.min()), True


def one_instant_disagreements(picks: dict[tuple[str, str], dict[str, float]]) -> list[str]:
    """The disagreements that break the fixed rule's one promise.

    Every row picks its step from its own ledger, and ``ncap_bench_score.py``
    records a missing dump row as a printed warning rather than an error. A row
    whose ledger lost the step at the target instant therefore falls back to the
    step before it -- silently, since ``short`` only fires when no eligible step
    exists at all -- and is then tabulated beside rows that got the later step,
    as if they had all met the hazard together. Compare every row against the
    first and name the pairs where they did not."""
    (ref_row, ref_plan), ref = next(iter(picks.items()))
    bad = []
    for (row, plan), p in picks.items():
        for pair in sorted(set(ref) | set(p)):
            if pair not in p or pair not in ref:
                held = f"{row}/{plan}" if pair in p else f"{ref_row}/{ref_plan}"
                bad.append(f"pair {pair}: scored only by {held}")
            elif not np.isclose(ref[pair], p[pair]):
                bad.append(f"pair {pair}: {row}/{plan} commits at {p[pair]:.2f} s, "
                           f"{ref_row}/{ref_plan} at {ref[pair]:.2f} s")
    return bad


def score_plan(led: pd.DataFrame, plan: str, offset: float, nbs, ng, matched, grid, inframe) -> dict:
    g = led[led.plan == plan]
    cr, nc = g[g.twin == "crash"], g[g.twin == "nocrash"]
    subs, fps, n_short, picks = {}, {}, 0, {}
    pairs = sorted(set(cr.pair) & set(nc.pair))
    for p in pairs:
        crp = cr[cr.pair == p].sort_values("commit_time")
        lc = float(crp.last_chance_instant_s.iloc[0])
        t, short = commit_step_at(crp.commit_time.to_numpy(), lc, offset)
        n_short += int(short)
        steps = crp[np.isclose(crp.commit_time, t)]
        ncp = nc[nc.pair == p]
        nsteps = ncp[np.isclose(ncp.commit_time, t)]
        if steps.empty or nsteps.empty:
            # An empty crash twin would band the pair on nothing; an empty
            # no-crash twin reads as "not falsely braked" and hands the row a
            # free pass. Neither is a result.
            missing = "crash" if steps.empty else "no-crash"
            raise SystemExit(f"{plan}: pair {p} has no scored {missing} step at the "
                             f"fixed instant {t:.2f} s -- its ledger is missing a commit step")
        picks[p] = t
        b = nbs.cell_band(steps, float(crp.ego_kph.iloc[0]), str(crp.scenario.iloc[0]))
        subs[f"{p}-crash"] = float(b["cell_subscore"])
        fps[p] = bool(nsteps.intervened.any())
    ps = ng.protocol_score(subs, matched, grid)
    sub_in = {u: v for u, v in subs.items() if u[:-6] in inframe}
    ps_in = ng.protocol_score(sub_in, {u: matched[u] for u in sub_in}, grid)
    green = {p for p in pairs if subs[f"{p}-crash"] == 1.0}
    passed = {p for p in green if not fps[p]}
    return dict(norm=ps["protocol_subscore_normalised"], points=ps["protocol_points_earned"],
                held=ps["protocol_points_available_held"],
                inframe=ps_in["protocol_subscore_normalised"],
                fp=sum(fps.values()) / len(pairs), green=len(green), pairs_pass=len(passed),
                n_pairs=len(pairs), short=n_short, picks=picks,
                family={f: v["points_earned"] for f, v in ps["by_family"].items()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="repo checkout (grid, cells, rig_observability)")
    ap.add_argument("--rows-dir", required=True, help="<row>/score/ledger.jsonl per row")
    ap.add_argument("--offset", type=float, required=True, help="seconds before last chance")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rows", nargs="*", default=list(ROWS_PLANS), help="subset of rows")
    a = ap.parse_args()

    W = Path(a.repo)
    sys.path.insert(0, str(W / "scripts"))
    sys.path.insert(0, str(W / "src"))
    import ncap_bench_score as nbs  # noqa: E402
    from badas_autonomy.evaluation.crash import ncap_grid as ng  # noqa: E402

    grid = ng.load_grid(str(W / "docs/protocol/cafc_v12/ncap_certification_grid.csv"))
    cells = ng.load_cells(str(W / "benchmarks/ncap_bench_v3/cells.json"))
    matched, unmatched = ng.match_cells(cells, grid)
    if unmatched:
        raise SystemExit(f"{len(unmatched)} cells do not match the grid")
    rig = pd.read_csv(W / "benchmarks/ncap_bench_v3/rig_observability.csv")
    inframe = set(rig[rig.framed_frames >= rig.history_frames].pair)

    out, families, picks = [], {}, {}
    for row in a.rows:
        plans = ROWS_PLANS[row]
        led = pd.read_json(Path(a.rows_dir) / row / "score/ledger.jsonl", lines=True)
        rs = [score_plan(led, pl, a.offset, nbs, ng, matched, grid, inframe) for pl in plans]
        rec = dict(row=row, K=len(plans), offset=a.offset)
        for k in ("norm", "points", "held", "inframe", "fp", "green", "pairs_pass", "short"):
            v = np.array([r[k] for r in rs], dtype=float)
            rec[k], rec[k + "_min"], rec[k + "_max"] = v.mean(), v.min(), v.max()
        rec["n_pairs"] = rs[0]["n_pairs"]
        picks.update({(row, pl): r["picks"] for pl, r in zip(plans, rs)})
        out.append(rec)
        fams = sorted({f for r in rs for f in r["family"]})
        families[row] = {f: float(np.mean([r["family"].get(f, 0.0) for r in rs])) for f in fams}
        print(row, {k: round(rec[k], 3) for k in ("norm", "fp", "pairs_pass")}, flush=True)

    bad = one_instant_disagreements(picks)
    if bad:
        raise SystemExit(f"offset {a.offset:g}: {len(bad)} pairs are not scored at one "
                         "instant across the rows:\n  " + "\n  ".join(bad[:10]))

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(out).sort_values("norm", ascending=False)
    tag = f"lc{a.offset:g}"
    df.to_csv(out_dir / f"fixed_commit_{tag}.csv", index=False)
    (out_dir / f"fixed_commit_{tag}_family.json").write_text(json.dumps(families, indent=1))
    print(df[["row", "K", "norm", "norm_min", "norm_max", "inframe", "fp", "green", "pairs_pass", "short"]]
          .round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
