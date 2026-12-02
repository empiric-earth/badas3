"""The two headline numbers: a Euro NCAP sub-score in points, and a false-positive
rate that is never folded into it (#378, deciding #370).

Consumes what ``ncap_bench_score.py`` already wrote -- ``pairs.csv`` (one row per
plan x pair, carrying the cell's colour band) and ``summary.csv`` (the
false-positive side) -- joins our cells to the CAFC v1.2 certification grid, and
applies the protocol's own aggregation:

    family points earned = family_points x (sum of sub-scores) / family Standard cells

It is a separate script from the scorer on purpose. The points arithmetic
depends on the protocol extraction, not on any model output, so it can be
re-run, corrected and argued about without re-scoring a checkpoint -- and a
change to the grid CSV never silently rewrites a ledger.

Two numbers, always together (#370 decision 3 and 4):

  protocol_subscore_normalised   earned / available on the cells we hold.
                                 1.000 is every held cell Green.
  protocol_points_absolute       earned / 48.00, the full Standard-range total.
                                 Caps at 0.363 until the catalogue grows (#372).
  false_positive_rate            no-crash twins this plan intervened on.

**Read them together or not at all.** With the no-crash twin out of the score,
``full_brake`` scores near-perfectly on the crash side and catastrophically on
the false-positive side; a reader taking either number alone gets the ranking
exactly backwards (#370).

Usage:

    python3 scripts/ncap_bench_protocol_score.py \
        --pairs <score-dir>/pairs.csv --summary <score-dir>/summary.csv \
        --cells benchmarks/ncap_bench_v3/cells.json \
        --grid docs/protocol/cafc_v12/ncap_certification_grid.csv \
        --out <score-dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from badas_autonomy.evaluation.crash import ncap_grid as ng  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--grid", default="docs/protocol/cafc_v12/ncap_certification_grid.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rig-observability", default=None,
                    help="#382/#389: rig_observability.csv (pair, framed_frames, history_frames). When given, "
                         "every row also carries the same score over the cells whose target the rig holds in "
                         "all history frames (*_inframe columns) -- the planner's number beside the product's.")
    a = ap.parse_args()

    pairs = pd.read_csv(a.pairs)
    summary = pd.read_csv(a.summary).set_index("plan")
    grid = ng.load_grid(a.grid)
    cells = ng.load_cells(a.cells)

    matched, unmatched = ng.match_cells(cells, grid)
    if unmatched:
        # #372 found none: every cell we hold is a real CAFC v1.2 cell. A cell
        # that stops matching is either contamination or a changed grid, and
        # either way the points below would be computed over the wrong
        # denominator, so this refuses rather than scoring a subset.
        names = ", ".join(c["uuid"] for c in unmatched[:10])
        raise SystemExit(
            f"[protocol] ABORT: {len(unmatched)} of our cells have no CAFC v1.2 "
            f"grid cell -- the population and the grid disagree. Not scoring.\n"
            f"  {names}{' ...' if len(unmatched) > 10 else ''}")

    inframe = None
    if a.rig_observability:
        rig = pd.read_csv(a.rig_observability)
        inframe = set(rig[rig.framed_frames >= rig.history_frames].pair)
        print(f"[protocol] rig holds the target in every history frame on {len(inframe)} of {len(rig)} pairs",
              flush=True)

    rows = []
    for plan, g in pairs.groupby("plan", sort=False):
        subscores = {f"{r.pair}-crash": float(r.cell_subscore)
                     for r in g.itertuples(index=False)}
        missing = [u for u in subscores if u not in matched]
        if missing:
            raise SystemExit(
                f"[protocol] ABORT: plan {plan!r} scored {len(missing)} pairs that "
                f"are not in the matched grid join (first: {missing[0]})")
        sc = ng.protocol_score(subscores, matched, grid)
        fp = summary.loc[plan] if plan in summary.index else None
        rows.append({
            "plan": plan,
            "cells_scored": len(subscores),
            "protocol_subscore_normalised": sc["protocol_subscore_normalised"],
            "protocol_points_earned": sc["protocol_points_earned"],
            "protocol_points_available_held": sc["protocol_points_available_held"],
            "protocol_points_absolute": sc["protocol_points_absolute"],
            "protocol_points_total_standard": sc["protocol_points_total_standard"],
            "false_positive_rate": (None if fp is None else float(fp.false_positive_rate)),
            "false_positive_pairs": (None if fp is None else int(fp.false_positive_pairs)),
            # The old headline, kept computable so published rows stay
            # reconstructible: Green is today's "avoided" (#370).
            "green_cells": int((g.cell_band == "Green").sum()),
            "paired_pass": (None if fp is None else int(fp.paired_pass)),
            "green_without_pass": int(g.cell_green_without_pass.sum())
            if "cell_green_without_pass" in g else 0,
            "vrel_missing": int(g.cell_vrel_missing.sum())
            if "cell_vrel_missing" in g else 0,
            "by_family": sc["by_family"],
        })
        if inframe is not None:
            # The rig layer: same arithmetic, only the cells whose target the
            # 75 deg dashcam can see before the last-chance instant. A cell
            # out of frame is the product's failure, not the planner's; the
            # protocol number above keeps it Red, this one leaves it out.
            sub_in = {u: v for u, v in subscores.items() if u[:-len("-crash")] in inframe}
            sc_in = ng.protocol_score(sub_in, {u: matched[u] for u in sub_in}, grid)
            rows[-1].update({
                "cells_inframe": len(sub_in),
                "protocol_subscore_normalised_inframe": sc_in["protocol_subscore_normalised"],
                "protocol_points_earned_inframe": sc_in["protocol_points_earned"],
                "protocol_points_available_inframe": sc_in["protocol_points_available_held"],
                "green_cells_inframe": int((g[g.pair.isin(inframe)].cell_band == "Green").sum()),
            })

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "by_family"} for r in rows])
    table.to_csv(out / "protocol_score.csv", index=False)
    (out / "protocol_score.json").write_text(json.dumps(rows, indent=1))

    # Per-family points, long form: which families a plan is actually earning in.
    fam_rows = []
    for r in rows:
        for fam, d in sorted(r["by_family"].items()):
            fam_rows.append({"plan": r["plan"], "family": fam, **d})
    pd.DataFrame(fam_rows).to_csv(out / "protocol_by_family.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table[["plan", "cells_scored", "protocol_subscore_normalised",
                     "protocol_points_earned", "protocol_points_absolute",
                     "false_positive_rate", "green_cells", "paired_pass"]]
              .to_string(index=False))
    print(f"[protocol] held {rows[0]['protocol_points_available_held']:.4f} of "
          f"{rows[0]['protocol_points_total_standard']:.2f} Standard-range points "
          f"across {rows[0]['cells_scored']} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
