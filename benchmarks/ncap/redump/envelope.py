#!/usr/bin/env python3
"""Read a redump_check.json against the spread seven redumps showed (envelope.json here).

    python envelope.py <work>/redump_check.json [--envelope envelope.json] [--strict]

One line per field: the value, the observed range, INSIDE or OUTSIDE. A row the run left
out (run.sh --rows) is named and skipped. Then one summary line, on stdout and stderr,
over the rows present. The mean moves are rounded to 4 decimals, the README's precision. The ranges are observed, not bounds, so OUTSIDE exits 0
unless --strict is given.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

VERDICT_COLS = ("crash_twin_avoided", "nocrash_twin_intervened", "paired_pass")


def fields(check: dict, env: dict):
    """(name, value, lo, hi) per field the envelope names; value None for a row this run left out."""
    for row, rng in env["pairs_unchanged"]["rows"].items():
        if row not in check["rows"]:
            yield row, None, None, None
            continue
        v = check["rows"][row]["verdicts"]
        changed = {c["pair"] for c in v["changed_pairs"] if c["column"] in VERDICT_COLS}
        yield f"{row} pairs unchanged of {v['pairs']}", v["pairs"] - len(changed), rng["min"], rng["max"]
    for off, hi in env["max_abs_mean_move"]["offsets"].items():
        for row, cols in check["fixed_commit"][off].items():
            yield f"{row} {off} |mean move|", abs(round(cols["norm"]["delta"], 4)), 0.0, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", type=Path)
    ap.add_argument("--envelope", type=Path, default=Path(__file__).with_name("envelope.json"))
    ap.add_argument("--strict", action="store_true", help="exit 1 when a field is outside")
    a = ap.parse_args()
    env = json.loads(a.envelope.read_text())
    outside = []
    print(f"   against {a.envelope.name}: {env['note']}")
    for name, v, lo, hi in fields(json.loads(a.check.read_text()), env):
        if v is None:
            print(f"   {name}: not in this run, its envelope fields not checked")
            continue
        ok = lo <= v <= hi
        if not ok:
            outside.append(name)
        print(f"   {name:44s} {v:<10.4g} [{lo:g}, {hi:g}]  {'INSIDE' if ok else 'OUTSIDE'}")
    line = ("inside the documented envelope" if not outside
            else "OUTSIDE the documented envelope: " + ", ".join(outside))
    print(f"   {line}")
    print(f"{a.check.name}: {line}", file=sys.stderr)
    return 1 if outside and a.strict else 0


if __name__ == "__main__":
    sys.exit(main())
