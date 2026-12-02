#!/usr/bin/env python3
"""Compare a re-derived fixed-commit result with the one this repo ships.

Two verdicts, because they answer different questions:

**bytes** -- is the regenerated file identical to the committed one? This is the
bar the arm promises: a file that can be produced again is a file nobody has to
trust.

**values** -- do the two agree as numbers? Every cell is parsed and compared,
rows and columns matched by name, so a difference in the 17th digit of a float,
a row order, or a row or column present on one side only is named for what it
is instead of collapsing into "the files differ".

    python3 compare.py --new <dir> --shipped <snapshot>/results/fixed_commit

Exits 0 only when every file is byte-identical. Exit 1 means the bytes moved;
read the values verdict beside it to see whether the numbers moved with them.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

OFFSETS = ("0.5", "0.25", "0")

# Below this relative difference a cell cannot hold a number the other side does
# not: it is the same float written with fewer digits. The scorer's own values
# carry no meaning past the third digit.
WRITING_TOLERANCE = 1e-12


# Both readers return the same shape -- {row: {column: value}} in file order --
# so one comparison serves the CSV and the family JSON.
def read_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open() as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    return {r[0]: dict(zip(header, r)) for r in rows[1:]}


def read_family_json(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text())


def delta(a: str | float, b: str | float) -> tuple[bool, float]:
    """(same number, relative difference). Non-numeric cells compare as text."""
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b), 0.0
    if x == y:
        return True, 0.0
    if math.isnan(x) and math.isnan(y):
        return True, 0.0
    return False, abs(x - y) / max(abs(x), abs(y), 1e-300)


def compare_cells(shipped: dict[str, dict[str, str]], new: dict[str, dict[str, str]],
                  name: str) -> list[str]:
    notes = []
    for side, missing in (("shipped", set(new) - set(shipped)), ("re-derived", set(shipped) - set(new))):
        if missing:
            notes.append(f"{len(missing)} row(s) not in the {side} file: {', '.join(sorted(missing))}")
    columns_shipped = {c for cells in shipped.values() for c in cells}
    columns_new = {c for cells in new.values() for c in cells}
    for side, missing in (("shipped", columns_new - columns_shipped),
                          ("re-derived", columns_shipped - columns_new)):
        if missing:
            notes.append(f"{len(missing)} column(s) not in the {side} file: {', '.join(sorted(missing))}")
    same_text = rewritten = moved = 0
    worst_rewritten = worst_moved = (0.0, "")
    for key in sorted(set(shipped) & set(new)):
        for col in shipped[key]:
            if col not in new[key] or col == "row":
                continue  # a column one side does not have is reported above
            a, b = shipped[key][col], new[key][col]
            if a == b:
                same_text += 1
                continue
            equal, rel = delta(a, b)
            # A float written with fewer digits parses a hair away from the one
            # that was computed. That is a difference in the file and not in the
            # result, so it is counted apart from a number that actually moved.
            if equal or rel < WRITING_TOLERANCE:
                rewritten += 1
                if rel > worst_rewritten[0]:
                    worst_rewritten = (rel, f"{key}.{col}: shipped {a}, re-derived {b}")
            else:
                moved += 1
                if rel > worst_moved[0]:
                    worst_moved = (rel, f"{key}.{col}: shipped {a}, re-derived {b}")
    notes.append(f"{same_text} cells identical, {rewritten} the same number written with "
                 f"fewer digits, {moved} numerically different")
    if rewritten:
        notes.append(f"widest rewrite {worst_rewritten[0]:.0e} relative at {worst_rewritten[1]}")
    if moved:
        notes.append(f"largest real difference {worst_moved[0]:.1e} at {worst_moved[1]}")
    order_shipped, order_new = list(shipped), list(new)
    if order_shipped != order_new and set(order_shipped) == set(order_new):
        notes.append("same rows in a different order")
    return [f"  {name}: {n}" for n in notes]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True, type=Path, help="the re-derived output directory")
    ap.add_argument("--shipped", required=True, type=Path,
                    help="<HF snapshot>/results/fixed_commit")
    a = ap.parse_args()

    identical = True
    for off in OFFSETS:
        for fname, reader in ((f"fixed_commit_lc{off}.csv", read_csv),
                              (f"fixed_commit_lc{off}_family.json", read_family_json)):
            s, n = a.shipped / fname, a.new / fname
            if not n.exists():
                print(f"{fname}: MISSING from the re-derived output")
                identical = False
                continue
            if s.read_bytes() == n.read_bytes():
                print(f"{fname}: bytes identical")
                continue
            identical = False
            print(f"{fname}: bytes DIFFER")
            for line in compare_cells(reader(s), reader(n), "values"):
                print(line)
    print("VERDICT: every file is byte-identical" if identical
          else "VERDICT: the re-derivation does not reproduce the shipped files byte for byte")
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
