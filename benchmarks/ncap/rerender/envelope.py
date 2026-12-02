#!/usr/bin/env python3
"""Read a rerender_check.json against what fresh renders have shown (envelope.json here).

    python envelope.py <work>/rerender_check.json [--envelope envelope.json] [--strict]

Each envelope field names a path into the check JSON, an observed range and the decimals
the README states it at. One line per field: the value, the range, INSIDE or OUTSIDE.
Then one summary line, on stdout and stderr. The ranges are observed, not bounds, so
OUTSIDE exits 0 unless --strict is given.
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import reduce
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", type=Path)
    ap.add_argument("--envelope", type=Path, default=Path(__file__).with_name("envelope.json"))
    ap.add_argument("--strict", action="store_true", help="exit 1 when a field is outside")
    a = ap.parse_args()
    env = json.loads(a.envelope.read_text())
    check = json.loads(a.check.read_text())
    outside = []
    print(f"   against {a.envelope.name}: {env['note']}")
    for f in env["fields"]:
        v = reduce(lambda o, k: o[k], f["path"], check)
        ok = f["min"] <= round(v, f["decimals"]) <= f["max"]
        if not ok:
            outside.append(f["name"])
        print(f"   {f['name']:52s} {v:<10.4g} [{f['min']:g}, {f['max']:g}]  {'INSIDE' if ok else 'OUTSIDE'}")
    line = ("inside the documented envelope" if not outside
            else "OUTSIDE the documented envelope: " + ", ".join(outside))
    print(f"   {line}")
    print(f"{a.check.name}: {line}", file=sys.stderr)
    return 1 if outside and a.strict else 0


if __name__ == "__main__":
    sys.exit(main())
