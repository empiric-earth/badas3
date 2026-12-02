#!/usr/bin/env python3
"""The re-render check's pair sample: two pairs from each of the fifteen
protocol families, drawn with a fixed seed from the snapshot's results/cells.json.

    python benchmarks/ncap/rerender/sample.py --hf <snapshot> > benchmarks/ncap/rerender/sample.json

Stratified so every family, the junction pairs included, is in the sample; the
seed makes the draw re-derivable from the committed cells file alone.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

SEED = 16
PER_FAMILY = 2
CELLS_REL = "results/cells.json"   # in the HF snapshot


def draw(cells: list[dict], seed: int = SEED, per_family: int = PER_FAMILY) -> list[str]:
    pairs: dict[str, set[str]] = {}
    for c in cells:
        pairs.setdefault(c["scenario"], set()).add(c["uuid"].rsplit("-", 1)[0])
    rng = random.Random(seed)
    return sorted(p for fam in sorted(pairs) for p in rng.sample(sorted(pairs[fam]), per_family))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True, type=Path, help="the HF snapshot directory")
    a = ap.parse_args()
    cells = json.loads((a.hf / CELLS_REL).read_text())
    pairs = draw(cells)
    fam = {c["uuid"].rsplit("-", 1)[0]: c["scenario"] for c in cells}
    junction = {c["uuid"].rsplit("-", 1)[0] for c in cells if c["scenario"] in ("CCCscp", "CMCscp")}
    json.dump(dict(seed=SEED, per_family=PER_FAMILY, cells=CELLS_REL,
                   n_pairs=len(pairs), n_junction=len(junction & set(pairs)),
                   pairs=pairs, family={p: fam[p] for p in pairs},
                   uuids=[f"{p}-{t}" for p in pairs for t in ("crash", "nocrash")]),
              sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
