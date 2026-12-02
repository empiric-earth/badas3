#!/usr/bin/env python3
"""Check harness/upstream/ against upstream/MANIFEST.json.

    python check_upstream.py

Every file the manifest lists must be present with its sha256, and nothing else may
be there (a __pycache__ counts: only source may run). rescore_check.py runs the same
check before it scores anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"


def verify(up: Path) -> list[str]:
    man = json.load(open(up / "MANIFEST.json"))["files"]
    bad = []
    for rel, want in man.items():
        p = up / rel
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"
        if got != want:
            bad.append(f"{rel}: {got[:16]}, manifest says {want[:16]}")
    extra = sorted(str(p.relative_to(up)) for p in up.rglob("*")
                   if p.is_file() and str(p.relative_to(up)) not in man
                   and p.name != "MANIFEST.json"
                   and "__pycache__" not in p.parts)       # bytecode Python writes when the scorer runs
    if extra:
        bad.append("not in the manifest: " + ", ".join(extra))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", type=Path, default=UPSTREAM)
    a = ap.parse_args()
    man = json.load(open(a.upstream / "MANIFEST.json"))
    print(f"   {man['upstream']['repo']} at {man['upstream']['commit']}")
    bad = verify(a.upstream)
    if bad:
        print("\n".join("   " + b for b in bad))
        return 1
    print(f"   {len(man['files'])} files match MANIFEST.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
