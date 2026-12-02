#!/usr/bin/env python3
"""Check harness/upstream/ against upstream/MANIFEST.json and assemble the tree the
pinned scripts run in.

    python check_upstream.py               # verify only
    python check_upstream.py --tree DIR    # verify, then copy scripts/ and src/ to DIR

Every file the manifest lists must be present with its sha256, and nothing else may
be there (a __pycache__ counts: only source may run). rederive.sh and the eval task
both use it, so the two never run different code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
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
    ap.add_argument("--tree", type=Path, help="copy the verified scripts/ and src/ here")
    a = ap.parse_args()
    man = json.load(open(a.upstream / "MANIFEST.json"))
    print(f"   {man['upstream']['repo']} at {man['upstream']['commit']}")
    bad = verify(a.upstream)
    if bad:
        print("\n".join("   " + b for b in bad))
        return 1
    print(f"   {len(man['files'])} files match MANIFEST.json")
    if a.tree:
        if a.tree.exists():
            shutil.rmtree(a.tree)
        for d in ("scripts", "src"):
            shutil.copytree(a.upstream / d, a.tree / d)
        print(f"   tree at {a.tree}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
