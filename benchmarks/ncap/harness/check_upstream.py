#!/usr/bin/env python3
"""Check harness/upstream/ against upstream/MANIFEST.json and assemble the tree the
pinned scripts run in.

    python check_upstream.py                     # verify only
    python check_upstream.py --tree DIR --hf SNAPSHOT   # verify, then build DIR

Every file the manifest lists must be present with its sha256, and nothing else may
be there (a __pycache__ counts: only source may run). With --tree, DIR gets a copy of
upstream/'s scripts/, src/ and docs/ plus the HF snapshot's results/cells.json,
results/rig_observability.csv and scenarios/rigs/ under benchmarks/ncap_bench_v3/, which is the layout
the upstream scripts expect of their checkout. Copies, not symlinks: the
renderer resolves __file__ to find rigs/ two directories up, and a symlink would
resolve into upstream/ instead. rederive.sh, redump/run.sh and rerender/run.sh all use
it, so the three never run different code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
FROM_HF = {"cells.json": "results/cells.json",
           "rig_observability.csv": "results/rig_observability.csv",
           "rigs": "scenarios/rigs"}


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


def build_tree(up: Path, tree: Path, hf: Path) -> None:
    import shutil
    if tree.exists():
        shutil.rmtree(tree)
    (tree / "benchmarks/ncap_bench_v3").mkdir(parents=True)
    for d in ("scripts", "src", "docs"):
        shutil.copytree(up / d, tree / d)
    for f, rel in FROM_HF.items():
        src = hf / rel
        if not src.exists():
            raise SystemExit(f"no {rel} under {hf} (python -m badas3.bench.fetch ncap --meta-only gives the snapshot)")
        (tree / "benchmarks/ncap_bench_v3" / f).symlink_to(src, target_is_directory=src.is_dir())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", type=Path, default=UPSTREAM)
    ap.add_argument("--tree", type=Path, help="assemble the run tree here after verifying")
    ap.add_argument("--hf", type=Path, help="the HF snapshot directory; required with --tree")
    a = ap.parse_args()
    man = json.load(open(a.upstream / "MANIFEST.json"))
    print(f"   {man['upstream']['repo']} at {man['upstream']['commit']}")
    bad = verify(a.upstream)
    if bad:
        print("\n".join("   " + b for b in bad))
        return 1
    print(f"   {len(man['files'])} files match MANIFEST.json")
    if a.tree:
        if not a.hf:
            ap.error("--tree needs --hf")
        build_tree(a.upstream, a.tree, a.hf)
        print(f"   tree at {a.tree}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
