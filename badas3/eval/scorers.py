"""The vendored upstream scorers of the scenario tasks (ncap, dca): one wrapper for finding, checking and running them.

Each arm vendors its pinned upstream scorer under `benchmarks/<arm>/harness/upstream/` with a MANIFEST.json (sha256
per file) and a `check_upstream.py` beside it whose `verify(up)` returns the files that differ. They are not part of the pip
package: `resolve` finds the checkout's copy (or `--scorer DIR`) and refuses with a pointer when there is none, `check`
runs the arm's own manifest check (the one its rederive.sh runs), and `run` starts a scorer script under the scoring
interpreter, which needs numpy, pandas, shapely (and scipy for ncap) and not the model's environment.
"""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from typing import List, Optional

ARMS = ("ncap", "dca")


def default_scorer(arm: str) -> Path:
    """benchmarks/<arm>/harness/upstream/ of the checkout this package sits in."""
    return Path(__file__).resolve().parents[2] / "benchmarks" / arm / "harness" / "upstream"


def resolve(arm: str, scorer: Optional[str] = None) -> Path:
    up = Path(scorer).expanduser().resolve() if scorer else default_scorer(arm)
    if not (up / "MANIFEST.json").is_file() or not (up.parent / "check_upstream.py").is_file():
        raise SystemExit(
            f"{arm}: the vendored scorer is not at {up}. It is not part of the pip package: run from a "
            f"checkout of empiric-earth/badas3, which has benchmarks/{arm}/harness/upstream/, or pass --scorer DIR.")
    return up


def load_check_upstream(arm: str, up: Path):
    """The arm's check_upstream.py, as a module (verify(up) -> differing files; ncap also has build_tree)."""
    spec = importlib.util.spec_from_file_location(f"{arm}_check_upstream", up.parent / "check_upstream.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(arm: str, up: Path):
    """Refuse unless every vendored file equals its MANIFEST.json sha256. Returns the check_upstream module."""
    cu = load_check_upstream(arm, up)
    bad = cu.verify(up)
    if bad:
        print("\n".join("   " + b for b in bad))
        raise SystemExit(f"{arm}: {up} differs from its MANIFEST.json")
    return cu


def run(arm: str, cmd: List[str], tail: Optional[int] = None) -> str:
    """One scorer script; exits with its output on failure, prints its last `tail` lines (all when None)."""
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = p.stdout.splitlines()
    if p.returncode:
        print("\n".join(lines))
        raise SystemExit(f"{arm}: {Path(cmd[1]).name} exited {p.returncode}")
    print("\n".join("   " + ln for ln in (lines if tail is None else lines[-tail:])), flush=True)
    return p.stdout


__all__ = ["ARMS", "default_scorer", "resolve", "load_check_upstream", "check", "run"]
