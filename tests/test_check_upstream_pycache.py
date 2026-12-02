"""The vendored scorers' manifest checks ignore the bytecode Python writes when the scorer runs: running a rerun
before a rescore (as `reproduce all` can) must not turn the rescore's manifest check into a failure."""
import shutil
from pathlib import Path

import pytest

from badas3.eval.scorers import load_check_upstream

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("arm", ["dca", "ncap", "future_trajectory"])
def test_manifest_check_ignores_pycache(arm, tmp_path):
    harness = ROOT / "benchmarks" / arm / "harness"
    shutil.copy(harness / "check_upstream.py", tmp_path / "check_upstream.py")
    up = tmp_path / "upstream"
    shutil.copytree(harness / "upstream", up, ignore=shutil.ignore_patterns("__pycache__"))
    mod = load_check_upstream(arm, up)
    assert mod.verify(up) == []
    cache = up / "__pycache__"
    cache.mkdir()
    (cache / "scorer.cpython-310.pyc").write_bytes(b"\x00")
    assert mod.verify(up) == []                       # bytecode is not vendored source
    (up / "unlisted.py").write_text("x = 1\n")
    assert any("not in the manifest" in b for b in mod.verify(up))   # anything else still fails
