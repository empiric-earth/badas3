"""benchmarks/dca/harness/pins.json names the dataset tag, its commit and the weights revision,
and the vendored scorer matches its manifest. The scorer files DCA shares with NCAP are
byte-identical to NCAP's copy (one copy per arm, so a test keeps them from drifting)."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "benchmarks" / "dca" / "harness"
PINS = json.loads((HARNESS / "pins.json").read_text())
INPUTS = PINS["inputs"]
SHARED_WITH_NCAP = [
    "src/badas_autonomy/__init__.py",
    "src/badas_autonomy/evaluation/__init__.py",
    "src/badas_autonomy/evaluation/crash/__init__.py",
    "src/badas_autonomy/evaluation/crash/check.py",
    "src/badas_autonomy/evaluation/crash/roster.py",
    "src/badas_autonomy/evaluation/crash/selftest.py",
    "src/badas_autonomy/evaluation/crash/tier3.py",
]
DCA_ONLY = [
    "scripts/dca_bench_plans.py",
    "scripts/dca_bench_sampled_rows.py",
    "scripts/dca_bench_score.py",
    "src/badas_autonomy/evaluation/crash/dca_bench.py",
]
# The external planners' dump path (3.14.0; benchmarks/dca/external/run.sh), with four emptied package markers.
EXTERNAL_PLANNERS = [
    "scripts/dump_predictions_alpamayo_ncap.py",
    "scripts/dump_predictions_qwen_drive_ncap.py",
    "scripts/dump_predictions_simwam_ncap.py",
    "src/badas_autonomy/core/__init__.py",
    "src/badas_autonomy/core/models/__init__.py",
    "src/badas_autonomy/core/models/adapters/__init__.py",
    "src/badas_autonomy/core/models/adapters/alpamayo2_super.py",
    "src/badas_autonomy/core/models/adapters/alpamayo_r1.py",
    "src/badas_autonomy/core/models/adapters/alpamayo_r15.py",
    "src/badas_autonomy/core/models/adapters/qwen_drive.py",
    "src/badas_autonomy/core/models/adapters/r1_fourcam_loader.py",
    "src/badas_autonomy/core/models/adapters/r1_ncap_loader.py",
    "src/badas_autonomy/core/models/adapters/simwam.py",
    "src/badas_autonomy/core/models/adapters/v3_window_loader.py",
    "src/badas_autonomy/core/models/registry.py",
    "src/badas_autonomy/viz/__init__.py",
    "src/badas_autonomy/viz/adapters.py",
    "src/badas_autonomy/viz/canonical.py",
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_dataset_commit_is_40_hex():
    assert re.fullmatch(r"[0-9a-f]{40}", INPUTS["hf_dataset_commit"])
    assert INPUTS["hf_tag"] == "v1.4-cvpr"


def test_weights_revision_and_tag():
    from badas3.eval.model import TRAJECTORY_WEIGHTS_REVISION, WEIGHTS_SHA256
    assert (INPUTS["weights_revision"], INPUTS["weights_sha256"]) == (TRAJECTORY_WEIGHTS_REVISION, WEIGHTS_SHA256)
    assert re.fullmatch(r"v\d+\.\d+-cvpr", INPUTS["hf_tag"])
    assert INPUTS["hf_repo"] == "nexar-ai/badas3-bench-dca"
    assert "badas3_tag" not in INPUTS  # the badas3 tag is pyproject's version, not a pin


def test_upstream_commit_matches_the_manifest():
    man = json.loads((HARNESS / "upstream" / "MANIFEST.json").read_text())
    assert re.fullmatch(r"[0-9a-f]{40}", PINS["upstream"]["commit"])
    assert man["upstream"]["commit"] == PINS["upstream"]["commit"]


def test_pinned_sha256s_are_well_formed():
    files = list(INPUTS["files_sha256"].values()) + list(PINS["outputs"]["files"].values())
    assert len(PINS["outputs"]["files"]) == 5
    assert set(INPUTS["files_sha256"]) >= {"final100_2026-10-08_clean/SHA256SUMS", "external_plans_SHA256SUMS"}
    for h in files:
        assert re.fullmatch(r"[0-9a-f]{64}", h)


def test_env_reference_resolves_to_the_ncap_lock():
    env = (HARNESS / PINS["env"]["lockfile"]).resolve()
    py = (HARNESS / PINS["env"]["python_pin"]).resolve()
    assert env.is_file() and py.is_file()
    assert json.loads(py.read_text())["version"] == PINS["env"]["python"]
    lock = env.read_text()
    for pkg in ("numpy", "pandas", "shapely"):
        assert re.search(rf"^{pkg}==", lock, re.M), pkg


def test_check_upstream_passes():
    r = subprocess.run([sys.executable, "-I", str(HARNESS / "check_upstream.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"{len(SHARED_WITH_NCAP) + len(DCA_ONLY) + len(EXTERNAL_PLANNERS)} files match" in r.stdout


def test_manifest_lists_the_shared_and_dca_only_files():
    man = json.loads((HARNESS / "upstream" / "MANIFEST.json").read_text())["files"]
    assert sorted(man) == sorted(SHARED_WITH_NCAP + DCA_ONLY + EXTERNAL_PLANNERS)


def test_shared_scorer_files_are_identical_to_ncaps():
    ncap = ROOT / "benchmarks" / "ncap" / "harness" / "upstream"
    for rel in SHARED_WITH_NCAP:
        assert sha(HARNESS / "upstream" / rel) == sha(ncap / rel), rel
