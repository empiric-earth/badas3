"""NVIDIA PhysicalAI-Autonomous-Vehicles is under the NVIDIA Autonomous Vehicle Dataset License
Agreement, not CC BY-NC 4.0. No tracked text file may put the two on one line.

AV2 and nuScenes are CC BY-NC-SA 4.0 and are not matched."""
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WRONG = re.compile(r"CC[ -]BY[ -]NC[ -]4(?!\.0[ -]?SA|[ -]?SA)", re.I)
NVIDIA = re.compile(r"physicalai|nvidia", re.I)


def _tracked():
    """Tracked files in a git checkout; every file under the root in an archive or sdist copy."""
    r = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    if r.returncode == 0:
        return [p for p in r.stdout.decode().split("\0") if p]
    skip = {".git", ".venv", "venv", "__pycache__", ".pytest_cache"}
    out = []
    for d, ds, fs in os.walk(ROOT):
        ds[:] = [x for x in ds if x not in skip and not x.endswith(".egg-info")]
        out += [os.path.relpath(os.path.join(d, f), ROOT) for f in fs]
    return out


def test_no_cc_by_nc_label_on_nvidia_lines():
    hits = []
    for rel in _tracked():
        if rel == "tests/test_licence_labels.py":
            continue
        try:
            text = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if WRONG.search(line) and NVIDIA.search(line):
                hits.append(f"{rel}:{n}")
    assert not hits, "NVIDIA PhysicalAI-AV is not CC BY-NC 4.0 (NVIDIA Autonomous Vehicle Dataset License Agreement): " + ", ".join(hits)
