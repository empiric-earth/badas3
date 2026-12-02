"""results/: the published numbers on public benchmarks, generated from the pinned goldens by results/build.py."""
import importlib.util
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def _build():
    spec = importlib.util.spec_from_file_location("results_build", os.path.join(RES, "build.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_readme_is_rendered_from_the_committed_json():
    assert _build().main(["--check"]) == 0


def test_sources_are_the_pinned_dataset_commits():
    b = _build()
    for arm, f in b.OUT.items():
        src = json.load(open(os.path.join(RES, f)))["source"]
        if arm in b.PUBLIC_REPO_ARMS:
            assert {k: src[k] for k in ("hf_repo", "hf_tag", "hf_dataset_commit")} == b.pins(arm)
        else:                          # a golden whose dataset repo stays private: identified by version and sha256 only
            assert set(src) == {"benchmark", "version", "golden_sha256"} and src["benchmark"] == arm
        assert re.fullmatch(r"[0-9a-f]{64}", src["golden_sha256"])


def test_no_unreleased_sets_or_internal_text():
    traj = json.load(open(os.path.join(RES, "trajectory.json")))
    assert not [s for s in traj["sets"] if s.startswith("nexar")]
    for f in ("ego_pose_2s.json", "ego_pose_full_video.json", "ego_speed_v0.json", "risk.json"):
        d = json.load(open(os.path.join(RES, f)))
        assert not [s for s in d["sets"] if s.startswith("nexar") or s == "long_tail_sliding"], f
        cells = [s for m in d["models"].values() for s in (m.get("results", m))]
        assert not [s for s in cells if s.startswith("nexar") or s == "long_tail_sliding"], f
    assert not [s for cells in traj["models"].values() for s in cells if s.startswith("nexar")]
    blob = "".join(open(os.path.join(RES, f), encoding="utf-8").read() for f in os.listdir(RES) if f.endswith((".json", ".md")))
    for bad in ("/home/", "/mnt/", "source_file", "MN5", "workspace", "s3://"):
        assert bad not in blob, bad


def test_package_readme_quotes_the_published_crash_numbers():
    """The K-way paragraph of README.md cites DCA-Bench and Euro NCAP rows; they must be the ones in results/."""
    dca = json.load(open(os.path.join(RES, "dca.json")))["models"]
    ncap = json.load(open(os.path.join(RES, "ncap.json")))["models"]
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    kway, base = dca["BADAS-3.0 + K-way video, camera v0"]["pair_pass"], dca["BADAS-3.0 video, camera v0"]["pair_pass"]
    n = json.load(open(os.path.join(RES, "dca.json")))["twins"]["n_twins"]
    assert f"{n} pairs) the selector's pick passes {round(kway):d}% of the pairs where the head's own" in readme
    assert f"ranking passes {round(base):d}%" in readme
    k75 = ncap["BADAS-3.0 + K-way video + ego history, sensor v0"]["dashcam 75 deg"]["metrics"]["mean"]
    b75 = ncap["BADAS-3.0 video + ego history, sensor v0"]["dashcam 75 deg"]["metrics"]["mean"]
    assert f"from {b75:.3f} to {k75:.3f}" in readme


@pytest.mark.skipif(not os.environ.get("BADAS3_RESULTS_GOLDENS"), reason="set BADAS3_RESULTS_GOLDENS to DIR/<arm>/golden.json copies")
def test_json_is_the_extract_of_the_goldens():
    assert _build().main(["--check", "--golden-dir", os.environ["BADAS3_RESULTS_GOLDENS"]]) == 0
