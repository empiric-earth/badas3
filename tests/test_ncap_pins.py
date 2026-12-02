"""benchmarks/ncap/harness/pins.json names the dataset tag, its commit and the weights revision,
and both scripts that fetch the dataset check the tag against the commit it names."""
import json
import re
from pathlib import Path

ARM = Path(__file__).resolve().parents[1] / "benchmarks" / "ncap"
LEDGERS = json.loads((ARM / "harness" / "pins.json").read_text())["inputs"]["ledgers"]


def test_commits_are_40_hex():
    assert re.fullmatch(r"[0-9a-f]{40}", LEDGERS["hf_dataset_commit"])


def test_weights_are_pinned_by_tag_and_content():
    from badas3.eval.model import TRAJECTORY_WEIGHTS_REVISION, WEIGHTS_SHA256
    assert (LEDGERS["weights_revision"], LEDGERS["weights_sha256"]) == (TRAJECTORY_WEIGHTS_REVISION, WEIGHTS_SHA256)


def test_tags_are_well_formed():
    assert re.fullmatch(r"v\d+\.\d+-cvpr", LEDGERS["hf_tag"])
    assert "badas3_tag" not in LEDGERS  # the badas3 tag is pyproject's version, not a pin


def test_weights_revision_matches_the_scripts():
    for script in ("redump/run.sh", "rerender/run.sh"):
        assert f"PKG_REV={LEDGERS['weights_revision']}" in (ARM / script).read_text(), script


def test_fetching_scripts_check_the_dataset_commit():
    for script in ("redump/run.sh", "rerender/run.sh"):
        text = (ARM / script).read_text()
        assert "hf_dataset_commit" in text, script
        assert "check_hf_commit" in text, script
