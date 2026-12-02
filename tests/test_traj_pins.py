"""benchmarks/future_trajectory/harness/pins.json names the dataset tag, its commit and the weights revision,
the vendored metric matches its manifest, and the env locks equal the HF dataset's env/ copy (badas3 is canonical; pins.json
hf_copy_stale names the one lock whose HF copy is older until the next dataset cut).
The HF comparisons skip without their inputs. The card comparison reads the public repo (network, or TRAJ_HF_SNAPSHOT).
The env/ copies exist only in the private operator snapshot: TRAJ_HF_SNAPSHOT=<that snapshot>, or TRAJ_HF_OPERATOR=1 with a token for it.

The four identities (badas3 tag, dataset tag, dataset commit, weights revision) must read the same in pins.json, the README
and CLEANROOM.md, and the card must name the badas3 tag and the weights revision. The dataset tag and commit are the `public`
block's (the repo the harness reads by default; the `operator` block names the private one). A release is staged in this order:
the badas3 version is bumped and CLEANROOM.md carries the release values, the dataset is tagged, then pins.json `public` moves
to the new tag and commit. Until it does, the tests that compare CLEANROOM.md's HF_TAG and the card with pins.json skip (PRE_TAG).
Now: badas3 3.14.0 and dataset v1.26-cvpr (the card-only cut for the DCA-Bench release) are both pinned, so
nothing skips for that reason."""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "benchmarks" / "future_trajectory" / "harness"
sys.path.insert(0, str(HARNESS))
from pins_io import load_pins  # noqa: E402

PINS = load_pins(HARNESS)   # pins.json plus pins.operator.json when this checkout has it
INPUTS = PINS["inputs"]
OPERATOR = PINS.get("operator")   # None in the public repo
needs_operator = pytest.mark.skipif(OPERATOR is None, reason="operator-only pins not available in this checkout")
ENV_FILES = ["python.json", "kway-venv.lock", "recut-venv.lock", "rescore-venv.lock"]
README = (HARNESS.parent / "README.md").read_text()
CLEANROOM = (HARNESS.parent / "CLEANROOM.md").read_text() if (HARNESS.parent / "CLEANROOM.md").is_file() else ""
PUBLIC = PINS["public"]
PRE_TAG = "v1.25-cvpr"  # the tag before the pinned one (v1.26-cvpr). While a release is staged, pins.json `public` still names it and CLEANROOM.md is ahead
pre_tag = pytest.mark.skipif(PUBLIC["hf_tag"] == PRE_TAG,
                             reason="the new public dataset tag does not exist yet: pins.json `public` still names the previous one")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_pins_json_carries_no_operator_block():
    assert "operator" not in json.loads((HARNESS / "pins.json").read_text())   # it lives in pins.operator.json, which is not exported


def test_dataset_commit_is_40_hex():
    assert re.fullmatch(r"[0-9a-f]{40}", INPUTS["hf_dataset_commit"])
    assert re.fullmatch(r"v\d+\.\d+-cvpr", INPUTS["hf_tag"])
    assert "hf_repo" not in INPUTS  # the private repo is named once, under "operator"
    if OPERATOR:
        assert OPERATOR["hf_repo"].startswith("nexar-ai/") and OPERATOR["hf_repo"] != PINS["public"]["hf_repo"]
    assert "badas3_tag" not in INPUTS  # the badas3 tag is pyproject's version, not a pin


def test_public_block_names_the_public_repo_and_is_pinned_together():
    pub = PINS["public"]
    assert pub["hf_repo"] == "nexar-ai/badas3-bench-future-trajectory"
    assert OPERATOR is None or pub["hf_repo"] != OPERATOR["hf_repo"]
    if pub["hf_tag"] is None or pub["hf_dataset_commit"] is None:
        assert pub["hf_tag"] is None and pub["hf_dataset_commit"] is None  # both or neither
        pytest.skip("public repo not pushed yet (step 3): hf_tag and hf_dataset_commit are null")
    assert re.fullmatch(r"v\d+\.\d+-cvpr", pub["hf_tag"])
    assert re.fullmatch(r"[0-9a-f]{40}", pub["hf_dataset_commit"])
    assert re.fullmatch(r"[0-9a-f]{64}", pub["files_sha256"]["golden.json"])
    assert "operator-only" not in pub["note"]


def test_weights_revision():
    from badas3.eval import reproduce
    from badas3.eval.model import TRAJECTORY_WEIGHTS_REVISION, WEIGHTS_SHA256
    assert (INPUTS["weights_revision"], INPUTS["weights_sha256"]) == (TRAJECTORY_WEIGHTS_REVISION, WEIGHTS_SHA256)
    assert (reproduce.WEIGHTS_REVISION, reproduce.WEIGHTS_SHA256) == (TRAJECTORY_WEIGHTS_REVISION, WEIGHTS_SHA256)


def test_pinned_sha256s_are_well_formed():
    assert set(INPUTS["files_sha256"]) == {"golden.json", "results.tar", "predictions.tar"}
    for h in [*INPUTS["files_sha256"].values(), *PINS["env"]["files_sha256"].values()]:
        assert re.fullmatch(r"[0-9a-f]{64}", h)


def test_upstream_commit_matches_the_manifest():
    man = json.loads((HARNESS / "upstream" / "MANIFEST.json").read_text())
    assert re.fullmatch(r"[0-9a-f]{40}", PINS["upstream"]["commit"])
    assert man["upstream"]["commit"] == PINS["upstream"]["commit"]
    assert sorted(man["files"]) == ["bench.py"]


def test_check_upstream_passes():
    r = subprocess.run([sys.executable, "-I", str(HARNESS / "check_upstream.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "1 files match" in r.stdout


def test_env_files_match_the_pins():
    assert sorted(PINS["env"]["files_sha256"]) == sorted(ENV_FILES)
    for f in ENV_FILES:
        assert sha(HARNESS / "env" / f) == PINS["env"]["files_sha256"][f], f


def test_python_json_pins_the_rescore_interpreter():
    py = json.loads((HARNESS / "env" / "python.json").read_text())["interpreters"]["rescore"]
    assert py["version"] == PINS["env"]["rescore"]["python"]
    assert re.fullmatch(r"[0-9a-f]{64}", py["sha256"])
    assert (HARNESS / PINS["env"]["rescore"]["lockfile"]).is_file()


def test_rescore_lock_installs_what_the_harness_imports():
    lock = (HARNESS / "env" / "rescore-venv.lock").read_text()
    for pkg in ("numpy", "pyarrow", "huggingface_hub"):
        assert re.search(rf"^{pkg}==", lock, re.M), pkg


def _hf_env_copy(name: str) -> Path:
    snap = os.environ.get("TRAJ_HF_SNAPSHOT")
    if snap and (Path(snap) / "env" / name).is_file():
        return Path(snap) / "env" / name
    if OPERATOR is None or os.environ.get("TRAJ_HF_OPERATOR") != "1":
        pytest.skip("operator-only: the env/ copies are not in the public snapshot (set TRAJ_HF_SNAPSHOT or TRAJ_HF_OPERATOR=1)")
    try:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(OPERATOR["hf_repo"], f"env/{name}", repo_type="dataset",
                                    revision=INPUTS["hf_dataset_commit"]))
    except Exception as e:  # offline, no token, no huggingface_hub
        pytest.skip(f"HF env/ copy not reachable: {type(e).__name__}")


@pytest.mark.parametrize("name", ENV_FILES)
def test_env_files_equal_the_hf_copy(name):
    """badas3 is canonical. The HF copy equals it, or is the one stale copy pins.json names for that file."""
    mine, theirs = (HARNESS / "env" / name).read_bytes(), _hf_env_copy(name).read_bytes()
    stale = PINS["env"].get("hf_copy_stale", {}).get(name)
    if mine != theirs and stale is not None:
        assert hashlib.sha256(theirs).hexdigest() == stale, f"{name}: the HF copy is neither this file nor the stale one pins.json names"
    else:
        assert mine == theirs, name


def test_stale_hf_copies_are_files_that_changed_here():
    """A hf_copy_stale entry is a file this checkout changed since the HF copy, never a way to excuse a drift."""
    stale = PINS["env"].get("hf_copy_stale", {})
    assert set(stale) <= set(ENV_FILES)
    for name, h in stale.items():
        assert re.fullmatch(r"[0-9a-f]{64}", h) and h != PINS["env"]["files_sha256"][name], name


def test_kway_lock_pins_no_yanked_charset_normalizer():
    """#175: 3.4.8 is yanked on PyPI; the lock pins 3.4.9 and says why, with the 3.4.8 wheel's sha256."""
    text = (HARNESS / "env" / "kway-venv.lock").read_text()
    assert re.search(r"^charset-normalizer==3\.4\.9$", text, re.M) and not re.search(r"^charset-normalizer==3\.4\.8$", text, re.M)
    assert "yanked" in text and "511851c35e4ec8f4be773acd2c0222a7ec6b63971fea8988103632896f174b4b" in text


def _cleanroom_cell(name: str) -> str:
    m = re.search(rf"^\| {re.escape(name)} \| (.+) \|$", CLEANROOM, re.M)
    assert m, f"CLEANROOM.md Parameters table has no row {name!r}"
    return m.group(1)


def _cleanroom_param(name: str) -> str:
    """The first backticked value of a Parameters row."""
    return re.search(r"`([^`]+)`", _cleanroom_cell(name)).group(1)


def _pyproject_version() -> str:
    return re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)


def test_cleanroom_names_the_hf_repos_and_the_six_public_sets():
    allowed = _cleanroom_cell("HF repos allowed")
    assert PUBLIC["hf_repo"] in allowed and "nexar-ai/badas-3.0" in allowed
    assert (OPERATOR is None or OPERATOR["hf_repo"] not in allowed) and "forbidden" in allowed   # the private repo is not an allowed source
    for s in ("nuscenes", "av2-sensor", "av2-tbv", "waymo", "gold-eval-644", "chunk99-eval-100"):
        assert s in _cleanroom_cell("sets in scope"), s
    assert "nexar_3d_recon" in _cleanroom_cell("sets out of scope") and "nexar_manual_gt" in _cleanroom_cell("sets out of scope")


def test_cleanroom_pins_the_weights_revision():
    assert _cleanroom_param("weights revision") == INPUTS["weights_revision"]
    assert INPUTS["weights_revision"] in README


def test_cleanroom_keeps_the_credential_and_shell_rules():
    """Run 9 and DCA run 1: the ADC is never opened, gh and connectors are denied, no login shell, launch lines pass TMPDIR and the GPU."""
    for needle in ("Never open, read, copy or parse `$HOME/.config/gcloud/application_default_credentials.json`",
                   "`Credential` heading", "Bash(gh:*)", "mcp__*", "bash --noprofile --norc", "Never `bash -l`",
                   "TMPDIR=$CR/tmp", "CUDA_VISIBLE_DEVICES=<free gpu index>", "Never kill it", "foreign `CarlaUE4`"):
        assert needle.lower() in CLEANROOM.lower(), needle


def test_cleanroom_dataset_tag_equals_pins_and_readme():
    assert f"| dataset tag | `{PUBLIC['hf_tag']}` |" in README
    assert PUBLIC["hf_dataset_commit"] in README
    assert PUBLIC["hf_repo"] in README


@pre_tag
def test_cleanroom_dataset_tag_is_the_pinned_one():
    assert _cleanroom_param("`HF_TAG`") == PUBLIC["hf_tag"]


def _benchmark_tag() -> str:
    """The badas3 tag the benchmark is audited against (CLEANROOM.md `BADAS3_TAG`, named by the dataset card)."""
    return _cleanroom_param("`BADAS3_TAG`")


def test_cleanroom_badas3_tag_is_the_pyproject_version():
    """The pyproject version, or an earlier patch of the same minor: a patch release that changes no benchmark file (3.12.1)
    keeps the benchmark at the tag its dataset card names (docs/RELEASING.md)."""
    tag, version = (tuple(int(x) for x in v.split(".")) for v in (_benchmark_tag(), _pyproject_version()))
    assert tag[:2] == version[:2] and tag <= version, (_benchmark_tag(), _pyproject_version())


def _hf_card() -> str:
    snap = os.environ.get("TRAJ_HF_SNAPSHOT")
    if snap and (Path(snap) / "README.md").is_file():
        return (Path(snap) / "README.md").read_text()
    try:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(PUBLIC["hf_repo"], "README.md", repo_type="dataset", revision=PUBLIC["hf_dataset_commit"])).read_text()
    except Exception as e:  # offline, no token, no huggingface_hub
        pytest.skip(f"HF dataset card not reachable: {type(e).__name__}")


@pre_tag
def test_card_names_the_badas3_tag_and_the_weights_revision():
    """The card at the pinned commit is the third place the gate reads: it must name this release, and not send the reader to the results repo."""
    card = _hf_card()
    assert _benchmark_tag() in card
    assert INPUTS["weights_revision"] in card
    assert PUBLIC["hf_tag"] in card


@needs_operator
def test_operator_block_is_the_one_place_the_private_repo_is_named():
    """Operator-only checks read the private repo from pins.json; nothing else carries its id as data."""
    assert "operator-only" in OPERATOR["note"]
    # `inputs` is what the operator path pins: the private snapshot, the same tag and commit as the operator block
    assert (OPERATOR["hf_tag"], OPERATOR["hf_dataset_commit"]) == (INPUTS["hf_tag"], INPUTS["hf_dataset_commit"])
    # the evaluation package reads no operator repo at all: the sets are prepared from the official sources
    import ast
    for src in (ROOT / "badas3" / "eval").rglob("*.py"):
        text = src.read_text()
        assert "pins.operator.json" not in text, src
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Constant) and n.value == OPERATOR["hf_repo"]], src


def test_operator_pins_stop_with_a_message_when_the_file_is_missing(tmp_path):
    import pins_io
    (tmp_path / "pins.json").write_text(json.dumps({"public": {}}))
    assert "operator" not in pins_io.load_pins(tmp_path)
    with pytest.raises(SystemExit, match="pins.operator.json"):
        pins_io.operator(pins_io.load_pins(tmp_path))
    (tmp_path / "pins.operator.json").write_text(json.dumps({"operator": {"hf_repo": "o/p"}}))
    assert pins_io.operator(pins_io.load_pins(tmp_path))["hf_repo"] == "o/p"


# CLEANROOM.md and pins.operator.json are operator-side files the public export leaves out: what needs them skips.
if not CLEANROOM:
    import inspect
    for _n, _f in list(globals().items()):
        if _n.startswith("test_") and callable(_f) and any(k in inspect.getsource(_f) for k in ("CLEANROOM", "_cleanroom_", "_benchmark_tag")):
            globals()[_n] = pytest.mark.skip(reason="clean-room protocol not available in this checkout")(_f)
