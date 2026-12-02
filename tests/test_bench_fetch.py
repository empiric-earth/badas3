"""badas3.bench.fetch, the one dataset fetcher: the pin comes from each benchmark's pins.json, the tag is resolved to its
commit and checked before anything is written, the download is by commit, trajectory reads the public repo (or the private one with --operator).

Offline tests mock huggingface_hub. With BADAS3_HUB_TESTS=1 (network) the last tests resolve
the three pins against the Hub and do a meta-only fetch of each."""
import io
import json
import os
import sys
import tarfile
import types
from pathlib import Path

import pytest

from badas3.bench import fetch as F

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 40


def pins(name, *keys):
    harness = ROOT / "benchmarks" / name / "harness"
    if keys[:1] == ("operator",):   # the operator block lives in pins.operator.json, which the public repo does not ship
        if not (harness / "pins.operator.json").is_file():
            pytest.skip("operator-only pins not available in this checkout")
        p = json.loads((harness / "pins.operator.json").read_text())
    else:
        p = json.loads((harness / "pins.json").read_text())
    for k in keys:
        p = p[k]
    return p


class Hub:
    """A stand-in for huggingface_hub: dataset_info(...).sha is `sha`; snapshot_download records its call and writes `files`."""

    def __init__(self, monkeypatch, sha=SHA, files=None):
        self.sha, self.files, self.infos, self.downloads = sha, files or {}, [], []
        hub = self

        class Api:
            def dataset_info(self, repo, revision=None):
                hub.infos.append((repo, revision))
                return types.SimpleNamespace(sha=hub.sha)

        def snapshot_download(repo, repo_type=None, revision=None, local_dir=None, allow_patterns=None, ignore_patterns=None):
            hub.downloads.append({"repo": repo, "revision": revision, "local_dir": local_dir, "allow": allow_patterns, "ignore": ignore_patterns})
            for rel, data in hub.files.items():
                path = Path(local_dir) / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            return local_dir

        monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api, snapshot_download=snapshot_download))


def tar_bytes(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("BADAS_BENCH_ROOT", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


def quiet(*_):
    pass


# ---- the pins ---------------------------------------------------------------------------------------------------------

def test_pins_come_from_each_benchmarks_pins_json():
    n = pins("ncap", "inputs", "ledgers")
    assert F.pin_for("ncap") == {"repo": n["hf_repo"], "tag": n["hf_tag"], "commit": n["hf_dataset_commit"]}
    d = pins("dca", "inputs")
    assert F.pin_for("dca") == {"repo": d["hf_repo"], "tag": d["hf_tag"], "commit": d["hf_dataset_commit"]}
    o = pins("future_trajectory", "operator")
    assert F.pin_for("trajectory", operator=True) == {"repo": o["hf_repo"], "tag": o["hf_tag"], "commit": o["hf_dataset_commit"]}


def test_trajectory_stops_until_the_public_repo_is_pinned(monkeypatch, tmp_path):
    pub = pins("future_trajectory", "public")
    assert pub["hf_repo"] == "nexar-ai/badas3-bench-future-trajectory"
    if pub["hf_tag"] and pub["hf_dataset_commit"]:
        pytest.skip("public repo is pinned; test_trajectory_reads_the_public_repo covers it")
    hub = Hub(monkeypatch)
    with pytest.raises(SystemExit, match="not pinned yet.*--operator"):
        F.fetch("trajectory", root=str(tmp_path), log=quiet)
    assert hub.infos == [] and hub.downloads == []
    with pytest.raises(SystemExit, match="trajectory only"):
        F.fetch("ncap", operator=True, root=str(tmp_path), log=quiet)


def test_trajectory_reads_the_public_repo_once_pinned(monkeypatch, tmp_path):
    pub = pins("future_trajectory", "public")
    if not (pub["hf_tag"] and pub["hf_dataset_commit"]):
        pytest.skip("public repo not pinned yet (step 3 push)")
    hub = Hub(monkeypatch, sha=pub["hf_dataset_commit"])
    F.fetch("trajectory", root=str(tmp_path), meta_only=True, log=quiet)
    assert hub.infos == [(pub["hf_repo"], pub["hf_tag"])]
    d = hub.downloads[0]
    assert d["repo"] == "nexar-ai/badas3-bench-future-trajectory" and d["revision"] == pub["hf_dataset_commit"]
    assert "predictions/*.jsonl" in d["allow"] and "ids/*" in d["allow"]


def test_trajectory_public_pin_is_read_from_the_public_block(monkeypatch, tmp_path):
    """With a pin written into a temporary pins.json the public path resolves it and downloads by commit, no --operator."""
    fake = tmp_path / "benchmarks" / "future_trajectory" / "harness"
    fake.mkdir(parents=True)
    commit = "b" * 40
    (fake / "pins.json").write_text(json.dumps({"public": {"hf_repo": "nexar-ai/x-public", "hf_tag": "v9-cvpr", "hf_dataset_commit": commit}}))
    with pytest.raises(SystemExit, match="pins.operator.json"):   # no operator file, no operator repo
        monkeypatch.setattr(F, "BENCH_DIR", tmp_path / "benchmarks")
        F.pin_for("trajectory", operator=True)
    (fake / "pins.operator.json").write_text(json.dumps({"operator": {"hf_repo": "nexar-ai/x-private", "hf_tag": "v1", "hf_dataset_commit": SHA}}))
    monkeypatch.setattr(F, "BENCH_DIR", tmp_path / "benchmarks")
    assert F.pin_for("trajectory") == {"repo": "nexar-ai/x-public", "tag": "v9-cvpr", "commit": commit}
    assert F.pin_for("trajectory", operator=True)["repo"] == "nexar-ai/x-private"
    hub = Hub(monkeypatch, sha=commit)
    F.fetch("trajectory", root=str(tmp_path / "r"), meta_only=True, log=quiet)
    assert hub.infos == [("nexar-ai/x-public", "v9-cvpr")] and hub.downloads[0]["revision"] == commit
    hub.sha = SHA  # a tag that moved: nothing is downloaded
    hub.downloads.clear()
    with pytest.raises(SystemExit, match="expected"):
        F.fetch("trajectory", root=str(tmp_path / "r"), meta_only=True, log=quiet)
    assert hub.downloads == []


def test_trajectory_operator_reads_the_private_repo(monkeypatch, tmp_path):
    o = pins("future_trajectory", "operator")
    hub = Hub(monkeypatch, sha=o["hf_dataset_commit"])
    F.fetch("trajectory", operator=True, root=str(tmp_path), meta_only=True, log=quiet)
    assert hub.infos == [(o["hf_repo"], o["hf_tag"])]
    assert hub.downloads[0]["repo"].endswith("-private") and hub.downloads[0]["revision"] == o["hf_dataset_commit"]


# ---- the commit check -------------------------------------------------------------------------------------------------

def test_a_tag_that_resolves_elsewhere_is_refused_before_any_download(monkeypatch, tmp_path):
    hub = Hub(monkeypatch, sha="b" * 40)
    with pytest.raises(SystemExit) as e:
        F.fetch("dca", root=str(tmp_path), meta_only=True, log=quiet)
    want = pins("dca", "inputs", "hf_dataset_commit")
    assert f"resolves to {'b' * 40}, expected {want}" in str(e.value)
    assert hub.downloads == [] and not any(tmp_path.iterdir())


def test_expect_commit_overrides_the_pin_and_is_checked(monkeypatch, tmp_path):
    hub = Hub(monkeypatch, sha=SHA)
    with pytest.raises(SystemExit, match="expected " + "c" * 40):
        F.fetch("ncap", root=str(tmp_path), meta_only=True, expect_commit="c" * 40, log=quiet)
    assert hub.downloads == []
    F.fetch("ncap", root=str(tmp_path), meta_only=True, expect_commit=SHA, revision="v9", log=quiet)
    assert hub.downloads[0]["revision"] == SHA


def test_another_revision_is_fetched_unpinned_with_a_note(monkeypatch, tmp_path, capsys):
    hub = Hub(monkeypatch, sha=SHA)
    F.fetch("dca", root=str(tmp_path), meta_only=True, revision="v1.0-cvpr", log=quiet)
    assert hub.downloads[0]["revision"] == SHA
    assert "unpinned" in capsys.readouterr().err


def test_download_is_by_commit_not_by_tag(monkeypatch, tmp_path):
    hub = Hub(monkeypatch, sha=pins("dca", "inputs", "hf_dataset_commit"))
    F.fetch("dca", root=str(tmp_path), meta_only=True, log=quiet)
    assert hub.infos == [("nexar-ai/badas3-bench-dca", pins("dca", "inputs", "hf_tag"))]
    assert hub.downloads[0]["revision"] == pins("dca", "inputs", "hf_dataset_commit")


def test_offline_mode_says_why(monkeypatch, tmp_path):
    class Api:
        def dataset_info(self, *a, **k):
            raise RuntimeError("offline")
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api, snapshot_download=None))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(SystemExit, match="HF_HUB_OFFLINE"):
        F.fetch("dca", root=str(tmp_path), log=quiet)


# ---- layout and file sets ---------------------------------------------------------------------------------------------

def test_snapshot_lands_under_root_and_bench_root_env_is_the_default(monkeypatch, tmp_path):
    hub = Hub(monkeypatch, sha=pins("dca", "inputs", "hf_dataset_commit"))
    monkeypatch.setenv("BADAS_BENCH_ROOT", str(tmp_path / "env"))
    out = F.fetch("dca", meta_only=True, log=quiet)
    assert out == tmp_path / "env" / "_hf" / "badas3-bench-dca"
    out = F.fetch("dca", meta_only=True, root=str(tmp_path / "flag"), log=quiet)
    assert out == tmp_path / "flag" / "_hf" / "badas3-bench-dca"
    out = F.fetch("dca", meta_only=True, local_dir=str(tmp_path / "exact"), log=quiet)
    assert out == tmp_path / "exact"


def test_meta_only_sets(monkeypatch, tmp_path):
    hub = Hub(monkeypatch, sha=pins("dca", "inputs", "hf_dataset_commit"))
    F.fetch("dca", root=str(tmp_path), meta_only=True, log=quiet)
    assert hub.downloads[-1]["ignore"] == ["*/videos/*.mp4", "external_*/assets/*"] and hub.downloads[-1]["allow"] is None
    F.fetch("dca", root=str(tmp_path), log=quiet)
    assert hub.downloads[-1]["ignore"] is None and hub.downloads[-1]["allow"] is None   # everything, videos included
    hub.sha = pins("ncap", "inputs", "ledgers", "hf_dataset_commit")
    F.fetch("ncap", root=str(tmp_path), meta_only=True, log=quiet)
    allow = hub.downloads[-1]["allow"]
    assert "results/**" in allow and "results.tar" in allow and not any(p.startswith("data/") for p in allow)


def test_include_downloads_exactly_those_and_unpacks_nothing(monkeypatch, tmp_path):
    hub = Hub(monkeypatch, sha=pins("ncap", "inputs", "ledgers", "hf_dataset_commit"),
              files={"data/x.tar": tar_bytes([("ncap-twins/v3/x/a.txt", b"1")])})
    F.fetch("ncap", root=str(tmp_path), include=["data/x.tar", "results/*"], log=quiet)
    assert hub.downloads[0]["allow"] == ["data/x.tar", "results/*"]
    assert not (tmp_path / "ncap-twins").exists()
    with pytest.raises(SystemExit, match="alternatives"):
        F.fetch("ncap", root=str(tmp_path), include=["a"], meta_only=True, log=quiet)
    with pytest.raises(SystemExit, match="--set chooses data tars"):
        F.fetch("ncap", root=str(tmp_path), include=["a"], set_="x", log=quiet)


def test_ncap_tars_unpack_to_root_with_their_own_prefix(monkeypatch, tmp_path):
    hub = Hub(monkeypatch, sha=pins("ncap", "inputs", "ledgers", "hf_dataset_commit"),
              files={"data/qwen_3cam.tar": tar_bytes([("ncap-twins/v3/qwen_3cam/f.txt", b"hi")])})
    F.fetch("ncap", root=str(tmp_path), set_="qwen_3cam", log=quiet)
    assert (tmp_path / "ncap-twins" / "v3" / "qwen_3cam" / "f.txt").read_bytes() == b"hi"
    assert "data/qwen_3cam.tar" in hub.downloads[0]["allow"] and "data/qwen_3cam.manifest.parquet" in hub.downloads[0]["allow"]


def test_trajectory_never_downloads_or_unpacks_data(monkeypatch, tmp_path):
    """Trajectory sets are prepared from the official sources: a fetch is the meta files only, and --set is refused."""
    o = pins("future_trajectory", "operator")
    hub = Hub(monkeypatch, sha=o["hf_dataset_commit"],
              files={"data/v3/nuscenes.tar": tar_bytes([("nuscenes/manifest.parquet", b"m")])})
    F.fetch("trajectory", operator=True, root=str(tmp_path), log=quiet)
    assert not any(p.startswith("data/") for p in hub.downloads[0]["allow"]) and "results.tar" in hub.downloads[0]["allow"]
    assert not (tmp_path / "eval").exists()
    with pytest.raises(SystemExit, match="badas3.eval prepare"):
        F.fetch("trajectory", operator=True, root=str(tmp_path), set_="nuscenes", log=quiet)
    with pytest.raises(TypeError):
        F.fetch("trajectory", operator=True, root=str(tmp_path), cut="v3", log=quiet)   # no --cut any more


def test_dca_unpacks_nothing(monkeypatch, tmp_path):
    Hub(monkeypatch, sha=pins("dca", "inputs", "hf_dataset_commit"), files={"roster.csv": b"x"})
    out = F.fetch("dca", root=str(tmp_path), log=quiet)
    assert (out / "roster.csv").is_file() and sorted(p.name for p in tmp_path.iterdir()) == ["_hf"]
    with pytest.raises(SystemExit, match="no sets"):
        F.fetch("dca", root=str(tmp_path), set_="x", log=quiet)


def test_repo_override_needs_a_revision(monkeypatch, tmp_path):
    hub = Hub(monkeypatch)
    with pytest.raises(SystemExit, match="--revision"):
        F.fetch("dca", repo="o/r", root=str(tmp_path), log=quiet)
    F.fetch("dca", repo="o/r", revision="t", root=str(tmp_path), meta_only=True, log=quiet)
    assert hub.infos == [("o/r", "t")] and hub.downloads[0]["local_dir"].endswith("_hf/r")


# ---- the unpack -------------------------------------------------------------------------------------------------------

def test_a_path_escaping_tar_is_refused(tmp_path):
    bad = tmp_path / "bad.tar"
    bad.write_bytes(tar_bytes([("../evil", b"x")]))
    with pytest.raises(SystemExit, match="refusing"):
        F.unpack_tar(bad, tmp_path / "out")
    assert not (tmp_path / "evil").exists()
    with tarfile.open(bad) as t, pytest.raises(SystemExit, match="refusing"):
        F.safe_extract(t, tmp_path / "out2")
    assert not (tmp_path / "evil").exists()


# ---- the command line, and no torch -----------------------------------------------------------------------------------

def test_cli_hands_its_arguments_to_fetch(monkeypatch):
    seen = {}
    monkeypatch.setattr(F, "fetch", lambda bench, **kw: seen.update(bench=bench, **kw))
    F.main(["trajectory", "--operator", "--revision", "t", "--expect-commit", SHA, "--root", "/r", "--meta-only"])
    assert seen == {"bench": "trajectory", "revision": "t", "expect_commit": SHA, "root": "/r", "local_dir": None, "meta_only": True,
                    "include": None, "set_": None, "operator": True, "repo": None}
    F.main(["dca", "--include", "a", "--include", "b"])
    assert seen["include"] == ["a", "b"]
    with pytest.raises(SystemExit):
        F.main(["dca", "--meta-only", "--include", "a"])


def test_the_fetcher_imports_without_torch():
    import subprocess
    code = ("import sys; sys.modules['torch'] = None; sys.modules['transformers'] = None\n"
            "import badas3.bench.fetch as f; assert 'torch' not in [m for m in sys.modules if sys.modules[m]]\n"
            "import badas3\n"
            "try:\n    badas3.BADAS3Model\nexcept ImportError as e:\n    print('lazy', e)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0 and "lazy" in r.stdout, r.stderr


# ---- the Hub (BADAS3_HUB_TESTS=1) -----------------------------------------------------------------------------------

hub_tests = pytest.mark.skipif(os.environ.get("BADAS3_HUB_TESTS") != "1", reason="network test: set BADAS3_HUB_TESTS=1")


@hub_tests
@pytest.mark.parametrize("bench,operator", [("ncap", False), ("dca", False), ("trajectory", False), ("trajectory", True)])
def test_the_pin_resolves_on_the_hub(bench, operator):
    try:
        pin = F.pin_for(bench, operator)
    except SystemExit:
        if operator:
            pytest.skip("operator-only pins not available in this checkout")
        raise
    assert F.resolve_commit(pin["repo"], pin["tag"], pin["commit"], log=quiet) == pin["commit"]


@hub_tests
@pytest.mark.parametrize("bench,operator,marker", [("ncap", False, "golden.json"), ("dca", False, "roster.csv"), ("trajectory", False, "golden.json"), ("trajectory", True, "golden.json")])
def test_meta_only_fetch_from_the_hub(tmp_path, bench, operator, marker):
    include = {"ncap": ["golden.json", "results/s3_file_sha256.txt"], "dca": ["roster.csv", "frozen_thresholds.json"], "trajectory": ["golden.json"]}[bench]
    out = F.fetch(bench, root=str(tmp_path), include=include, operator=operator, log=quiet)
    assert (out / marker).is_file()
