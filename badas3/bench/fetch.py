#!/usr/bin/env python3
"""Download one pinned snapshot of a BADAS-3.0 benchmark dataset repo: the one fetcher for ncap, dca and trajectory.

    export BADAS_BENCH_ROOT=/data/badas3_bench                       # default ~/badas3_bench
    python -m badas3.bench.fetch ncap --meta-only                    # no frame tars: enough for level 1
    python -m badas3.bench.fetch dca --meta-only                     # no videos, no external assets: enough for level 1
    python -m badas3.bench.fetch trajectory --meta-only              # public repo: golden.json, predictions/, ids/ (once pinned)
    python -m badas3.bench.fetch trajectory --operator --meta-only   # private repo: golden.json, results.tar, predictions.tar, env/
    python -m badas3.bench.fetch ncap --set qwen_3cam                # one set, unpacked
    python -m badas3.bench.fetch dca --include 'roster.csv' --include 'results/*'   # exactly these files, nothing unpacked

Repo, tag and commit come from benchmarks/<bench>/harness/pins.json (the trajectory operator block: pins.operator.json). The tag is resolved to its commit first
(`dataset_info(...).sha`; the refs API returns the annotated-tag object id, not the commit), the run stops unless that is
the pinned commit (or --expect-commit), and the download is of the commit, not of the tag, so a tag that moves between
the check and the download cannot change what lands on disk. With a nonzero exit nothing has been written.
Another --revision is fetched unpinned unless --expect-commit names its commit.

The snapshot lands in <root>/_hf/<repo name>/ (--local-dir names another directory). Without --meta-only/--include the
data tars are unpacked too: ncap to <root> (its tars carry the ncap-twins/v3/<store>/ prefix); dca holds plain files and
unpacks nothing; trajectory never downloads data: its sets are prepared from the official sources
(`python -m badas3.eval prepare`), so a trajectory fetch is always the meta files (or --include).

trajectory reads the public repo that pins.json's "public" block names: golden.json, our predictions for the six public sets
and the pose-free window ids, no upstream data. Until that block carries a tag and commit (the step 3 push) it stops with a
message. --operator reads the private repo of pins.operator.json instead (golden.json, the ledgers in results.tar and
predictions.tar; token with read access to the nexar-ai org). ncap and dca read their public-facing repos.
Needs huggingface_hub only and importing this module does not import torch.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence, Tuple

BENCHES = ("ncap", "dca", "trajectory")
PINS_DIR = {"ncap": "ncap", "dca": "dca", "trajectory": "future_trajectory"}
BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmarks"

# What --meta-only downloads (allow-list) or skips (ignore-list), as each arm's fetch.py had it.
META_ALLOW = {
    "ncap": ["*.json", "*.csv", "*.md", "*.py", "env/*", "results/*", "predictions/*", "results.tar", "predictions.tar",
             "results/**", "predictions/**", "scenarios/**"],
    "trajectory": ["*.json", "*.csv", "*.md", "*.py", "env/*", "results.tar", "predictions.tar", "predictions/*.jsonl", "ids/*"],
}
META_IGNORE = {"dca": ["*/videos/*.mp4", "external_*/assets/*"]}


def log_err(msg: str) -> None:
    print(msg, file=sys.stderr)


def pin_for(bench: str, operator: bool = False) -> dict:
    """{repo, tag, commit} of `bench` from its pins.json; trajectory reads the public block, or the operator block with `operator`."""
    path = BENCH_DIR / PINS_DIR[bench] / "harness" / "pins.json"
    if not path.is_file():
        raise SystemExit(f"fetch: no {path}; run from a badas3 checkout, or name --repo and --revision")
    pins = json.loads(path.read_text())
    if operator and bench == "trajectory":
        opf = path.with_name("pins.operator.json")
        if not opf.is_file():
            raise SystemExit(f"fetch: --operator needs {opf.name} beside pins.json; it is not part of the public repo")
        pins["operator"] = json.loads(opf.read_text())["operator"]
    if bench == "ncap":
        p = pins["inputs"]["ledgers"]
    elif bench == "dca":
        p = pins["inputs"]
    else:
        p = pins["operator" if operator else "public"]
        if not p.get("hf_tag") or not p.get("hf_dataset_commit"):
            raise SystemExit("fetch: the public trajectory repo is not pinned yet (pins.json \"public\" has no hf_tag/hf_dataset_commit "
                             "until the step 3 push); pass --operator to read the private repo (needs read access)")
    return {"repo": p["hf_repo"], "tag": p["hf_tag"], "commit": p["hf_dataset_commit"]}


def resolve_commit(repo: str, revision: Optional[str], expect_commit: Optional[str] = None, log: Callable = print) -> str:
    """The commit `revision` names, stopping unless it is `expect_commit`. Nothing is downloaded here."""
    from huggingface_hub import HfApi
    try:
        got = HfApi().dataset_info(repo, revision=revision).sha
    except Exception as e:
        if os.environ.get("HF_HUB_OFFLINE") not in (None, "", "0"):
            raise SystemExit(f"fetch: HF_HUB_OFFLINE is set, so {repo}@{revision or 'main'} cannot be resolved to its commit "
                             "(unset it for this command)") from e
        raise
    log(f"commit {got}")
    if expect_commit and got != expect_commit:
        raise SystemExit(f"{repo}@{revision or 'main'} resolves to {got}, expected {expect_commit}")
    return got


def snapshot(repo: str, revision: Optional[str], expect_commit: Optional[str], local_dir: Path,
             allow: Optional[Sequence[str]] = None, ignore: Optional[Sequence[str]] = None, log: Callable = print) -> Tuple[str, Path]:
    """Resolve and check the commit, then download by it into `local_dir`. Returns (commit, local_dir)."""
    commit = resolve_commit(repo, revision, expect_commit, log)
    from huggingface_hub import snapshot_download
    kw = {}
    if allow is not None:
        kw["allow_patterns"] = list(allow)
    if ignore is not None:
        kw["ignore_patterns"] = list(ignore)
    snapshot_download(repo, repo_type="dataset", revision=commit, local_dir=str(local_dir), **kw)
    log(f"downloaded to {local_dir}")
    return commit, Path(local_dir)


def safe_extract(tar: tarfile.TarFile, dest: Path) -> int:
    """Unpack regular files only, refusing absolute paths, `..` and links. Returns the file count."""
    n = 0
    for m in tar:
        parts = Path(m.name).parts
        if m.isdir():
            continue
        if not m.isfile() or Path(m.name).is_absolute() or ".." in parts:
            raise SystemExit(f"refusing tar member {m.name!r}")
        target = dest / m.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(tar.extractfile(m).read())
        n += 1
    return n


def unpack_tar(path: Path, dest: Path, log: Callable = print) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path) as t:
        if hasattr(tarfile, "data_filter"):
            try:
                t.extractall(dest, filter="data")
            except tarfile.FilterError as e:
                raise SystemExit(f"refusing tar {path.name}: {e}") from e
        else:
            safe_extract(t, dest)


def data_patterns(bench: str, set_: Optional[str]) -> list:
    if bench in ("dca", "trajectory"):
        return []
    pat = "data/" + (set_ or "*")
    return [pat + ".tar", pat + ".manifest.parquet"]


def fetch(bench: str, *, revision: Optional[str] = None, expect_commit: Optional[str] = None, root: Optional[str] = None,
          local_dir: Optional[str] = None, meta_only: bool = False, include: Optional[Iterable[str]] = None,
          set_: Optional[str] = None, operator: bool = False, repo: Optional[str] = None,
          log: Callable = print) -> Path:
    """The snapshot directory of `bench` at its pin (or `revision`). See the module docstring."""
    include = list(include or [])
    if bench not in BENCHES:
        raise SystemExit(f"fetch: bench is one of {', '.join(BENCHES)}, got {bench!r}")
    if operator and bench != "trajectory":
        raise SystemExit(f"fetch: --operator is for trajectory only; {bench} has no operator block")
    if meta_only and include:
        raise SystemExit("fetch: --meta-only and --include are alternatives")
    if (meta_only or include) and set_:
        raise SystemExit("fetch: --set chooses data tars, which --meta-only and --include do not download")
    if bench == "trajectory" and set_:
        raise SystemExit("fetch: trajectory sets are not downloaded; prepare them from the official source "
                         "(python -m badas3.eval prepare <adapter> --set <set>)")
    if bench == "trajectory" and not include:
        meta_only = True
    if bench == "dca" and set_:
        raise SystemExit("fetch: dca has no sets; it holds plain files (--include picks some)")

    if repo:
        if not revision:
            raise SystemExit("fetch: --repo needs --revision, there is no pin to take the tag from")
        pin = {"repo": repo, "tag": None, "commit": None}
    else:
        pin = pin_for(bench, operator)
    revision = revision or pin["tag"]
    if expect_commit is None and revision in (pin["tag"], pin["commit"]):
        expect_commit = pin["commit"]
    elif expect_commit is None:
        log_err(f"fetch: {revision} is not the pinned {pin['tag']}; fetching it unpinned (--expect-commit checks it)")

    root_dir = Path(root or os.environ.get("BADAS_BENCH_ROOT") or "~/badas3_bench").expanduser()
    snap = Path(local_dir).expanduser() if local_dir else root_dir / "_hf" / pin["repo"].split("/")[-1]
    if include:
        allow, ignore = include, None
    elif meta_only:
        allow, ignore = META_ALLOW.get(bench), META_IGNORE.get(bench)
    else:
        allow = (META_ALLOW[bench] + data_patterns(bench, set_)) if bench != "dca" else None
        ignore = None
    _, snap = snapshot(pin["repo"], revision, expect_commit, snap, allow, ignore, log)

    if meta_only or include or bench == "dca":
        return snap
    data = snap / "data"
    for dp, _, fs in os.walk(data):
        for f in sorted(fs):
            if not f.endswith(".tar") or (set_ and f != f"{set_}.tar"):    # earlier fetches left other tars here
                continue
            rel = os.path.relpath(dp, data)
            log(f"unpacking {os.path.join(rel, f)} -> {root_dir}")
            unpack_tar(Path(dp) / f, root_dir, log)
    log(f"done. root: {root_dir}")
    return snap


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m badas3.bench.fetch", description=__doc__.split("\n\n")[0])
    ap.add_argument("bench", choices=BENCHES)
    ap.add_argument("--revision", help="tag or commit (default: the pinned tag)")
    ap.add_argument("--expect-commit", metavar="40-HEX", help="exit non-zero unless the revision resolves to this commit (default: the pin, when the revision is the pinned tag)")
    ap.add_argument("--root", help="default $BADAS_BENCH_ROOT, else ~/badas3_bench")
    ap.add_argument("--local-dir", help="the snapshot directory itself (default <root>/_hf/<repo name>)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--meta-only", action="store_true", help="no data tars, videos or assets: what level 1 reads")
    g.add_argument("--include", action="append", metavar="GLOB", help="download exactly these files (repeatable), unpack nothing")
    ap.add_argument("--set", dest="set_", help="one set name (ncap)")
    ap.add_argument("--operator", action="store_true", help="trajectory: the private repo of pins.operator.json (operator-only)")
    ap.add_argument("--repo", help="a repo other than the pin's (needs --revision)")
    a = ap.parse_args(argv)
    fetch(a.bench, revision=a.revision, expect_commit=a.expect_commit, root=a.root, local_dir=a.local_dir, meta_only=a.meta_only,
          include=a.include, set_=a.set_, operator=a.operator, repo=a.repo)


if __name__ == "__main__":
    main()
