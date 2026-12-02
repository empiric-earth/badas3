"""The staged-builder base the nuScenes index uses (fetch -> index -> plan; `datasets.nuscenes.NuScenesIndex`), and the
vendored official split lists under datasets/data/ (the maintainer `plan` rules read them). Kept from the builders that the
adapters replaced.

A builder owns one output directory `<root>/<set>` and records which stages finished in
`<root>/<set>/build_state.json`. Stages are idempotent: re-running skips work whose outputs
exist (clips, index caches), so a killed build resumes where it stopped. `limit` caps the
number of source units (scenes, logs, segments, clips) for smoke runs and is recorded in the
state file so a limited build is never mistaken for a full one.

Options arrive as strings from the CLI (`--opt key=value`); `OPTIONS` documents them per
builder together with the raw-source access each stage needs.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

DATA_DIR = Path(__file__).resolve().parent / "data"
STAGES = ("fetch", "index", "plan", "cut")


def data_file(name: str) -> Path:
    """A vendored split list (official val scene / log ids) shipped with the package."""
    p = DATA_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"vendored list {name} not found at {p}; pass the list explicitly")
    return p


def read_lines(path) -> list:
    return [l.strip() for l in open(path) if l.strip()]


def limited(seq, limit: Optional[int]):
    return list(seq)[:limit] if limit else list(seq)


class Builder:
    """Base class. Subclasses set the class attributes and implement the stages they have;
    a missing stage is a documented no-op."""
    name: str = ""                       # registry name
    set_name: str = ""                   # output directory under root (the benchmark set name)
    description: str = ""
    raw_source: str = ""
    access: str = ""                     # what the fetch stage needs (credentials, licences, bandwidth)
    OPTIONS: Dict[str, str] = {}
    stages: Sequence[str] = STAGES

    def __init__(self, root, limit: Optional[int] = None, **opts: Any):
        self.root = Path(root)
        self.limit = int(limit) if limit else None
        self.opts = dict(opts)
        unknown = set(self.opts) - set(self.OPTIONS)
        if unknown:
            raise ValueError(f"{self.name}: unknown options {sorted(unknown)}; known: {sorted(self.OPTIONS)}")

    # ------------------------------------------------------------------ paths and state
    @property
    def out_dir(self) -> Path:
        d = self.root / self.set_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def work_dir(self) -> Path:
        """Scratch for fetched raw material and index caches, beside the set."""
        d = self.root / "_raw" / self.set_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def state_path(self) -> Path:
        return self.out_dir / "build_state.json"

    def state(self) -> dict:
        if self.state_path.exists():
            return json.load(open(self.state_path))
        return {"builder": self.name, "set": self.set_name, "stages": {}, "limit": self.limit}

    def mark(self, stage: str, **info) -> None:
        st = self.state()
        st["stages"][stage] = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "limit": self.limit, **info}
        st["limit"] = self.limit
        json.dump(st, open(self.state_path, "w"), indent=1)

    def opt(self, key: str, default: Any = None) -> Any:
        return self.opts.get(key, default)

    def opt_path(self, key: str, default: Optional[str] = None) -> Optional[Path]:
        v = self.opts.get(key, default)
        return None if v is None else Path(os.path.expanduser(str(v)))

    def log(self, msg: str) -> None:
        print(f"[{self.name}] {msg}", flush=True)

    # ------------------------------------------------------------------ stages
    def fetch(self) -> None:
        self.log("fetch: nothing to do (raw material must already be on disk; see OPTIONS)")

    def index(self) -> None:
        self.log("index: nothing to do")

    def plan(self) -> None:
        self.log("plan: nothing to do")

    def cut(self) -> None:
        self.log("cut: nothing to do")

    def run(self, stages: Optional[Sequence[str]] = None) -> Path:
        stages = list(stages or self.stages)
        for s in stages:
            if s not in STAGES:
                raise ValueError(f"unknown stage {s!r}; stages are {STAGES}")
        t0 = time.time()
        for s in stages:
            self.log(f"stage {s} ...")
            getattr(self, s)()
            self.mark(s)
        self.log(f"done in {(time.time() - t0) / 60:.1f} min -> {self.out_dir}")
        return self.out_dir

    # ------------------------------------------------------------------ help
    @classmethod
    def help(cls) -> str:
        lines = [f"{cls.name}: {cls.description}", f"  set: {cls.set_name}", f"  raw source: {cls.raw_source}",
                 f"  access: {cls.access}", "  options:"]
        for k, v in cls.OPTIONS.items():
            lines.append(f"    {k}: {v}")
        return "\n".join(lines)


__all__ = ["Builder", "STAGES", "DATA_DIR", "data_file", "read_lines", "limited"]
