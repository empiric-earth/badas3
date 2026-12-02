"""Euro NCAP crash avoidance -> `ncap` (356 twin pairs, 12,892 commit-step windows per rig). Sample kind SCENARIO.

The bench is synthetic and every pixel of it is ours: Vector's OpenSCENARIO NCAP scenarios (github.com/vectorgrp/
OSC-NCAP-scenarios @ VECTOR_COMMIT, CA-FC_2026, MPL-2.0) expanded into crash/no-crash twins by our generator, played in
esmini 3.7.2 and rendered by us in CARLA 0.9.16. So the official source of this adapter is our own HF dataset repo
nexar-ai/badas3-bench-ncap-crash-avoidance at NCAP_COMMIT: the renders (data/<rig>.tar), the stage (roster, windows,
poses), the scenario catalogue, the dump manifest and the protocol inputs of the scorer (results/cells.json,
rig_observability.csv, frozen_thresholds.json, scenarios/rigs/). The catalogue is a derivative of Vector's MPL-2.0 files
and stays under MPL-2.0 (NOTICE); nothing else upstream is redistributed.

The renders are hosted for convenience, not as the only path: `benchmarks/ncap/rerender/` regenerates the frames of any
pair from the catalogue with the pinned esmini and CARLA (level 3 of the arm), and its check against the hosted frames is
the arm's evidence that the hosted pixels are what the scenario description renders to.

ids/ncap.sources.tsv pins every file the set reads (path, bytes, sha256 = the HF LFS sha256 or the file's own). prepare
writes OUT/ncap/ in the layout `tasks.ncap` reads as `--root`: stage/ (extracted from scenarios/stage.tar), clips/<rig>/
(the commit-step mp4s streamed out of the rig tars, nothing else extracted), and copies of predictions/
dump_manifest.parquet, results/{cells.json, rig_observability.csv, frozen_thresholds.json} and scenarios/rigs/.
`rigs=` limits the rigs (dashcam75 for the 75 deg row, dashcam_3cam150 for the 150 deg row).
"""
from __future__ import annotations

import shutil
import tarfile
import time
from pathlib import Path
from typing import Optional, Sequence

from .base import SCENARIO, Adapter, PrepareReport, check_file, ids_file, read_tsv, say, sha256_file

NCAP_REPO = "nexar-ai/badas3-bench-ncap-crash-avoidance"
NCAP_COMMIT = "4e0682b7c2c65ccf3b88ea472553ef28d5bc6f54"     # tag v1.6-cvpr (benchmarks/ncap/harness/pins.json)
VECTOR_REPO = "https://github.com/vectorgrp/OSC-NCAP-scenarios"
VECTOR_COMMIT = "15365d18bd7d1d6aff46c75938eddaf4325ac8f3"
RIGS = ("dashcam75", "dashcam_3cam150")
META = ("scenarios/stage.tar", "predictions/dump_manifest.parquet", "results/cells.json", "results/rig_observability.csv",
        "results/frozen_thresholds.json")
EXPECTED_STAGE = (356, 712, 12892)       # pairs, uuids, windows of stage/roster.csv


class NCAP(Adapter):
    name = "ncap"
    sets = ("ncap",)
    kind = SCENARIO
    source = f"HF {NCAP_REPO}@{NCAP_COMMIT[:8]} (our renders of Vector OSC-NCAP-scenarios @{VECTOR_COMMIT[:7]})"
    access = "the public ncap mirror, no token; ~5-16 GB per rig while the tars are down, ~0.5 GB of clips per rig"
    licence = "renders, stage and results: Nexar; scenario catalogue: MPL-2.0 (derived from Vector's scenarios)"
    ids_dir: Optional[Path] = None

    def rows(self, rigs: Optional[Sequence[str]] = None) -> list:
        from ..tasks.ncap import RIG_TARS
        tars = {f"data/{t}.tar" for r in (rigs or RIGS) for t, _, _ in RIG_TARS[r]}
        return [r for r in read_tsv(ids_file("ncap.sources.tsv", self.ids_dir))
                if r["path"] in tars or not r["path"].startswith("data/")]

    def fetch(self, raw: Path, set_name: str = "ncap", poses_only: bool = False, rigs: Optional[Sequence[str]] = None,
              **opts) -> None:
        self.check_set(set_name)
        from huggingface_hub import snapshot_download
        pats = [r["path"] for r in self.rows(rigs)]
        pats = [p for p in pats if not p.endswith("/")] + ["scenarios/rigs/*"]
        say(f"fetch: {NCAP_REPO}@{NCAP_COMMIT[:8]}: {len(pats)} patterns")
        snapshot_download(NCAP_REPO, repo_type="dataset", revision=NCAP_COMMIT, local_dir=str(raw), allow_patterns=pats)

    def check(self, raw: Path, set_name: str = "ncap", poses_only: bool = False,
              rigs: Optional[Sequence[str]] = None) -> dict:
        self.check_set(set_name)
        t = time.time()
        bad, touched = [], []
        for r in self.rows(rigs):
            check_file(Path(raw), r["path"], r["bytes"], r["sha256"], bad, touched)
        if not (Path(raw) / "scenarios" / "rigs").is_dir():
            bad.append("missing scenarios/rigs/")
        return {"problems": bad, "touched": touched, "ok": not bad, "wall_s": round(time.time() - t, 1)}

    def verify(self, raw: Path, set_name: str = "ncap", poses_only: bool = False) -> int:
        v = self.check(raw, set_name)
        if not v["ok"]:
            raise ValueError(f"ncap: {len(v['problems'])} files missing or not as pinned: " + "; ".join(v["problems"][:5]))
        return len(v["touched"])

    def prepare(self, raw: Path, out: Path, set_name: str = "ncap", poses_only: bool = False,
                rigs: Optional[Sequence[str]] = None, **_) -> PrepareReport:
        import pandas as pd
        from ..tasks.ncap import EXPECTED_WINDOWS, extract_clips
        self.check_set(set_name)
        t_start = time.time()
        raw, out = Path(raw), Path(out)
        rigs = list(rigs or RIGS)
        set_dir = out / set_name
        rep = PrepareReport(self.name, set_name, expected=len(rigs) * EXPECTED_WINDOWS,
                            ids={"path": str(ids_file("ncap.sources.tsv", self.ids_dir)),
                                 "sha256": sha256_file(ids_file("ncap.sources.tsv", self.ids_dir))})
        say("verify the mirror's files against ids/ncap.sources.tsv")
        v = self.check(raw, set_name, rigs=rigs)
        rep.verify = {k: v[k] for k in v if k != "touched"}
        rep.sources_touched = v["touched"]
        rep.verified_sources = len(v["touched"])
        if not v["ok"]:
            rep.write(set_dir)
            raise SystemExit(f"ncap: the mirror does not match its pins; nothing prepared ({set_dir / 'prepare_report.json'})")
        set_dir.mkdir(parents=True, exist_ok=True)
        tmp = set_dir / "_stage"
        with tarfile.open(raw / "scenarios" / "stage.tar") as t:
            from ...bench.fetch import safe_extract
            safe_extract(t, tmp)
        if (set_dir / "stage").exists():
            shutil.rmtree(set_dir / "stage")
        shutil.move(str(tmp / "ncap-twins" / "v3" / "stage"), set_dir / "stage")
        shutil.rmtree(tmp)
        r = pd.read_csv(set_dir / "stage" / "roster.csv")
        got = (r.pair.nunique(), r.uuid.nunique(), len(r))
        for rel in META[1:]:
            (set_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw / rel, set_dir / rel)
        if (set_dir / "scenarios" / "rigs").exists():
            shutil.rmtree(set_dir / "scenarios" / "rigs")
        shutil.copytree(raw / "scenarios" / "rigs", set_dir / "scenarios" / "rigs")
        built = {}
        for rig in rigs:
            if (set_dir / "clips" / rig).exists():
                shutil.rmtree(set_dir / "clips" / rig)
            extract_clips(raw, set_dir / "clips", [rig])
            built[rig] = sum(1 for _ in (set_dir / "clips" / rig).glob("*.mp4"))
        man = pd.read_parquet(set_dir / "predictions" / "dump_manifest.parquet", columns=["mp4_path"])
        need = {Path(p).name for p in man.mp4_path}
        missing = {rig: sorted(need - {p.name for p in (set_dir / "clips" / rig).glob("*.mp4")}) for rig in rigs}
        rep.built = sum(len(need) - len(m) for m in missing.values())
        rep.missing = [f"{rig}/{n}" for rig, m in missing.items() for n in m]
        rep.tier_a = {"rule": "stage (pairs, uuids, windows) and every dump-manifest clip present per rig",
                      "stage": list(map(int, got)), "stage_expected": list(EXPECTED_STAGE), "clips_per_rig": built,
                      "manifest_clips": len(need), "missing": rep.missing,
                      "exact": tuple(got) == EXPECTED_STAGE and not rep.missing}
        rep.notes = {"rigs": rigs, "regenerate": "benchmarks/ncap/rerender/ (esmini 3.7.2 + CARLA 0.9.16 from the catalogue)"}
        rep.wall_s = round(time.time() - t_start, 1)
        rep.write(set_dir)
        say(f"ncap: stage {got}, clips {built}, {len(rep.missing)} manifest clips missing")
        return rep
