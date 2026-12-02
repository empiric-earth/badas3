"""Nexar Collision Prediction (Kaggle 2025) test split: the `kaggle_test` risk set (1,344 clips, 672 positive).

Official source: the Hugging Face dataset `nexar-ai/nexar_collision_prediction` (Nexar, gated with automatic approval,
Nexar Open Data License). `fetch` downloads the test videos and `solution.csv` at the pinned revision with the user's
own token; `verify` checks all 1,344 videos and `solution.csv` against `ids/risk/kaggle_test.sources.tsv` (the hub's
LFS sha256, recomputed on the local copy the published numbers were produced from). Labels are the dataset's
`solution.csv` (id, target, Usage = Public / Private, group = lead time 0 / 1 / 2): nothing extra is published.

    RAW/solution.csv
    RAW/test-public/{positive,negative}/<id>.mp4      Public split (667 clips)
    RAW/test-private/{positive,negative}/<id>.mp4     Private split (677 clips)

Both Kaggle protocols (single window, sliding) read this one set; the protocol belongs to badas3.eval.tasks.risk.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .base import CLIP, Adapter, PrepareReport
from .risk_clips import read_sources, verify_files, write_clip_set

HF_REPO = "nexar-ai/nexar_collision_prediction"
HF_REVISION = "7535d0656dac31d7da2846913bb69c6331d2a70a"      # the dataset commit the pins were taken from
PATTERNS = ["solution.csv", "LICENSE", "README.md", "test-public/*/*.mp4", "test-private/*/*.mp4"]


class NexarCollision(Adapter):
    name = "nexar_collision"
    sets = ("kaggle_test",)
    kind = CLIP
    source = f"https://huggingface.co/datasets/{HF_REPO}"
    access = "a Hugging Face account that accepted the dataset's terms (gated, approved automatically); about 5 GB"
    licence = "Nexar Open Data License (the dataset's LICENSE)"

    def fetch(self, raw: Path, set_name: str = "kaggle_test", poses_only: bool = False) -> None:
        self.check_set(set_name)
        from huggingface_hub import snapshot_download
        snapshot_download(HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=str(raw), allow_patterns=PATTERNS)

    def verify(self, raw: Path, set_name: str = "kaggle_test", poses_only: bool = False) -> int:
        self.check_set(set_name)
        return verify_files(Path(raw), read_sources(set_name))

    def rows(self, raw: Path, set_name: str = "kaggle_test") -> list:
        """solution.csv in file order -> CLIP rows; the video of id 204 is the pinned path whose stem is 00204."""
        by_stem = {Path(p).stem: p for p in read_sources(set_name) if p.endswith(".mp4")}
        out = []
        with open(Path(raw) / "solution.csv", newline="") as f:
            for r in csv.DictReader(f):
                if not r.get("id"):
                    continue
                cid = f"{int(r['id']):05d}"
                out.append({"clip_id": cid, "upstream": by_stem[cid], "target": int(r["target"]), "time_of_event": None,
                            "group": None, "usage": r["Usage"], "lead_group": int(r["group"]), "synth_source": None})
        return out

    def prepare(self, raw: Path, out: Path, set_name: str = "kaggle_test", poses_only: bool = False) -> PrepareReport:
        self.check_set(set_name)
        raw, out = Path(raw), Path(out)
        rep = PrepareReport(self.name, set_name, expected=sum(1 for p in read_sources(set_name) if p.endswith(".mp4")))
        rep.verified_sources = self.verify(raw, set_name)
        rows = self.rows(raw, set_name)
        write_clip_set(out / set_name, raw, rows)
        rep.built = len(rows)
        rep.notes = {"hf_repo": HF_REPO, "hf_revision": HF_REVISION, "positives": sum(r["target"] for r in rows),
                     "public": sum(r["usage"] == "Public" for r in rows), "private": sum(r["usage"] == "Private" for r in rows)}
        rep.write(out / set_name)
        return rep
