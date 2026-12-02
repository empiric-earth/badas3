"""The collision-risk CLIP format and the pieces the four risk adapters share.

A risk set is a list of labelled upstream videos. `prepare` never re-encodes: it verifies every upstream file against
the published pins, links it under `OUT/<set>/upstream/<upstream path>` and writes `OUT/<set>/clips.parquet`, one row
per scored clip:

    clip_id        the id the published predictions and label files use (Kaggle "00204", DAD "positive/000461.mp4",
                   DoTA "0RJPQ_97dcs_003475.mp4", DADA-2000 "10/068.avi"; synthetic negatives "<id>_synth_neg")
    video          path of the video relative to OUT/<set>/ (a symlink to the verified upstream file)
    upstream       the file's path inside the official release
    target         1 = the recording vehicle is in a collision / near-collision, 0 = not
    time_of_event  event time on the video clock in seconds (positives of the external sets), else null
    group          scoring group ("ego_involved"; Kaggle: null)
    usage          Kaggle only: Public / Private
    lead_group     Kaggle only: 0 / 1 / 2 = event 0.5 / 1.0 / 1.5 s after the clip's last frame
    synth_source   synthetic negatives: the clip_id whose early windows (timestamp <= 4.0 s) form this negative

The model reads frames straight from `video` (badas3.eval.tasks.risk: cv2 full decode, index round(i * fps / 8)). A
synthetic negative has no video of its own: it is scored from its source's windows.

Published files per set under `ids/risk/`: `<set>.sources.tsv` (path, bytes, sha256 of every upstream file the set
reads) and, for the external sets, `<set>.labels.csv` (Nexar's ego-centric re-annotation, keyed by clip_id and
upstream path; the columns above). The Kaggle labels are the dataset's own public `solution.csv`.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .base import CLIP, Adapter, PrepareReport, ids_file
from .base import sha256_file  # noqa: F401  (re-exported)

COLUMNS = ["clip_id", "video", "upstream", "target", "time_of_event", "group", "usage", "lead_group", "synth_source"]


def read_sources(name: str) -> Dict[str, Tuple[int, str]]:
    """ids/risk/<name>.sources.tsv -> {upstream path: (bytes, sha256)}."""
    with open(ids_file(f"risk/{name}.sources.tsv"), newline="") as f:
        return {r["path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f, delimiter="\t")}


def read_labels(name: str) -> List[dict]:
    """ids/risk/<name>.labels.csv as rows of the CLIP columns (no `video` yet); file order is kept."""
    out = []
    with open(ids_file(f"risk/{name}.labels.csv"), newline="") as f:
        for r in csv.DictReader(f):
            t = r["time_of_event"]
            out.append({"clip_id": r["clip_id"], "upstream": r["upstream"], "target": int(r["target"]),
                        "time_of_event": float(t) if t else None, "group": r["group"] or None,
                        "usage": None, "lead_group": None, "synth_source": r["synth_source"] or None})
    return out


def verify_files(raw: Path, sources: Dict[str, Tuple[int, str]], need: Optional[Iterable[str]] = None,
                 hash_files: bool = True) -> int:
    """Check size (and sha256) of every needed upstream file under `raw`; raises on the first missing or changed one."""
    n = 0
    for p in (sorted(need) if need is not None else sorted(sources)):
        if p not in sources:
            raise KeyError(f"{p}: no published pin")
        size, digest = sources[p]
        f = raw / p
        if not f.is_file():
            raise FileNotFoundError(f"{f}: missing (expected {size} bytes, sha256 {digest[:16]})")
        if f.stat().st_size != size:
            raise ValueError(f"{f}: {f.stat().st_size} bytes, the published pin says {size}")
        if hash_files and sha256_file(f) != digest:
            raise ValueError(f"{f}: sha256 differs from the published pin {digest[:16]}")
        n += 1
    return n


def write_clip_set(out_set: Path, raw: Path, rows: List[dict]) -> Path:
    """Link each row's upstream file under out_set/upstream/ and write out_set/clips.parquet (COLUMNS, file order)."""
    import pandas as pd
    out_set.mkdir(parents=True, exist_ok=True)
    recs = []
    for r in rows:
        rel = Path("upstream") / r["upstream"]
        link = out_set / rel
        if not r.get("synth_source"):
            link.parent.mkdir(parents=True, exist_ok=True)
            src = (raw / r["upstream"]).resolve()
            if link.is_symlink() or link.exists():
                if link.resolve() != src:
                    link.unlink()
            if not link.exists():
                os.symlink(src, link)
        recs.append({**{c: r.get(c) for c in COLUMNS}, "video": rel.as_posix()})
    df = pd.DataFrame(recs, columns=COLUMNS)
    df["target"] = df["target"].astype("int64")
    df["time_of_event"] = df["time_of_event"].astype("float64")
    df["lead_group"] = df["lead_group"].astype("Int64")
    p = out_set / "clips.parquet"
    df.to_parquet(p, index=False)
    return p


def read_clip_set(set_dir: Path) -> List[dict]:
    """OUT/<set>/clips.parquet -> rows (NaN / NA -> None), file order."""
    import pandas as pd
    df = pd.read_parquet(Path(set_dir) / "clips.parquet")
    rows = []
    for r in df.to_dict("records"):
        rows.append({k: (None if (v is None or (not isinstance(v, str) and pd.isna(v))) else v) for k, v in r.items()})
    for r in rows:
        r["target"] = int(r["target"])
        if r["lead_group"] is not None:
            r["lead_group"] = int(r["lead_group"])
        if r["time_of_event"] is not None:
            r["time_of_event"] = float(r["time_of_event"])
    return rows


class LabelledClipAdapter(Adapter):
    """An external risk set: published labels (`<set>.labels.csv`) over upstream files pinned in `<set>.sources.tsv`.
    Subclasses set name, sets, source, access, licence, `layout` (what `--raw` must look like) and `download`."""
    kind = CLIP
    layout: str = ""
    download: str = ""

    def fetch(self, raw: Path, set_name: str, poses_only: bool = False) -> None:
        """No scripted download: a no-op when RAW already holds the release as pinned (the user downloaded it by hand),
        else the instructions."""
        self.check_set(set_name)
        if Path(raw).is_dir() and self.check(raw, set_name)["ok"]:
            print(f"== {self.name}: {raw} already holds {set_name} as pinned (manual download); nothing to fetch", flush=True)
            return
        raise NotImplementedError(f"{self.name}: no stable download URL to script. Download it by hand: {self.download}\n"
                                  f"then point --raw at the directory that holds: {self.layout}")

    def verify(self, raw: Path, set_name: str, poses_only: bool = False) -> int:
        self.check_set(set_name)
        rows = read_labels(set_name)
        return verify_files(Path(raw), read_sources(set_name), {r["upstream"] for r in rows if not r["synth_source"]})

    def prepare(self, raw: Path, out: Path, set_name: str, poses_only: bool = False) -> PrepareReport:
        self.check_set(set_name)
        raw, out = Path(raw), Path(out)
        rows = read_labels(set_name)
        rep = PrepareReport(self.name, set_name, expected=len(rows))
        rep.verified_sources = self.verify(raw, set_name)
        write_clip_set(out / set_name, raw, rows)
        rep.built = len(rows)
        rep.notes = {"positives": sum(r["target"] for r in rows),
                     "synthetic_negatives": sum(1 for r in rows if r["synth_source"]), "labels": f"ids/risk/{set_name}.labels.csv"}
        rep.write(out / set_name)
        return rep


__all__ = ["COLUMNS", "sha256_file", "read_sources", "read_labels", "verify_files", "write_clip_set", "read_clip_set",
           "LabelledClipAdapter"]
