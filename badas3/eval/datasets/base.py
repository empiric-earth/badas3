"""The dataset adapter contract: official download -> BADAS samples. One adapter per upstream dataset.

An adapter is the only code that knows a dataset. It fetches from the official source, verifies the files against
pins published with the package, and turns a published id list into samples, deterministically. It knows nothing about
models, metrics or reports: `badas3.eval.tasks` consume the samples it prepares.

    python -m badas3.eval fetch   <adapter> --raw RAW [--set S] [--poses-only]
    python -m badas3.eval verify  <adapter> --raw RAW --set S [--poses-only]
    python -m badas3.eval prepare <adapter> --raw RAW --out OUT --set S [--poses-only] [--ffmpeg BIN]

`prepare` writes `OUT/<set>/` in one of the formats of `badas3.eval.formats` and a `prepare_report.json` (what was built,
the pins it verified, counts against the id list). Nothing third-party is shipped with the package: only id lists,
checksums of the upstream files, and labels that are Nexar's own (`ids/`).

Every adapter, whatever its sample kind, is driven through the same four calls of `Adapter` (the documented extension
point; docs/EVALUATION.md "Add your own dataset" walks through a complete one):

    fetch(raw, set)          official source -> raw, idempotent; a manual-download dataset raises with instructions
    check(raw, set)          {"ok", "problems", "touched", "wall_s"}: every upstream file against its pins, never raises
    prepare(raw, out, set)   check, then write OUT/<set>/ in one format of badas3.eval.formats and a PrepareReport
    plan(raw, set)           optional, maintainer only: derive the published id list (not on the reproduction path)

`verify` is `check` that raises; an adapter implements whichever of the two is natural and inherits the other.
`prepare_set` is the driver the CLI and `reproduce` call: it passes only the options the adapter's `prepare` accepts,
refuses an unknown set, and completes the report every adapter writes (`OUT/<set>/prepare_report.json`) with the same
fields: the id list or label file it read and its sha256 (`pin_ids`), the adapter's source and licence, and the sha256 of
the set's index file (manifest.parquet or clips.parquet), so two prepares of the same inputs can be compared by one
digest. Determinism is part of the contract: the same raw files, ids and pinned encoder give a byte-identical index
file, and clips that are byte-identical wherever the pinned encoder binary is the one used.

`WindowAdapter` is the shared driver of the window sets (sample kind WINDOW): the per-set `SetReader` says which upstream
files a set needs and how one published id maps to poses and source frames; the driver verifies, writes the manifest
through `formats.WindowWriter`, encodes the clips with `encoder.encode_clip`, and reports the window identity (tier A)
against the id list, the poses (tier B) when the id list carries reference poses, and the clip bytes against
`ids/<set>.clips.sha256` (reported, not gated: a clip is a re-encode).
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

IDS_DIR = Path(__file__).resolve().parent / "ids"

# Sample kinds, one per on-disk format in badas3.eval.formats
WINDOW = "window"        # 16 frames at 8 Hz ending at t0, 20 present + 64 future ego poses at 10 Hz (trajectory, ego 2 s, speed)
SEQUENCE = "sequence"    # a long native-rate video with its GT ego track (ego pose, full video; KITTI drives)
CLIP = "clip"            # a labelled video clip, scored over sliding windows (collision risk)
SCENARIO = "scenario"    # a closed scenario with agents to score a committed plan against (NCAP, DCA)


class NotIncluded(FileNotFoundError):
    """A published file the adapter needs is not in this release (e.g. the dataset is switched off)."""


def ids_file(name: str, ids_dir: Optional[Path] = None) -> Path:
    p = (ids_dir or IDS_DIR) / name
    if not p.exists():
        raise NotIncluded(f"{name}: not included in this release (looked for {p})")
    return p


def say(msg: str) -> None:
    print(f"== {msg}", flush=True)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def read_tsv(path: Path) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check_file(root: Path, rel: str, size: int, sha256: str, bad: list, touched: list, **meta) -> None:
    """One pinned upstream file: present, `size` bytes, `sha256`. Problems go to `bad`, what was read to `touched`."""
    p = root / rel
    if not p.exists():
        bad.append(f"missing {rel}")
        return
    if p.stat().st_size != int(size):
        bad.append(f"size {rel}: {p.stat().st_size} != {size}")
        return
    got = sha256_file(p)
    if got != sha256:
        bad.append(f"sha256 {rel}: {got} != {sha256}")
    touched.append({"path": rel, **meta, "bytes": int(size), "sha256": got})


def group_digest(root: Path, files) -> dict:
    """One pin for many files (a log's frames, a drive's PNGs): their count, total bytes, and the sha256 of the sorted
    lines "<path relative to root>\\t<bytes>\\t<sha256>\\n". Changing, adding or removing any file changes it."""
    lines = sorted(f"{Path(f).relative_to(root)}\t{Path(f).stat().st_size}\t{sha256_file(f)}\n" for f in files)
    return {"n_files": len(lines), "bytes": sum(Path(f).stat().st_size for f in files),
            "sha256": hashlib.sha256("".join(lines).encode()).hexdigest()}


@dataclass
class PrepareReport:
    adapter: str
    set_name: str
    expected: int
    built: int = 0
    missing: List[str] = field(default_factory=list)
    verified_sources: int = 0
    poses_only: bool = False
    notes: Dict[str, object] = field(default_factory=dict)
    ids: Optional[dict] = None            # the id list: path and sha256
    verify: Optional[dict] = None         # the upstream check, without the per-file list
    sources_touched: List[dict] = field(default_factory=list)
    encoder: Optional[dict] = None
    tier_a: Optional[dict] = None         # window identity against the id list
    tier_b: Optional[dict] = None         # poses against reference poses, when the id list carries them
    tier_c_bytes: Optional[dict] = None   # clip sha256 against ids/<set>.clips.sha256 (reported)
    wall_s: Optional[float] = None
    index: Optional[dict] = None          # the set's index file (manifest.parquet / clips.parquet): path and sha256

    def pin_ids(self, path: Path) -> None:
        """Record the published list this set was built from (an id list, a label file, a sources pin)."""
        self.ids = {**(self.ids or {}), "path": Path(path).name, "sha256": sha256_file(path)}

    @property
    def exact(self) -> bool:
        return self.built == self.expected and not self.missing and (self.tier_a is None or bool(self.tier_a.get("exact")))

    def write(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / "prepare_report.json"
        d = {**self.__dict__, "exact": self.exact, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        p.write_text(json.dumps(d, indent=1, default=str) + "\n")
        return p


INDEX_FILES = ("manifest.parquet", "clips.parquet")   # the index file of each format with one (window, clip)


class Adapter:
    """The extension point: one subclass per upstream dataset. Set the class attributes, implement `fetch`, `check` (or
    `verify`) and `prepare`; `plan` is optional. See the module docstring for the contract and `prepare_set` for what the
    driver adds to every report.

    - `fetch(raw, set_name, poses_only)` downloads from the official source into `raw`. Idempotent and resumable. A
      dataset without a scriptable download raises NotImplementedError naming the page and the layout `raw` must have.
    - `check(raw, set_name, poses_only)` checks every upstream file the set needs against the published pins
      (`ids/<set>.sources.tsv` or equivalent) and returns {"ok", "problems", "touched", "wall_s"}; it does not raise
      on a mismatch. `verify` (same arguments) returns the number of files checked and raises on a mismatch. Implement
      either; the other is derived.
    - `prepare(raw, out, set_name, poses_only, **options)` reads the published id list for `set_name` and writes the
      BADAS format for exactly those ids into `out/<set_name>/`, returning a PrepareReport it has also written there.
      It never re-derives which samples exist, and it stops (SystemExit, or the error `verify` raises) before writing
      anything when the upstream does not match its pins.
    - `plan(raw, set_name)` (maintainer only, optional) derives an id list from the raw data with the documented rule;
      it is how the published lists were made and is not part of the reproduction path.
    """
    name: str = ""
    sets: Sequence[str] = ()
    kind: str = WINDOW
    source: str = ""           # the official source, as a user would find it
    access: str = ""           # what a user needs: an account, a licence acceptance, credentials, disk
    licence: str = ""          # the upstream licence, as its owner states it

    def fetch(self, raw: Path, set_name: str, poses_only: bool = False) -> None:
        raise NotImplementedError

    def check(self, raw: Path, set_name: str, poses_only: bool = False) -> dict:
        """Default: `verify`, its exception turned into a problem (for adapters that implement `verify` only)."""
        if type(self).verify is Adapter.verify:
            raise NotImplementedError(f"{self.name}: implement check or verify")
        t = time.time()
        try:
            n = self.verify(raw, set_name, poses_only)
            problems, touched = [], [{"n_files": int(n)}]
        except (OSError, ValueError, KeyError) as e:
            problems, touched = [f"{type(e).__name__}: {e}"], []
        return {"problems": problems, "touched": touched, "ok": not problems, "wall_s": round(time.time() - t, 1)}

    def verify(self, raw: Path, set_name: str, poses_only: bool = False) -> int:
        """Default: `check`, raising ValueError on the first problems."""
        if type(self).check is Adapter.check:
            raise NotImplementedError(f"{self.name}: implement check or verify")
        v = self.check(raw, set_name, poses_only)
        if not v["ok"]:
            raise ValueError(f"{set_name}: {len(v['problems'])} upstream files missing or not as pinned: "
                             + "; ".join(v["problems"][:5]))
        return n_checked(v)

    def prepare(self, raw: Path, out: Path, set_name: str, poses_only: bool = False) -> PrepareReport:
        raise NotImplementedError

    def plan(self, raw: Path, set_name: str) -> Iterable[dict]:
        raise NotImplementedError(f"{self.name}: the id list is published; deriving it is a maintainer task")

    def check_set(self, set_name: str) -> None:
        if set_name not in self.sets:
            raise KeyError(f"{self.name}: unknown set {set_name!r}; known: {', '.join(self.sets)}")

    def id_list(self, set_name: str) -> Optional[Path]:
        """The published list a set is built from, for the report: the first of ids/<set>.ids.parquet,
        ids/risk/<set>.labels.csv, ids/risk/<set>.sources.tsv, ids/<set>.sources.tsv that exists."""
        d = getattr(self, "ids_dir", None) or IDS_DIR
        for rel in (f"{set_name}.ids.parquet", f"risk/{set_name}.labels.csv", f"risk/{set_name}.sources.tsv",
                    f"{set_name}.sources.tsv"):
            if (d / rel).is_file():
                return d / rel
        return None

    def describe(self) -> dict:
        return {"name": self.name, "kind": self.kind, "sets": list(self.sets), "source": self.source,
                "access": self.access, "licence": self.licence}

    def prepare_set(self, raw: Path, out: Path, set_name: str, poses_only: bool = False, **options) -> PrepareReport:
        """The one driver of `prepare` (CLI, reproduce): options the adapter's `prepare` does not take are dropped
        (None-valued ones silently, others listed in the report's notes), then the report is completed with the
        fields every adapter shares and rewritten: the adapter description, and the sha256 of the set's index file.
        `lens_match` (a target focal / width) is the set's built-in source profile at that target (`set_profile`),
        handed to `prepare` as `profile`."""
        self.check_set(set_name)
        params = inspect.signature(self.prepare).parameters
        takes_all = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        given = {k: v for k, v in options.items() if v is not None and v is not False}
        if "lens_match" in given and hasattr(self, "set_profile"):
            if "profile" in given:
                raise ValueError("lens_match and profile both name the presentation: give one")
            given["profile"] = self.set_profile(set_name, given.pop("lens_match"))
        passed = {k: v for k, v in given.items() if takes_all or k in params}
        ignored = sorted(set(given) - set(passed))
        rep = self.prepare(Path(raw), Path(out), set_name, poses_only, **passed)
        set_dir = Path(out) / set_name
        if rep.ids is None and self.id_list(set_name) is not None:
            rep.pin_ids(self.id_list(set_name))
        rep.notes = {**(rep.notes or {}), "adapter": self.describe(), **({"options_ignored": ignored} if ignored else {})}
        for f in INDEX_FILES:
            if (set_dir / f).is_file():
                rep.index = {"path": f, "sha256": sha256_file(set_dir / f)}
                break
        rep.write(set_dir)
        return rep


def _stat(raw: Path, rel: str) -> Optional[list]:
    p = raw / rel
    return [p.stat().st_size, p.stat().st_mtime_ns] if p.is_file() else None


def write_stamp(stamp: Path, key: str, raw: Path, v: dict) -> None:
    """Record a passed check, only when every checked entry is a file under RAW whose size and mtime can vouch for it."""
    files = {t["path"]: _stat(raw, t["path"]) for t in v["touched"] if "path" in t}
    if not files or len(files) != len(v["touched"]) or None in files.values():
        return
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps({"pins": key, "files": files, "check": v}) + "\n")


def read_stamp(stamp: Path, key: str, raw: Path) -> Optional[dict]:
    """The stamped check result, or None when the pins or any file's size or mtime changed since it was written."""
    try:
        d = json.loads(stamp.read_text())
    except (OSError, ValueError):
        return None
    if d.get("pins") != key or any(_stat(raw, rel) != st for rel, st in d["files"].items()):
        return None
    return d["check"]


def n_checked(v: dict) -> int:
    """Files a check result covers: one per touched entry, or the count an entry carries (the derived `check`)."""
    return sum(int(t.get("n_files", 1)) for t in v["touched"])


# ============================================================================ window sets
class SetReader:
    """One set of a window adapter over a raw tree laid out as the provider names its files. Subclasses implement
    fetch, verify, window and frames; `open` runs once before the windows (indices, extraction).

    `window(row)` maps one published id row to (present, future, extra columns, source frame ids); `frames(frame_ids)`
    returns the 16 BGR frames, already squashed to 256x256."""
    clip_style = "uuid"   # WindowWriter clip naming: <uuid>.mp4; "uuid_w" is <uuid>_wNN.mp4

    def __init__(self, adapter: "WindowAdapter", set_name: str, raw: Path):
        self.adapter, self.set_name, self.raw = adapter, set_name, Path(raw)

    def pin(self, suffix: str) -> Path:
        """ids/<source set><suffix>: the pins of the upstream files this set reads."""
        return ids_file(self.adapter.source_set(self.set_name) + suffix, self.adapter.ids_dir)

    @property
    def sources(self) -> Path:
        return self.pin(".sources.tsv")

    def fetch(self, poses_only: bool = False, **opts) -> None:
        raise NotImplementedError

    def verify(self, poses_only: bool = False) -> dict:
        """{"problems": [...], "touched": [...], ...}: every upstream file the set needs (poses_only: just the pose sources)."""
        raise NotImplementedError

    presentation = None   # a badas3.presentation.Presentation applied to each native frame before the square resize; None = squash

    def open(self, work: Path, clips: bool = True) -> None:
        """Anything the per-window step needs once."""

    def window(self, row: dict):
        raise NotImplementedError

    def frames(self, frame_ids) -> list:
        raise NotImplementedError

    def sequence(self, row: dict, set_dir: Path, exe: Path, overwrite: bool = False) -> None:
        """A SEQUENCE set: write <set_dir>/<id>.mp4 and its GT file for one published id."""
        raise NotImplementedError


def read_ids(path: Path):
    """(rows, reference poses or None): the published id list carries no poses; an operator's manifest may."""
    import pyarrow.parquet as pq
    t = pq.read_table(str(path))
    cols = ("present_pose_ego", "future_pose_ego")
    if not all(c in t.column_names for c in cols):
        return t.to_pylist(), None
    return t.drop(list(cols)).to_pylist(), {c: t.column(c).to_pylist() for c in cols}


class WindowAdapter(Adapter):
    """An adapter whose sets are window sets (formats.V3, or formats.T0 for a t0-anchored cut). Subclasses set `reader`
    (a SetReader subclass, or a dict set name -> SetReader subclass)."""
    kind = WINDOW
    reader = SetReader
    ids_dir: Optional[Path] = None   # None: the package's ids/ (tests point it elsewhere)
    t0_sets: Sequence[str] = ()      # sets written with formats.T0, poses only
    sequence_sets: Sequence[str] = ()  # sets of long native-rate sequences (SEQUENCE): prepared by prepare_sequences

    def source_set(self, set_name: str) -> str:
        """The set whose upstream pins (sources.tsv, clips.sha256) a set reads."""
        return set_name

    def set_profile(self, set_name: str, target: float):
        """The set's built-in source profile: its camera constants presented at `target` (focal / width, 0.60)."""
        from ...profile import SourceProfile
        return SourceProfile.for_set(self.source_set(set_name), target)

    def reader_for(self, set_name: str, raw: Path) -> SetReader:
        self.check_set(set_name)
        cls = self.reader[set_name] if isinstance(self.reader, dict) else self.reader
        return cls(self, set_name, Path(raw))

    def ids_path(self, set_name: str) -> Path:
        return ids_file(f"{set_name}.ids.parquet", self.ids_dir)

    def fetch(self, raw: Path, set_name: str, poses_only: bool = False, **opts) -> None:
        self.reader_for(set_name, raw).fetch(poses_only or set_name in self.t0_sets, **opts)

    def check(self, raw: Path, set_name: str, poses_only: bool = False) -> dict:
        """The pins check. A passed check leaves a stamp in RAW/.badas3_verified/; the next check of the same set
        (prepare after verify) reuses it while the pins and every checked file's size and mtime are unchanged."""
        t = time.time()
        stamp = Path(raw) / ".badas3_verified" / f"{self.name}__{set_name}__{'poses' if poses_only else 'all'}.json"
        key = self.pins_key(set_name)
        hit = read_stamp(stamp, key, Path(raw))
        if hit is not None:
            return {**hit, "stamp": str(stamp), "wall_s": round(time.time() - t, 1)}
        v = self.reader_for(set_name, raw).verify(poses_only)
        v.update(scope="poses only (no clip frames)" if poses_only else "all", wall_s=round(time.time() - t, 1),
                 ok=not v["problems"])
        if v["ok"]:
            write_stamp(stamp, key, Path(raw), v)
        return v

    def pins_key(self, set_name: str) -> str:
        """sha256 over the published files that pin this set's upstream: its id list and every sources pin it uses."""
        h = hashlib.sha256()
        for n in sorted({f"{set_name}.ids.parquet", f"{set_name}.sources.tsv", f"{self.source_set(set_name)}.sources.tsv",
                         f"{self.name}.sources.tsv"}):
            p = (self.ids_dir or IDS_DIR) / n
            if p.is_file():
                h.update(n.encode() + sha256_file(p).encode())
        return h.hexdigest()

    def prepare(self, raw: Path, out: Path, set_name: str, poses_only: bool = False, ffmpeg: Optional[str] = None,
                ids: Optional[Path] = None, limit: Optional[int] = None, work: Optional[Path] = None,
                overwrite: bool = False, profile=None) -> PrepareReport:
        """Verify the upstream files, then write OUT/<set>/ for exactly the ids of `ids` (default the published list).
        Stops (SystemExit) when the upstream does not match its pins; nothing is cut then.
        `profile` (a badas3.profile.SourceProfile; the set's built-in one is `set_profile`): each frame is presented
        as it says before the square resize. None, the default, is the plain squash. The report records what was
        applied (`notes.profile`) for every set prepared with clips."""
        if set_name in self.sequence_sets:
            return self.prepare_sequences(raw, out, set_name, ffmpeg=ffmpeg, ids=ids, limit=limit, work=work, overwrite=overwrite)
        import numpy as np
        from .. import formats
        from . import encoder
        t_start = time.time()
        raw, out = Path(raw), Path(out)
        t0_cut = set_name in self.t0_sets
        poses_only = poses_only or t0_cut
        ids = Path(ids) if ids else self.ids_path(set_name)
        rows, ref_pose = read_ids(ids)
        if limit:
            rows = rows[:limit]
            ref_pose = None if ref_pose is None else {k: v[:limit] for k, v in ref_pose.items()}
        set_dir = out / set_name
        rep = PrepareReport(self.name, set_name, expected=len(rows), poses_only=poses_only,
                            ids={"path": str(ids), "sha256": sha256_file(ids), "limit": limit})
        exe = None if poses_only else encoder.ffmpeg_bin(ffmpeg)
        x264 = None if poses_only else encoder.x264_settings(self.source_set(set_name))
        if exe is not None:
            rep.encoder = {"ffmpeg": exe.name, **encoder.encoder_pin(exe), "version": encoder.ffmpeg_version(exe),
                           "x264": {k: v for k, v in x264.items() if k != "sei_expected"}}

        say(f"verify {set_name} against its pins")
        v = self.check(raw, set_name, poses_only)
        rep.verify = {k: v[k] for k in v if k != "touched"}
        rep.sources_touched = v["touched"]
        rep.verified_sources = len(v["touched"])
        if not v["ok"]:
            rep.write(set_dir)
            for p in v["problems"][:20]:
                print(f"   {p}")
            raise SystemExit(f"{set_name}: upstream does not match its pins; nothing cut ({set_dir / 'prepare_report.json'})")

        reader = self.reader_for(set_name, raw)
        if not poses_only:                       # what prepare applies, recorded for every clip set: camera and presentation
            from ...profile import SourceProfile
            profile = profile if profile is not None else SourceProfile(name=set_name)     # none given: the plain squash
            reader.presentation = profile.presenter()
            rep.notes["profile"] = {**profile.to_dict(), "calibration": {}}
            say(f"presentation: {profile.presentation}")
        reader.open(Path(work) if work else out / "_work", clips=not poses_only)
        say(f"prepare {len(rows)} windows of {ids.name}" + (" (poses only, no clips)" if exe is None else f" with {rep.encoder['version']}"))
        writer = formats.WindowWriter(set_dir, clip_style=reader.clip_style, resume=False,
                                      spec=formats.T0 if t0_cut else formats.V3)
        t0_bad, frame_bad, failed, pos_err, quat_err = [], [], [], {}, {}
        for i, row in enumerate(rows):
            try:
                present, future, extra, frame_ids = reader.window(row)
            except (ValueError, KeyError) as e:
                failed.append(f"{row['uuid']}: {type(e).__name__}: {e}")
                continue
            if "clip_frames" in row and list(row["clip_frames"]) != list(extra.get("clip_frames", [])):
                frame_bad.append(row["uuid"])
            if "t0_cam_us" in row and int(row["t0_cam_us"]) != int(extra["t0_cam_us"]):
                t0_bad.append(row["uuid"])
            if ref_pose is not None:
                got = np.concatenate([np.asarray(present), np.asarray(future)])
                ref = np.concatenate([np.asarray(ref_pose["present_pose_ego"][i]), np.asarray(ref_pose["future_pose_ego"][i])])
                key = f"{row['uuid']}:{row['window_idx']}"
                pos_err[key] = (float(np.abs(got[:, :3] - ref[:, :3]).max()), bool(np.array_equal(got, ref)))
                # q and -q are the same rotation
                quat_err[key] = float(np.minimum(np.abs(got[:, 3:] - ref[:, 3:]).max(1), np.abs(got[:, 3:] + ref[:, 3:]).max(1)).max())
            r = writer.add_poses_only(row["uuid"], int(row["window_idx"]), present, future, extra=extra)
            if exe is not None:
                dst = set_dir / r["mp4_path"]
                if overwrite or not dst.exists():
                    try:
                        encoder.encode_clip(reader.frames(frame_ids), dst, exe, x264)
                    except (formats.ShortClipError, RuntimeError) as e:
                        failed.append(f"{row['uuid']}:{row['window_idx']}: clip: {e}")
            if (i + 1) % 25 == 0:
                say(f"  {i + 1}/{len(rows)}")
        writer.flush()

        want = {(r["uuid"], int(r["window_idx"])) for r in rows}
        got = {(r["uuid"], int(r["window_idx"])) for r in writer.rows}
        rep.built = len(writer.rows)
        rep.missing = sorted(f"{u}:{w}" for u, w in want - got)
        rep.tier_a = {"rule": "set of (uuid, window_idx[, t0_cam_us]) and the source frame ids equal the id list's",
                      "id_columns": sorted(rows[0]) if rows else [], "n_shipped": len(want), "n_rebuilt": len(got),
                      "missing": rep.missing, "extra": sorted(f"{u}:{w}" for u, w in got - want),
                      "t0_mismatch": t0_bad, "frame_ids_compared": "clip_frames" in (rows[0] if rows else {}),
                      "frame_ids_mismatch": frame_bad, "failed": failed}
        rep.tier_a["exact"] = not (rep.tier_a["missing"] or rep.tier_a["extra"] or t0_bad or frame_bad or failed)
        if ref_pose is None:
            rep.tier_b = {"status": "not available (commitments deferred)", "n": len(rows) - len(failed),
                          "rule": "the id list carries no reference poses (the published ids do not): tier B is reported, "
                                  "not checked, not failed"}
        else:
            pe = np.asarray([e[0] for e in pos_err.values()]) if pos_err else np.zeros(1)
            qe = np.asarray(list(quat_err.values())) if quat_err else np.zeros(1)
            rep.tier_b = {"rule": "present_pose_ego and future_pose_ego vs the reference: max abs position difference (m) per "
                                  "window, and max abs quaternion component difference up to sign",
                          "pos_max_abs_m": float(pe.max()), "pos_p50_m": float(np.median(pe)),
                          "pos_p99_m": float(np.quantile(pe, 0.99)), "quat_max_abs": float(qe.max()),
                          "worst_window": max(pos_err, key=lambda k: pos_err[k][0]) if pos_err else None,
                          "n_bit_identical": int(sum(e[1] for e in pos_err.values())), "n": len(pos_err)}
        if exe is not None:
            pinned = {}
            try:
                for line in open(ids_file(self.source_set(set_name) + ".clips.sha256", self.ids_dir)):
                    h, p = line.split(None, 1)
                    pinned[p.strip().split("/", 1)[1]] = h
            except NotIncluded:
                pass
            seis, n_equal = {}, 0
            for r in writer.rows:
                p = set_dir / r["mp4_path"]
                if not p.exists():
                    continue
                n_equal += pinned.get(r["mp4_path"]) == sha256_file(p)
                s = encoder.clip_sei(p)
                seis[s] = seis.get(s, 0) + 1
            exp = encoder.sei_options(x264["sei_expected"])
            rep.encoder["sei_written"] = [{"x264_sei": s, "n_clips": n} for s, n in seis.items()]
            rep.encoder["sei_options_equal_shipped"] = all(s and encoder.sei_options(s) == exp for s in seis)
            rep.tier_c_bytes = {"rule": "clip sha256 vs <set>.clips.sha256", "n_sha256_equal": int(n_equal), "n": len(writer.rows)}
        rep.wall_s = round(time.time() - t_start, 1)
        rep.write(set_dir)
        ta = rep.tier_a
        say(f"{set_name}: {ta['n_rebuilt']}/{ta['n_shipped']} windows {'exact' if ta['exact'] else 'DIFFER'}: "
            f"{len(ta['missing'])} missing, {len(failed)} failed, {len(frame_bad)} frame-id and {len(t0_bad)} t0 mismatches"
            + ("" if exe is None else f"; clips {rep.tier_c_bytes['n_sha256_equal']}/{rep.tier_c_bytes['n']} sha256-equal"))
        return rep


    def sequence_rows(self, set_name: str, ids: Path) -> list:
        """The sequences a SEQUENCE set writes: one per id row (an adapter may derive them, e.g. KITTI drives)."""
        return read_ids(ids)[0]

    def prepare_sequences(self, raw: Path, out: Path, set_name: str, ffmpeg: Optional[str] = None, ids: Optional[Path] = None,
                          limit: Optional[int] = None, work: Optional[Path] = None, overwrite: bool = False) -> PrepareReport:
        """A SEQUENCE set: per published id, `reader.sequence(row, set_dir, exe)` writes the native-rate video and its GT
        track beside it (`<id>.mp4` + the GT file the ego-pose readers take, formats.ClipWindows). Verified first, as
        `prepare`; tier A is the set of ids written against the id list."""
        from . import encoder
        t_start = time.time()
        raw, out = Path(raw), Path(out)
        ids = Path(ids) if ids else self.ids_path(set_name)
        rows = self.sequence_rows(set_name, ids)
        rows = rows[:limit] if limit else rows
        set_dir = out / set_name
        rep = PrepareReport(self.name, set_name, expected=len(rows), ids={"path": str(ids), "sha256": sha256_file(ids), "limit": limit})
        exe = encoder.ffmpeg_bin(ffmpeg)
        rep.encoder = {"ffmpeg": exe.name, **encoder.encoder_pin(exe), "version": encoder.ffmpeg_version(exe)}
        say(f"verify {set_name} against its pins")
        v = self.check(raw, set_name, False)
        rep.verify = {k: v[k] for k in v if k != "touched"}
        rep.sources_touched, rep.verified_sources = v["touched"], len(v["touched"])
        if not v["ok"]:
            rep.write(set_dir)
            for p in v["problems"][:20]:
                print(f"   {p}")
            raise SystemExit(f"{set_name}: upstream does not match its pins; nothing written ({set_dir / 'prepare_report.json'})")
        reader = self.reader_for(set_name, raw)
        reader.open(Path(work) if work else out / "_work", clips=True)
        set_dir.mkdir(parents=True, exist_ok=True)
        failed, built = [], []
        for i, row in enumerate(rows):
            try:
                reader.sequence(row, set_dir, exe, overwrite)
                built.append(row["uuid"])
            except (ValueError, KeyError, RuntimeError) as e:
                failed.append(f"{row['uuid']}: {type(e).__name__}: {e}")
            if (i + 1) % 10 == 0:
                say(f"  {i + 1}/{len(rows)}")
        rep.built = len(built)
        rep.missing = sorted(set(r["uuid"] for r in rows) - set(built))
        rep.tier_a = {"rule": "every id of the list written as <id>.mp4 + its GT file", "n_shipped": len(rows), "n_rebuilt": len(built),
                      "missing": rep.missing, "extra": [], "failed": failed, "exact": not rep.missing and not failed}
        rep.tier_b = {"status": "not available (commitments deferred)", "n": len(built)}
        rep.wall_s = round(time.time() - t_start, 1)
        rep.write(set_dir)
        say(f"{set_name}: {len(built)}/{len(rows)} sequences {'exact' if rep.tier_a['exact'] else 'DIFFER'}: {len(failed)} failed")
        return rep
