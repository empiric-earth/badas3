"""DoTA, Detection of Traffic Anomaly (Yao, Wang, Xu, Pu, Wang, Atkins and Crandall, TPAMI 2022): the `dota_test` set.

367 clips: 327 positives in which the recording vehicle is involved (Nexar's ego-centric consensus re-annotation;
event time = consensus time of collision) and 40 synthetic negatives built as for DADA-2000 (positives whose
consensus alert time is later than 4.5 s contribute their windows ending at or before 4.0 s as `<id>_synth_neg`).

Official source: https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly. DoTA is released as 10 fps JPEG frames
per clip (the repository's download instructions; the clips are cut from public YouTube videos listed in
`DoTA_urls.txt`), with per-clip annotation JSONs. RAW is the release root:

    RAW/frames/<clip>/images/000000.jpg ...          (10 fps, 1280x720)

The published DoTA cells were scored on one 10 fps MPEG-4 encoding of these frames. The recipe, recovered from the
encoded files (MPEG-4 Part 2 Simple Profile, `mp4v` tag, GOP 12, no B-frames, time base 1/10240, Lavc59.37.100 /
Lavf59.27.100), is OpenCV's `cv2.VideoWriter(path, fourcc("mp4v"), 10.0, (w, h))` fed the `cv2.imread` BGR frames in
name order, with the FFmpeg 5.1 that the `opencv-python-headless==4.10.0.84` wheel bundles (`ENCODER_PIN`). A clean
install of that wheel re-encodes a decoded reference clip to the same bytes as the OpenCV build that made the
references (and as the 4.11.0.86 wheel, same FFmpeg), independent of the thread count.

`prepare` checks every clip's frame count against `ids/risk/dota_test.frames.tsv` (num_frames of the official
annotation, plus the clip's span in its YouTube video). With an encoder interpreter (`encoder_python`, or the
BADAS3_DOTA_ENCODER_PYTHON environment variable: a Python with exactly that wheel, nothing else needed) it encodes
each frame folder with the recipe into OUT/dota_test/encoded/videos/<clip>.mp4 and reports how many encodings are
byte-identical to the published reference pins (`ids/risk/dota_test.reference_mp4.tsv`); without one the clip set
points at the frame folders and the risk task reads the JPEGs directly (not the published path). A user who already
holds the reference encoding (RAW/videos/<clip>.mp4, no RAW/frames) is verified against the same pins.

    python -m venv ENC && ENC/bin/pip install opencv-python-headless==4.10.0.84
    python -m badas3.eval.tasks.risk prepare --set dota_sliding --raw RAW --data DATA --encoder-python ENC/bin/python
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path
from typing import Optional

from .base import CLIP, PrepareReport, ids_file
from .risk_clips import LabelledClipAdapter, read_labels, sha256_file, verify_files, write_clip_set

FRAME_EXT = (".jpg", ".jpeg", ".png")
FPS = 10.0
ENCODER_ENV = "BADAS3_DOTA_ENCODER_PYTHON"
# the wheel whose bundled FFmpeg produced the reference encoding; the library hashes are those of the manylinux x86_64 wheel
ENCODER_PIN = {"wheel": "opencv-python-headless==4.10.0.84", "cv2": "4.10.0", "avcodec": "59.37.100", "avformat": "59.27.100",
               "libavcodec_sha256": "82a8362a2fba0bb6d6b8f565c472f2ae30fafa0f6836c7701a0ea4641dad0616",
               "libavformat_sha256": "fc0dacc9de38f9e2527f89e71267d7df7ec4f574f95acb44f0839bd9b7ecf068"}

# Run by the encoder interpreter with -I (isolated, standard library + cv2 only). stdin: {"fps", "jobs": [[frame_dir, mp4]]}.
# stdout: one JSON line with the cv2 / FFmpeg versions, then one line per encoded clip.
ENCODE_SCRIPT = r"""
import json, os, re, sys
import cv2
spec = json.load(sys.stdin)
b = cv2.getBuildInformation()
v = dict(re.findall(r"(avcodec|avformat):\s+YES \(([^)]+)\)", b))
print(json.dumps({"cv2": cv2.__version__, "avcodec": v.get("avcodec"), "avformat": v.get("avformat")}), flush=True)
EXT = (".jpg", ".jpeg", ".png")
for src, dst in spec["jobs"]:
    files = sorted(f for f in os.listdir(src) if os.path.splitext(f)[1].lower() in EXT)
    first = cv2.imread(os.path.join(src, files[0]), cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), spec["fps"], (w, h))
    for f in files:
        vw.write(cv2.imread(os.path.join(src, f), cv2.IMREAD_COLOR))
    vw.release()
    os.replace(tmp, dst)
    print(json.dumps({"dst": dst, "frames": len(files)}), flush=True)
"""


def read_frame_pins(set_name: str) -> dict:
    with open(ids_file(f"risk/{set_name}.frames.tsv"), newline="") as f:
        return {r["path"]: int(r["n_frames"]) for r in csv.DictReader(f, delimiter="\t")}


def read_reference_pins(set_name: str) -> dict:
    with open(ids_file(f"risk/{set_name}.reference_mp4.tsv"), newline="") as f:
        return {r["path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f, delimiter="\t")}


def list_frames(folder: Path) -> list:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in FRAME_EXT)


def encode_frame_folders(jobs, encoder_python: str, fps: float = FPS) -> dict:
    """Encode [(frame_dir, mp4)] with the pinned recipe in `encoder_python`; returns the interpreter's version line.
    Raises when its cv2 / FFmpeg is not the pinned one (the bytes would differ)."""
    p = subprocess.run([encoder_python, "-I", "-c", ENCODE_SCRIPT], input=json.dumps({"fps": fps, "jobs": [[str(a), str(b)] for a, b in jobs]}),
                       capture_output=True, text=True)
    lines = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]
    if p.returncode != 0 or not lines:
        raise RuntimeError(f"encoder {encoder_python} failed: {p.stderr.strip()[-400:]}")
    ver = lines[0]
    want = {k: ENCODER_PIN[k] for k in ("cv2", "avcodec", "avformat")}
    if ver != want:
        raise SystemExit(f"encoder {encoder_python}: {ver}, the reference encoding needs {want} ({ENCODER_PIN['wheel']})")
    if len(lines) - 1 != len(jobs):
        raise RuntimeError(f"encoder {encoder_python}: {len(lines) - 1} of {len(jobs)} clips encoded: {p.stderr.strip()[-400:]}")
    return ver


class DoTA(LabelledClipAdapter):
    name = "dota"
    sets = ("dota_test",)
    kind = CLIP
    source = "https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly"
    access = "the authors' DoTA frames release (manual download per the repository's instructions)"
    licence = "academic research use (the authors' terms)"
    layout = "frames/<clip>/images/*.jpg (or the published 10 fps encodings as videos/<clip>.mp4)"
    download = "https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly (DoTA frames and annotations)"

    def __init__(self, encoder_python: Optional[str] = None):
        self.encoder_python = encoder_python or os.environ.get(ENCODER_ENV) or None

    @staticmethod
    def _mp4(upstream: str) -> str:
        return f"videos/{upstream.split('/')[1]}.mp4"

    def source_kind(self, raw: Path) -> str:
        """"frames" (official layout) when RAW/frames exists, else "reference_mp4"."""
        return "frames" if (Path(raw) / "frames").is_dir() else "reference_mp4"

    def verify(self, raw: Path, set_name: str = "dota_test", poses_only: bool = False) -> int:
        self.check_set(set_name)
        raw = Path(raw)
        ups = sorted({r["upstream"] for r in read_labels(set_name) if not r["synth_source"]})
        if self.source_kind(raw) == "reference_mp4":
            return verify_files(raw, read_reference_pins(set_name), {self._mp4(u) for u in ups})
        pins = read_frame_pins(set_name)
        for u in ups:
            d = raw / u
            if not d.is_dir():
                raise FileNotFoundError(f"{d}: missing frame folder")
            n = len(list_frames(d))
            if n != pins[u]:
                raise ValueError(f"{d}: {n} frames, the official annotation says {pins[u]}")
        return len(ups)

    def prepare(self, raw: Path, out: Path, set_name: str = "dota_test", poses_only: bool = False) -> PrepareReport:
        self.check_set(set_name)
        raw, out = Path(raw), Path(out)
        rows = read_labels(set_name)
        kind = self.source_kind(raw)
        rep = PrepareReport(self.name, set_name, expected=len(rows))
        rep.verified_sources = self.verify(raw, set_name)
        notes = {}
        src_root = raw
        if kind == "reference_mp4":
            rows = [{**r, "upstream": self._mp4(r["upstream"])} for r in rows]
        elif self.encoder_python:
            enc = out / set_name / "encoded"
            ups = sorted({r["upstream"] for r in rows if not r["synth_source"]})
            todo = [(raw / u, enc / self._mp4(u)) for u in ups if not (enc / self._mp4(u)).exists()]
            ver = encode_frame_folders(todo, self.encoder_python) if todo else None
            pins = read_reference_pins(set_name)
            same = sum(sha256_file(enc / self._mp4(u)) == pins[self._mp4(u)][1] for u in ups)
            rows = [{**r, "upstream": self._mp4(r["upstream"])} for r in rows]
            src_root = enc
            kind = "frames_encoded"
            notes = {"encoder": ver or "reused", "encoder_pin": ENCODER_PIN, "byte_identical_to_reference": same,
                     "encoded": len(ups)}
        write_clip_set(out / set_name, src_root, rows)
        rep.built = len(rows)
        rep.notes = {"source": kind, "frame_rate": FPS, "positives": sum(r["target"] for r in rows),
                     "synthetic_negatives": sum(1 for r in rows if r["synth_source"]),
                     "labels": f"ids/risk/{set_name}.labels.csv", **notes}
        rep.write(out / set_name)
        return rep
