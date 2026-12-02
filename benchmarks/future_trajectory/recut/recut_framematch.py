#!/usr/bin/env python3
"""Operator only (reads the shipped clips of the private mirror). Which upstream frame does each shipped PhysicalAI clip frame come from? The tier-C gate of gold-eval-644 (#119, H6).

    python benchmarks/future_trajectory/recut/recut_framematch.py --shipped <root>/eval/v3/gold-eval-644/clips --upstream <dir> \\
        --sources benchmarks/future_trajectory/recut/gold-eval-644.sources.tsv --ffmpeg <pinned ffmpeg> --report out.json

For every shipped clip `<uuid>_w<NN>.mp4`, decode its 16 frames with --ffmpeg and compare each with the decoded upstream
camera frames within +-15 frames of the frame recut.py picks (nearest camera timestamp to t_cam0 + w + k/8 s, a tie to the
later frame), after the builder's INTER_AREA resize to 256x256. The frame with the highest PSNR is the best match. The report
holds, per clip, the pick, the best match, its offset in frames and in ms against the wanted time, the best PSNR, and a static
flag; and a `summary` with the offset histogram, the |offset| in ms and the best-match PSNR distribution.

A clip is static when 8 or more of its 16 frames match 4 or more source frames within 0.5 dB of the best (a scene that barely
moves); it is left out of the offset counts, since its offset is not determined.

--upstream holds the repo paths of --sources as `recut.py fetch` leaves them: clip_index.parquet and
camera/camera_front_wide_120fov/camera_front_wide_120fov.chunk_<N>.zip. Each camera mp4 is extracted to --work, read, and
deleted. Needs numpy, pandas, pyarrow and opencv-python-headless (harness/env/recut-venv.lock); no GPU, no network.
benchmarks/future_trajectory/recut/measured/gold-eval-644.framediag.json is this tool's summary on the full set.
recut_check.py reads the report with --framematch and gates it for sets whose golden.json recut.tier_c.mode is best_match.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CAM = "camera_front_wide_120fov"
FRAMES, RATE_HZ, SIZE, WINDOW = 16, 8, 256, 15
STATIC_MATCHES, STATIC_DB, STATIC_FRAMES = 4, 0.5, 8


def decode_shipped(exe: str, path: Path) -> np.ndarray:
    out = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, SIZE, SIZE, 3).astype(np.float32)


def psnr_vs_all(a: np.ndarray, src: np.ndarray) -> np.ndarray:
    mse = ((src - a) ** 2).reshape(len(src), -1).mean(1)
    return 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-9))


def wanted_pick(ts: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """recut.py's pick: the camera frame nearest t_cam0 + w + k/8 s, a tie to the later one."""
    want = int(ts[0]) + w * 1_000_000 + np.round(np.arange(FRAMES) * 1e6 / RATE_HZ).astype(np.int64)
    j = np.clip(np.searchsorted(ts, want), 1, len(ts) - 1)
    return want, np.where(want - ts[j - 1] < ts[j] - want, j - 1, j)


def one(job: tuple) -> dict:
    import cv2
    import pandas as pd
    clip, shipped, upstream, work, exe, chunk = job
    try:
        uuid, w = clip.rsplit("_w", 1)
        w = int(w.split(".")[0])
        z = zipfile.ZipFile(upstream / "camera" / CAM / f"{CAM}.chunk_{chunk}.zip")
        mp4 = work / f"{uuid}.mp4"
        mp4.write_bytes(z.read(f"{uuid}.{CAM}.mp4"))
        ts = pd.read_parquet(io.BytesIO(z.read(f"{uuid}.{CAM}.timestamps.parquet")))["timestamp"].to_numpy(np.int64)
        want, ours = wanted_pick(ts, w)
        lo, hi = max(int(ours[0]) - WINDOW, 0), int(ours[-1]) + WINDOW + 1
        cap = cv2.VideoCapture(str(mp4))
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        src = []
        for _ in range(lo, hi):
            ok, f = cap.read()
            if not ok:
                break
            src.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA))
        cap.release()
        mp4.unlink()
        src = np.stack(src).astype(np.float32)
        ship = decode_shipped(exe, shipped / clip)
        best, bp, static = [], [], []
        for i in range(FRAMES):
            p = psnr_vs_all(ship[i], src)
            k = int(p.argmax())
            best.append(lo + k)
            bp.append(float(p[k]))
            static.append(bool((p >= p[k] - STATIC_DB).sum() >= STATIC_MATCHES))
        off = [int(b - o) for b, o in zip(best, ours)]
        ms = [(int(ts[b]) - int(want[i])) / 1000 if b < len(ts) else None for i, b in enumerate(best)]
        return {"clip": clip, "n_ts": int(len(ts)), "pick": [int(x) for x in ours], "best": best, "off_frames": off, "off_ms": ms,
                "best_psnr": bp, "static": static, "static_clip": sum(static) >= STATIC_FRAMES}
    except Exception as e:  # a clip that cannot be read is an error row, and the gate counts it
        return {"clip": clip, "error": repr(e)[:200]}


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    ns = [r for r in ok if not r["static_clip"]]
    hist = Counter(x for r in ns for x in r["off_frames"])
    seg = [(r["off_frames"][:8], r["off_frames"][8:]) for r in ns]
    const = [s[0] for t in seg for s in (t[0], t[1]) if len(set(s)) == 1]
    ms = np.array([abs(x) for r in ns for x in r["off_ms"] if x is not None] or [0.0])
    bp = np.array([min(r["best_psnr"]) for r in ns] or [0.0])
    worst = sorted(ns, key=lambda r: min(r["best_psnr"]))[:5]
    return {"clips": len(rows), "errors": len(rows) - len(ok), "non_static_clips": len(ns),
            "static_rule": f"a clip is static when {STATIC_FRAMES}+ of its {FRAMES} shipped frames match {STATIC_MATCHES}+ source frames within {STATIC_DB} dB; excluded from the offset counts",
            "offset_frames_histogram": {str(k): v for k, v in sorted(hist.items())},
            "offset_constant_per_1s_segment": {"segments": 2 * len(ns), "constant": len(const),
                                               "values_when_constant": {str(k): v for k, v in sorted(Counter(const).items())}},
            "clips_one_offset_all_16_frames": sum(len(set(r["off_frames"])) == 1 for r in ns),
            "abs_offset_ms": {"max": float(ms.max()), "p99": float(np.quantile(ms, .99)), "p90": float(np.quantile(ms, .9))},
            "per_clip_min_best_match_psnr_db": {"min": float(bp.min()), "p5": float(np.quantile(bp, .05)), "p50": float(np.median(bp))},
            "worst_clips": [{"clip": r["clip"], "min_best_psnr": round(min(r["best_psnr"]), 1), "off_frames": r["off_frames"]} for r in worst]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shipped", type=Path, required=True, help="the shipped <root>/eval/v3/<set>/clips")
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--sources", type=Path, required=True, help="<set>.sources.tsv")
    ap.add_argument("--ffmpeg", default=os.environ.get("IMAGEIO_FFMPEG_EXE"), help="the pinned binary (default $IMAGEIO_FFMPEG_EXE)")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--work", type=Path, help="scratch for extracted camera mp4s (default: <report>.work)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, help="first N clips only (smoke runs)")
    a = ap.parse_args()
    if not a.ffmpeg:
        ap.error("--ffmpeg or IMAGEIO_FFMPEG_EXE is required; the ffmpeg on PATH is never used")
    import pandas as pd
    src = list(csv.DictReader(open(a.sources), delimiter="\t"))
    missing = [r["path"] for r in src if r["kind"] in ("camera", "clip_index") and not (
        (a.upstream / r["path"]).is_file() and (a.upstream / r["path"]).stat().st_size == int(r["bytes"]))]
    if missing:
        print(f"upstream files missing or of the wrong size under {a.upstream}: {missing[:3]} ({len(missing)})", file=sys.stderr)
        return 1
    ci = pd.read_parquet(a.upstream / "clip_index.parquet")
    work = a.work or a.report.with_suffix(".work")
    work.mkdir(parents=True, exist_ok=True)
    clips = sorted(p.name for p in a.shipped.glob("*.mp4"))[:a.limit]
    jobs = [(c, a.shipped, a.upstream, work, a.ffmpeg, int(str(ci.loc[c.rsplit("_w", 1)[0]]["chunk"]).split("_")[-1])) for c in clips]
    t0, rows = time.time(), []
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    s = summarise(rows)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps({"set": src[0]["set"], "revision": src[0]["revision"], "shipped": str(a.shipped),
                                    "ffmpeg": Path(a.ffmpeg).name, "wall_s": round(time.time() - t0, 1),
                                    "summary": s, "clips": rows}, indent=1) + "\n")
    try:
        work.rmdir()
    except OSError:
        pass
    print(f"{s['clips']} clips, {s['errors']} errors, {s['non_static_clips']} non-static; |offset| max {s['abs_offset_ms']['max']:.1f} ms; "
          f"best-match PSNR min {s['per_clip_min_best_match_psnr_db']['min']:.1f} / p50 {s['per_clip_min_best_match_psnr_db']['p50']:.1f} dB\nreport: {a.report}")
    return 1 if s["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
