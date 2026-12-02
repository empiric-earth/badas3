#!/usr/bin/env python3
"""Operator only (reads the shipped clips of the private mirror). Measure what one generation of the pinned x264 costs on the shipped v3 clips.

    export IMAGEIO_FFMPEG_EXE=$(venv-recut/bin/python -c "import imageio_ffmpeg as i; print(i.get_ffmpeg_exe())")
    # operator only: the shipped tars of the private mirror (data/v3/<set>.tar), fetched by hand
    venv-recut/bin/python benchmarks/future_trajectory/recut/recut_fidelity.py bench/_hf/<operator-repo>/data/v3 [--cross /usr/bin/ffmpeg]

The shipped clips came from four encoder builds (badas3/eval/datasets/ids/encoder_fingerprint.json), so a re-cut can't be byte-identical
and tier C needs a stated rule. This script measures what that rule has to absorb, without the upstream sources.
For every clip (or the first --n per (set, encoder) group, by tar path) it decodes the shipped clip to rgb24 with the
pinned ffmpeg, then:

- re-encodes those frames the way badas3.eval.formats.encode_mp4 does (rawvideo rgb24 at 8 fps -> libx264 crf 23,
  yuv420p, +faststart), with the group's preset, thread count and slice layout read from its x264 SEI, and decodes
  again: `reencode`, one more generation of x264;
- encodes them losslessly in the same pixel format (libx264 qp 0, yuv420p) and decodes again: `lossless`, the cost
  of the rgb24 -> yuv420p -> rgb24 round trip alone;
- with --cross, encodes the same frames with a second ffmpeg build at the same settings and compares its decode with
  the pinned build's: `cross_build`, what the x264 build alone changes.

Each is compared per frame with the shipped clip's decode (cross_build: with the pinned re-encode): PSNR over all
three channels and the max abs pixel difference. The SEI options string of every re-encode is compared with the
group's, version header excluded. Writes benchmarks/future_trajectory/recut/encoder_fidelity.json. Binaries come from
--ffmpeg (default IMAGEIO_FFMPEG_EXE) and --cross as absolute paths, never from PATH. Needs numpy.
"""
import argparse, hashlib, json, os, subprocess, sys, tarfile, tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recut_fingerprints import OUT, SETS, mp4_fingerprint  # noqa: E402

FPS, SIZE = 8.0, 256  # badas3.eval.formats CLIP_FPS, IMAGE_SIZE


def x264_options(sei):
    return dict(kv.split("=", 1) for kv in sei.split(" - options: ", 1)[1].split())


def settings(sei):
    """The preset, threads and slice layout of a shipped SEI, as libx264 arguments."""
    o = x264_options(sei)
    preset = {("6", "2"): "fast", ("2", "1"): "veryfast"}[(o["subme"], o["ref"])]
    s = {"preset": preset, "crf": 23, "threads": int(o["threads"])}
    if o["sliced_threads"] == "1": s["x264_params"] = f"sliced-threads=1:slices={o['slices']}"
    return s


def ffmpeg(exe, args, data=None):
    p = subprocess.run([exe, "-nostdin", "-hide_banner", "-loglevel", "error", *args], input=data, capture_output=True)
    if p.returncode: raise RuntimeError(p.stderr.decode(errors="replace")[-400:])
    return p.stdout


def decode(exe, path):
    raw = ffmpeg(exe, ["-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, SIZE, SIZE, 3)


def encode(exe, frames, path, enc):
    """badas3.eval.formats.encode_mp4's command, with the encoder arguments `enc`."""
    ffmpeg(exe, ["-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}", "-r", str(FPS), "-i", "-",
                 "-c:v", "libx264", *enc, "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], frames.tobytes())


def compare(a, b):
    if a.shape != b.shape: raise RuntimeError(f"frame shapes differ: {a.shape} vs {b.shape}")
    d = a.astype(np.int16) - b.astype(np.int16)
    mse = (d.astype(np.float64) ** 2).reshape(len(d), -1).mean(1)
    psnr = [float("inf") if m == 0 else 10 * np.log10(255 ** 2 / m) for m in mse]
    return psnr, [int(x) for x in np.abs(d).reshape(len(d), -1).max(1)]


def summary(psnr, maxabs):
    finite = sorted(p for p in psnr if p != float("inf"))
    q = lambda f: round(float(np.percentile(finite, f)), 2) if finite else None
    return {"frames": len(psnr), "frames_identical": len(psnr) - len(finite), "psnr_db_min": q(0), "psnr_db_p01": q(1),
            "psnr_db_p05": q(5), "psnr_db_median": q(50), "max_abs_diff": max(maxabs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="directory holding <set>.tar (data/v3 of the HF repo)")
    ap.add_argument("--ffmpeg", default=os.environ.get("IMAGEIO_FFMPEG_EXE"), help="ffmpeg binary (default: $IMAGEIO_FFMPEG_EXE)")
    ap.add_argument("--cross", help="a second ffmpeg binary: also encode with it and compare the two builds' decodes")
    ap.add_argument("--n", type=int, default=0, help="clips per (set, encoder) group, first by tar path; 0 for all")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "encoder_fidelity.json"))
    a = ap.parse_args()
    for exe in filter(None, (a.ffmpeg, a.cross)):
        if not os.path.isabs(exe): sys.exit(f"{exe}: pass ffmpeg binaries as absolute paths; PATH is not searched")
    if not a.ffmpeg: sys.exit("pass --ffmpeg or IMAGEIO_FFMPEG_EXE")
    binary = lambda exe: {"version": ffmpeg(exe, ["-version"]).decode().splitlines()[0],
                          "sha256": hashlib.sha256(open(exe, "rb").read()).hexdigest()}
    kinds = ["reencode", "lossless"] + (["cross_build"] if a.cross else [])
    groups = []
    with tempfile.TemporaryDirectory() as tmp:
        for s in SETS:
            picked = {}
            with tarfile.open(os.path.join(a.data, f"{s}.tar")) as t:
                members = sorted((m for m in t if m.isfile() and m.name.endswith(".mp4")), key=lambda m: m.name)
                for m in members:
                    b = t.extractfile(m).read()
                    fp = mp4_fingerprint(b)
                    clips = picked.setdefault((fp["encoder_tag"], fp["x264_sei"]), [])
                    if a.n == 0 or len(clips) < a.n: clips.append((m.name, b))
            for (tag, sei), clips in picked.items():
                st = settings(sei)
                enc = ["-preset", st["preset"], "-crf", str(st["crf"]), "-threads", str(st["threads"])]
                if "x264_params" in st: enc += ["-x264-params", st["x264_params"]]
                agg, worst, options_match = {k: ([], []) for k in kinds}, [], True
                for name, b in clips:
                    src, out = os.path.join(tmp, "src.mp4"), os.path.join(tmp, "out.mp4")
                    open(src, "wb").write(b)
                    ref = decode(a.ffmpeg, src)
                    dec = {}
                    for kind in kinds:
                        exe, args = {"reencode": (a.ffmpeg, enc), "lossless": (a.ffmpeg, ["-preset", st["preset"], "-qp", "0"]),
                                     "cross_build": (a.cross, enc)}[kind]
                        encode(exe, ref, out, args)
                        dec[kind] = decode(a.ffmpeg, out)
                        psnr, maxabs = compare(dec[kind], dec["reencode"] if kind == "cross_build" else ref)
                        agg[kind][0].extend(psnr); agg[kind][1].extend(maxabs)
                        if kind == "reencode":
                            worst.append((round(min(psnr), 2), name))
                            options_match &= x264_options(mp4_fingerprint(open(out, "rb").read())["x264_sei"]) == x264_options(sei)
                g = {"set": s, "encoder_tag": tag, "x264": sei.split(" - H.264")[0], "n_clips": len(clips), "settings": st,
                     "options_match": options_match, **{k: summary(*agg[k]) for k in kinds},
                     "lowest_reencode_clips": [{"clip": n, "psnr_db_min": p} for p, n in sorted(worst)[:3]]}
                groups.append(g)
                print(f"{s:18} {tag:14} {g['x264'][6:30]:24} n={g['n_clips']} options_match {options_match} | " + " | ".join(
                    f"{k} psnr min/p01/med {g[k]['psnr_db_min']}/{g[k]['psnr_db_p01']}/{g[k]['psnr_db_median']} "
                    f"maxabs {g[k]['max_abs_diff']} identical {g[k]['frames_identical']}/{g[k]['frames']}" for k in kinds))
    doc = {"hf_tag": json.load(open(os.path.join(OUT, "encoder_fingerprint.json")))["hf_tag"], "ffmpeg": binary(a.ffmpeg),
           **({"cross_ffmpeg": binary(a.cross)} if a.cross else {}), "clip": {"fps": FPS, "size": SIZE}, "groups": groups}
    open(a.out, "w").write(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
