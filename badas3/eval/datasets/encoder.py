"""The clip encoder of a prepared window set: an explicit ffmpeg binary, the x264 options the published clips record.

`formats.encode_mp4` with the binary and the x264 threading made explicit: the same rawvideo rgb24 pipe, libx264, crf 23,
yuv420p, faststart. The binary is the one given (--ffmpeg or IMAGEIO_FFMPEG_EXE), else imageio-ffmpeg's own (installed by
`pip install -e ".[eval,video]"`), never the one on PATH; the reference
binary is imageio-ffmpeg 0.6.0's static ffmpeg 7.0.2 (benchmarks/future_trajectory/harness/env/python.json
interpreters.recut.ffmpeg.binary, `FFMPEG_PIN` here). The preset, threads and slices come from the x264 SEI of the
published clips of the set (ids/encoder_fingerprint.json). `mp4_fingerprint` reads a clip's encoder tag and SEI in pure
Python, so the answer does not depend on the local ffmpeg build.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Optional

from .base import IDS_DIR

# the reference binary (Linux x86_64): a different one stops a clip build there; elsewhere its sha256 is only recorded
FFMPEG_PIN = {"target": "x86_64-unknown-linux-gnu", "version": "ffmpeg version 7.0.2-static",
              "sha256": "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"}
FINGERPRINT = IDS_DIR / "encoder_fingerprint.json"
# x264 preset by the option values the SEI records (the SEI does not name the preset)
PRESETS = {"fast": {"ref": "2", "subme": "6", "trellis": "1", "rc_lookahead": "30", "mixed_ref": "1"},
           "veryfast": {"ref": "1", "subme": "2", "trellis": "0", "rc_lookahead": "10", "mixed_ref": "0"}}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def bundled_ffmpeg() -> Optional[str]:
    """The static ffmpeg imageio-ffmpeg ships in this interpreter (the pinned binary with imageio-ffmpeg 0.6.0), or None."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def ffmpeg_bin(exe: Optional[str] = None) -> Path:
    """The encoder: `exe`, else IMAGEIO_FFMPEG_EXE, else imageio-ffmpeg's binary; an absolute path to an executable.
    PATH is never searched."""
    exe = exe or os.environ.get("IMAGEIO_FFMPEG_EXE") or bundled_ffmpeg()
    if not exe:
        raise SystemExit("no encoder: install imageio-ffmpeg (pip install -e \".[eval,video]\"), pass --ffmpeg or set "
                         "IMAGEIO_FFMPEG_EXE (the PATH ffmpeg is never used)")
    p = Path(exe)
    if not p.is_absolute() or not os.access(p, os.X_OK):
        raise SystemExit(f"--ffmpeg / IMAGEIO_FFMPEG_EXE must be an absolute path to an executable, got {exe!r}")
    return p


def encoder_pin(exe: Path) -> dict:
    """The binary's sha256 against FFMPEG_PIN. On Linux x86_64 a different binary stops the build."""
    got = sha256_file(exe)
    pinned_here = platform.system() == "Linux" and platform.machine() == "x86_64"
    if pinned_here and got != FFMPEG_PIN["sha256"]:
        raise SystemExit(f"{exe} has sha256 {got}, not the pinned {FFMPEG_PIN['sha256']} ({FFMPEG_PIN['version']}, the static "
                         f"ffmpeg of imageio-ffmpeg 0.6.0; harness/env/recut-venv.lock)")
    return {"sha256": got, "pin_sha256": FFMPEG_PIN["sha256"], "pin_target": FFMPEG_PIN["target"],
            "pinned": pinned_here, "matches_pin": got == FFMPEG_PIN["sha256"]}


def ffmpeg_version(exe: Path) -> str:
    out = subprocess.run([str(exe), "-hide_banner", "-version"], capture_output=True, text=True).stdout
    return out.splitlines()[0] if out else ""


def sei_options(sei: str) -> dict:
    return dict(kv.split("=", 1) for kv in sei.split(" - options: ", 1)[1].split() if "=" in kv)


def x264_settings(set_name: str, fingerprint: Path = FINGERPRINT) -> dict:
    """The preset, threads and slices the published clips of a set were encoded with, from their SEI."""
    entries = json.load(open(fingerprint))["sets"][set_name]["distinct"]
    picked = set()
    for e in entries:
        o = sei_options(e["x264_sei"])
        preset = [n for n, want in PRESETS.items() if all(o.get(k) == v for k, v in want.items())]
        if len(preset) != 1:
            raise ValueError(f"{set_name}: the SEI options match no known x264 preset: {e['x264_sei']}")
        picked.add((preset[0], o["threads"], o["sliced_threads"], o.get("slices")))
    if len(picked) != 1:
        raise ValueError(f"{set_name}: the published clips record more than one option set: {sorted(picked)}")
    preset, threads, sliced, slices = picked.pop()
    return {"preset": preset, "threads": int(threads), "sliced_threads": int(sliced),
            "slices": int(slices) if slices else None, "crf": 23, "sei_expected": entries[0]["x264_sei"]}


def x264_args(x264: dict) -> list:
    params = f"threads={x264['threads']}:sliced-threads={x264['sliced_threads']}"
    if x264["slices"]:
        params += f":slices={x264['slices']}"
    return ["-c:v", "libx264", "-preset", x264["preset"], "-crf", str(x264["crf"]), "-threads", str(x264["threads"]),
            "-x264-params", params]


def encode_clip(frames_bgr, dst: Path, exe: Path, x264: dict, size: int = 256, fps: float = 8.0) -> None:
    """16 BGR frames, already squashed to size x size, -> dst (written atomically)."""
    import cv2
    import numpy as np
    raw = np.stack([cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_BGR2RGB) for f in frames_bgr])
    if raw.shape[1] != size or raw.shape[2] != size:
        raise ValueError(f"frames must be {size}x{size}, got {raw.shape[1:3]}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.mp4")
    proc = subprocess.run(
        [str(exe), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{size}x{size}", "-r", str(fps), "-i", "-", *x264_args(x264),
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
        input=raw.tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg: {proc.stderr.decode(errors='replace')[-300:]}")
    os.replace(tmp, dst)


def decode_rgb(exe: Path, path: Path, size: int = 256):
    import numpy as np
    out = subprocess.run([str(exe), "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, size, size, 3)


# ============================================================================ pure-Python mp4 parse
CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"ilst"}


def boxes(b, off=0, end=None):
    end = len(b) if end is None else end
    while off + 8 <= end:
        size, typ = int.from_bytes(b[off:off + 4], "big"), b[off + 4:off + 8]
        hdr = 8
        if size == 1: size, hdr = int.from_bytes(b[off + 8:off + 16], "big"), 16
        elif size == 0: size = end - off
        if size < hdr: return
        yield typ, off + hdr, off + size
        off += size


def walk(b, off=0, end=None, path=()):
    for typ, s, e in boxes(b, off, end):
        p = path + (typ,)
        yield p, s, e
        if typ in CONTAINERS: yield from walk(b, s, e, p)
        elif typ == b"meta": yield from walk(b, s + 4, e, p)  # full box: 4 bytes version/flags
        elif typ == b"\xa9too": yield from walk(b, s, e, p)


def unescape(b):  # drop H.264 emulation-prevention bytes (00 00 03 -> 00 00)
    out, z = bytearray(), 0
    for x in b:
        if z >= 2 and x == 3: z = 0; continue
        out.append(x); z = z + 1 if x == 0 else 0
    return bytes(out)


def sei_user_data(nal):
    """Yield the unregistered user-data payloads (type 5) of one SEI NAL, minus the 16-byte UUID."""
    p, i = unescape(nal[1:]), 0
    while i < len(p) and p[i] != 0x80:
        t = 0
        while p[i] == 0xFF: t += 255; i += 1
        t += p[i]; i += 1
        n = 0
        while p[i] == 0xFF: n += 255; i += 1
        n += p[i]; i += 1
        if t == 5: yield p[i + 16:i + n]
        i += n


def mp4_fingerprint(b):
    """{encoder_tag, codec, x264_sei} of an mp4's bytes."""
    enc, codec, sizes, chunk0, nal_len = None, None, None, None, 4
    for path, s, e in walk(b):
        if path[-2:] == (b"\xa9too", b"data"): enc = b[s + 8:e].decode("utf-8", "replace")
        elif path[-1] == b"stsd" and codec is None:
            entry = s + 8  # version/flags, entry count
            codec = b[entry + 4:entry + 8].decode("ascii", "replace")
            for typ, cs, ce in boxes(b, entry + 8 + 78, entry + int.from_bytes(b[entry:entry + 4], "big")):
                if typ == b"avcC": nal_len = (b[cs + 4] & 3) + 1
        elif path[-1] == b"stsz" and sizes is None:
            fixed, n = int.from_bytes(b[s + 4:s + 8], "big"), int.from_bytes(b[s + 8:s + 12], "big")
            sizes = [fixed] if fixed else [int.from_bytes(b[s + 12:s + 16], "big")] if n else []
        elif path[-1] in (b"stco", b"co64") and chunk0 is None:
            w = 4 if path[-1] == b"stco" else 8
            chunk0 = int.from_bytes(b[s + 8:s + 8 + w], "big")
    sei = []
    if codec == "avc1" and sizes and chunk0 is not None:
        o, end = chunk0, chunk0 + sizes[0]
        while o + nal_len <= end:
            n = int.from_bytes(b[o:o + nal_len], "big"); nal = b[o + nal_len:o + nal_len + n]; o += nal_len + n
            if nal and nal[0] & 0x1F == 6: sei += [u.rstrip(b"\0").decode("utf-8", "replace") for u in sei_user_data(nal)]
    x264 = [u for u in sei if u.startswith("x264")]
    return {"encoder_tag": enc, "codec": codec, "x264_sei": x264[0] if x264 else None}


def clip_sei(path: Path) -> Optional[str]:
    return mp4_fingerprint(Path(path).read_bytes())["x264_sei"]
