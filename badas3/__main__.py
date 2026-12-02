"""python -m badas3 run: the model on a video, a folder or list of videos, a camera or a stream.

    python -m badas3 run drive.mp4                                   # -> drive.badas3.jsonl + drive.badas3.trail.csv
    python -m badas3 run drive.mp4 --overlay drive_overlay.mp4       # + the overlay video
    python -m badas3 run clips/ --out results/                       # one results file per video
    python -m badas3 run rtsp://camera/stream --stream               # causal, one tick per 8 Hz frame (StreamingSession)

Per window (one per model frame once 16 are in, 8 Hz): risk (raw and smoothed with the production RiskSmoother),
the alert level on the smoothed risk, speed, the model's top trajectory and the 6 ranked futures with their
probabilities, the recovered past ego path; per video the assembled long trajectory (<stem>.badas3.trail.csv). The frame
pipeline, the two preprocessing modes and the engines: badas3/pipeline.py and docs/INFERENCE.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _speed_fn(arg):
    """--sensor-speed: a CSV of t,speed_mps -> speed(t) by linear interpolation."""
    if not arg:
        return None
    import numpy as np
    d = np.genfromtxt(arg, delimiter=",", names=True)
    return lambda t: float(np.interp(t, d["t"], d["speed_mps"]))


def cmd_run(a) -> int:
    from . import pipeline as P
    from .profile import SourceProfile
    if a.profile and a.speed_factor is not None:
        raise SystemExit("--profile carries the speed factor; drop --speed-factor")
    profile = None                      # the source's profile: presentation and factors, nothing is fitted
    if a.profile:
        profile = SourceProfile.load(a.profile, model_revision=a.revision)
    elif a.speed_factor is not None:
        profile = SourceProfile.fixed(a.speed_factor)
    speed_source = a.speed_source
    if speed_source == "fewshot" and (profile is None or profile.k("speed") is None):
        raise SystemExit("--speed-source fewshot needs the source's speed factor: --profile P.json (with a `speed` "
                         "factor) or --speed-factor K")
    speed = _speed_fn(a.sensor_speed)
    if speed_source == "sensor" and speed is None:
        raise SystemExit("--speed-source sensor needs --sensor-speed CSV (t,speed_mps)")
    model, engine = P.load(a.model, a.revision, a.device, a.engine, a.plan, a.trust_remote_code)
    if P.is_streaming_model(model) and not a.stream:
        if a.overlay or not Path(a.input).is_file():
            raise SystemExit("BADAS-3.1 runs as a stream on one video, camera or URL (--stream); --overlay and "
                             "folders are BADAS-3.0's batched path")
        print("[run] BADAS-3.1 is a streaming model: running causally (--stream), one tick per 2-frame tubelet per "
              "stream instance (--phases)")
        a.stream = True
    if a.stream:
        src = Path(a.input)
        clip_id = src.stem if src.is_file() else "stream"   # a file is named like offline; a camera or URL is "stream"
        out = Path(a.out) if a.out else (src.with_name(src.stem + ".badas3.jsonl") if src.is_file() else Path("stream.badas3.jsonl"))
        out.parent.mkdir(parents=True, exist_ok=True)
        trail = P.trail_path(out)
        n = 0
        with open(out, "w") as f:
            for rec in P.run_stream(model, a.input, runtime=engine.runtime, speed_source=speed_source, speed_mps=speed,
                                    backend=a.decode, max_frames=a.max_frames, trail=trail, clip_id=clip_id, profile=profile,
                                    compile=engine.kind == "compile", phases=a.phases):
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                f.flush()
                n += 1
                if a.print_every and n % a.print_every == 0:
                    print(f"t={rec['t']:.2f}s risk={rec['risk']:.3f} {rec['alert']} v={rec['speed_mps']:.1f} m/s", flush=True)
        print(f"[stream] {n} ticks -> {out}" + (f", {trail}" if trail.is_file() else ""))
        return 0
    videos = P.inputs(a.input)
    if not videos:
        raise SystemExit(f"no video under {a.input}")
    many = len(videos) > 1
    for clip_id, path in videos:
        r = P.run_video(model, path, engine, mode=a.mode, batch_size=a.batch_size, speed_source=speed_source, speed_mps=speed,
                        backend=a.decode, progress=print, profile=profile)
        if a.out and (many or Path(a.out).suffix not in (".jsonl", ".parquet")):
            dst = Path(a.out) / (clip_id.replace("/", "__") + ".badas3.jsonl")
        else:
            dst = Path(a.out) if a.out else Path(path).with_name(Path(path).stem + ".badas3.jsonl")
        rows, trail = r.write(dst, clip_id)
        n_alert = sum(x != "none" for x in r.alert)
        print(f"[run] {clip_id}: {len(r.anchor)} windows, max risk {r.risk.max():.3f}, {n_alert} alert windows, "
              f"path {float(abs(r.trail_positions[1:] - r.trail_positions[:-1]).sum(1).sum()):.0f} m -> {rows}, {trail}")
        if a.overlay:
            from .overlay import render_video
            ov = Path(a.overlay) / (clip_id.replace("/", "__") + ".overlay.mp4") if many else Path(a.overlay)
            ov.parent.mkdir(parents=True, exist_ok=True)
            render_video(r.to_overlay_session(), path, ov)
            print(f"[overlay] {ov}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m badas3", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the model on a video, folder, list, camera or stream")
    r.add_argument("input", help="a video file, a folder, a .txt/.csv list, a camera index or an rtsp:// / http:// URL")
    r.add_argument("--out", help="results file (.jsonl or .parquet) or, for several videos, a directory")
    r.add_argument("--overlay", help="render the overlay video here (a directory for several videos)")
    r.add_argument("--stream", action="store_true", help="causal streaming (StreamingSession), one tick per model frame")
    r.add_argument("--model", default="empiricearth/badas-3.0", help="hub id or local directory (from_pretrained)")
    r.add_argument("--revision", help="hub revision (tag or commit)")
    r.add_argument("--trust-remote-code", action="store_true", help="load through AutoModel with the hub's code")
    r.add_argument("--device", help="default cuda when available, else cpu")
    r.add_argument("--engine", choices=["eager", "compile", "tensorrt"], default="eager")
    r.add_argument("--plan", help="--engine tensorrt: the serialised engine (badas3.export.build_tensorrt_engine)")
    r.add_argument("--mode", choices=["fast", "reference"], default="fast",
                   help="preprocessing: fast (GPU area resize) or reference (cv2 INTER_AREA, bit-exact with the benchmarks)")
    r.add_argument("--speed-source", choices=["head", "sensor", "fewshot"],
                   help="the speed the futures and the trail are integrated with: head (the model's own; the default "
                        "without a speed factor), sensor (--sensor-speed), fewshot (head x the source's speed factor; "
                        "the default with --profile or --speed-factor)")
    r.add_argument("--sensor-speed", help="--speed-source sensor: CSV with columns t,speed_mps")
    r.add_argument("--profile", help="the source's saved profile (python -m badas3.eval profile fit): its presentation before "
                                      "the resize and its calibration factors; nothing is fitted (docs/INFERENCE.md)")
    r.add_argument("--speed-factor", type=float, metavar="K",
                   help="a known speed factor instead of a profile: speed used = K x head speed, applied once "
                        "(a profile with the fixed factor K and no presentation; not with --profile)")
    r.add_argument("--batch-size", type=int, default=16)
    r.add_argument("--decode", choices=["auto", "cv2", "torchcodec"], default="auto", help="decoder (torchcodec: GPU)")
    r.add_argument("--max-frames", type=int, help="--stream: stop after this many model frames")
    r.add_argument("--phases", type=int, choices=[1, 2], help="BADAS-3.1: one-frame-offset stream instances, 2 = 8 Hz "
                   "outputs (the deployment mode, the default), 1 = one instance, 4 Hz")
    r.add_argument("--print-every", type=int, default=8, help="--stream: print every N ticks (0: quiet)")
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
