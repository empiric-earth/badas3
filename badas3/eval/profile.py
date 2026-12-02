"""`python -m badas3.eval profile`: fit, save and inspect the source profile of a video source (badas3.profile).

    # your own videos (a file, a folder or a list, as `prepare video` reads them), labels beside each video
    # (<stem>.speeds.csv with t,speed_mps, or <stem>.poses.csv), camera known or not:
    python -m badas3.eval profile fit --video drive.mp4 --speeds drive_speed.csv --hfov-deg 70 --out cam.profile.json
    python -m badas3.eval profile fit --video clips/ --fx 1150 --width 1920 --height 1080 --out fleet.profile.json
    # a prepared set (the benchmark protocol's windows, any number of them):
    python -m badas3.eval profile fit --root OUT --set av2-sensor --outputs speed,track --out av2.profile.json
    python -m badas3.eval profile fit --root OUT --set waymo-long --lens-match 0.60 --ego-suffix _pose.npz \
        --outputs track:stitcher,track:chain --out waymo-long.profile.json
    python -m badas3.eval profile show cam.profile.json

A known factor needs no fit and no file: `--speed-factor K` on `python -m badas3 run` and `python -m badas3.eval run /
predict` (badas3.profile.SourceProfile.fixed). Whole-drive sets (`kitti_full`) are not fitted here: their few-shot rows
take `--speed-factor`.

`fit` resolves the presentation from the camera (badas3.presentation: lens-matched, in-envelope, wider, or generic when
nothing is known; a 4:3 or wider-than-16:9 frame is cropped or barred to 16:9), prepares the videos with it (the
`video` adapter), then fits each requested output with the task that scores it, stopped after its calibration (`fit_only`): the same pairs, the same estimator and the same code as a
benchmark run, on the first `--windows` usable labelled windows, at least `--min-windows` (10) of them.

  output           task that fits it        pairs
  speed            trajectory               (head speed, sensor speed) at the window anchor
  track            ego_pose_2s              (distance of the 2 s pose track at k = 1, true distance)
  track:chain      ego_pose_long, chain     the same on the chained 15 s track        (sequence sets)
  track:stitcher   ego_pose_long, stitcher  the same on the stitched 15 s track       (sequence sets)

The saved file is then reused without fitting: `prepare --profile` (presentation), `run --profile --speed-source fewshot`
and `predict --profile` (factors), `python -m badas3 run --profile` (inference). docs/INFERENCE.md, "The source profile".
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from ..profile import OUTPUTS, SourceProfile

FIT_TASK = {"speed": ("trajectory", "stitcher"), "track": ("ego_pose_2s", "stitcher"),
            "track:chain": ("ego_pose_long", "chain"), "track:stitcher": ("ego_pose_long", "stitcher")}


def fit(a: argparse.Namespace, runner=None) -> SourceProfile:
    """The profile of `a` (the `profile fit` arguments), written to a.out. `runner` replaces the model (tests)."""
    from ..calibration import MIN_PAIRS
    from .run import PACKAGE_REPO, TASKS, BADAS3Runner, RunConfig
    out = Path(a.out)
    outputs = [o for o in (a.outputs or "").split(",") if o]
    unknown = [o for o in outputs if o not in OUTPUTS]
    if unknown:
        raise SystemExit(f"profile fit: unknown output(s) {unknown}; outputs: {', '.join(OUTPUTS)}")
    cam = json.loads(Path(a.camera).read_text()) if a.camera else {k: getattr(a, k) for k in ("fx", "fy", "width", "height", "hfov_deg")}
    if a.video:
        from .datasets import get_adapter
        from .formats import video_info
        work = Path(a.work) if a.work else out.with_suffix(".work")
        ad, raw = get_adapter("video"), Path(a.video[0])
        if len(a.video) > 1 or a.speeds or a.poses:          # several videos, or a label file named here: a list file
            if (a.speeds or a.poses) and len(a.video) > 1:
                raise SystemExit("profile fit: --speeds / --poses label one --video; for several, put the labels beside each "
                                 "video (<stem>.speeds.csv, <stem>.poses.csv) or give a .csv list with a poses column")
            raw = work / "videos.csv"
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_text("video,poses\n" + "".join(f"{Path(v).absolute()},{Path(a.speeds or a.poses).absolute() if (a.speeds or a.poses) else ''}\n"
                                                      for v in a.video))
        if not (cam.get("width") and cam.get("height")):     # the frame size of the source: its first video
            info = video_info(Path(ad.inputs(raw)[0]["path"]))
            cam.update(width=int(info["width"]), height=int(info["height"]))
        source = a.camera_source or cam.pop("source", None) or ("user" if cam.get("fx") or cam.get("hfov_deg") else "")
        prof = SourceProfile.from_camera(a.name or Path(a.video[0]).stem, a.target, source=source,
                                         **{k: v for k, v in cam.items() if v is not None})
        rep = ad.prepare_set(raw, work / "prepared", "video", ffmpeg=a.ffmpeg, stride=a.stride, profile=prof, overwrite=True)
        root, set_name = work / "prepared", "video"
        if outputs and not (rep.notes or {}).get("gt_poses"):
            raise SystemExit("profile fit: no labels found (a <stem>.speeds.csv or <stem>.poses.csv beside each video, or "
                             "--speeds / --poses); pass --outputs '' to save the presentation alone")
    else:
        from .tasks import prepared_profile, resolve_set
        if not (a.root and a.set):
            raise SystemExit("profile fit: give --video, or --root and --set (a prepared set)")
        root, set_name = Path(a.root), a.set
        prof = (prepared_profile(resolve_set(root, set_name)) if a.lens_match is None else None) or SourceProfile.for_set(set_name, a.lens_match)
        prof.name = a.name or set_name
    prof.calibration = SourceProfile.load(out).calibration if (a.update and out.is_file()) else {}
    prof.model = {"id": a.model or PACKAGE_REPO, "revision": a.revision}
    prof.created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    prof.save(out)                                           # the presentation: what the fitting runs read
    for o in outputs:
        task, assembly = FIT_TASK[o]
        cfg = RunConfig(model=a.model or PACKAGE_REPO, set_name=set_name, root=str(root), task=task, speed_source="fewshot",
                        out=str(out), device=a.device, dtype=a.dtype, revision=a.revision, assembly=assembly,
                        fewshot_n=a.windows, fewshot_min=MIN_PAIRS if a.min_windows is None else a.min_windows,
                        profile=str(out), fit_only=True, source=a.source, clip_glob=a.clip_glob, ego_suffix=a.ego_suffix)
        runner = runner or BADAS3Runner(cfg.model, cfg.device, cfg.dtype, cfg.tf32, cfg.revision)
        try:
            prof.calibration[o] = {**TASKS[task](cfg, runner).calibration[o], "dtype": a.dtype}
        except ValueError as e:                              # too few usable labelled windows, or a mismatched set
            raise SystemExit(f"profile fit: {o}: {e}")
    prof.save(out)
    print(describe(prof), flush=True)
    print(f"[profile] -> {out}", flush=True)
    return prof


def describe(prof: SourceProfile) -> str:
    p, lines = prof.presentation, [f"source profile '{prof.name}'"]
    cam = prof.camera
    lines.append("  camera: " + (f"focal / width {cam['fx_over_w']}, {cam.get('width')}x{cam.get('height')} ({cam.get('source')})"
                                 if "fx_over_w" in cam else ("no intrinsics known" if cam.get("source") == "none" else f"{cam.get('source')}")))
    lines.append(f"  presentation: {p['rule']}" + ("" if p["rule"] == "squash" else f", canvas {p['sx']} x width, {p['sy']} x height"))
    for o, c in sorted(prof.calibration.items()):
        gate = {True: "gate closed: zero-shot kept", False: "gate open", None: ""}[c.get("gate_closed")]
        lines.append(f"  {o}: k = {c['k']:.4f} ({c['rule']}" + (f", k_hat {c['k_hat']:.4f}, se {c['se']:.4f}" if c.get("se") is not None else "")
                     + (f", n {c['n']}" if "n" in c else "") + (f", {gate}" if gate else "") + ")")
    if not prof.calibration:
        lines.append("  calibration: none (predictions are zero-shot)")
    if prof.model:
        lines.append(f"  model: {prof.model.get('id')} @ {prof.model.get('revision')}, {prof.created}")
    return "\n".join(lines)


def cmd_show(a: argparse.Namespace) -> None:
    print(describe(SourceProfile.load(a.profile)))


def add_commands(sub) -> None:
    """Register `profile fit` and `profile show` on the `python -m badas3.eval` parser."""
    p = sub.add_parser("profile", help="fit, save and inspect a source profile (presentation + calibration factors)")
    ps = p.add_subparsers(dest="profile_cmd", required=True)
    f = ps.add_parser("fit", help="resolve the presentation and fit the calibration factors of a source; save the profile",
                      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    f.add_argument("--out", required=True, help="the profile file to write (JSON)")
    f.add_argument("--name", help="the source's name (default the video's stem or the set name)")
    g = f.add_argument_group("the source: your videos, or a prepared set")
    g.add_argument("--video", action="append", help="a video, a folder or a .txt / .csv list (as `prepare video`); repeatable")
    g.add_argument("--speeds", help="one --video: its speed labels, CSV with t,speed_mps (as `python -m badas3 run --sensor-speed`)")
    g.add_argument("--poses", help="one --video: its GT ego poses (t,x,y,yaw or SE(3)); also enables the track output")
    g.add_argument("--stride", type=float, default=1.0, help="--video: seconds between windows (1.0)")
    g.add_argument("--ffmpeg", help="--video: the encoder binary (as `prepare`)")
    g.add_argument("--work", help="--video: scratch for the prepared windows (default <out stem>.work)")
    g.add_argument("--root", help="a prepare --out root ...")
    g.add_argument("--set", help="... and the set under it")
    g.add_argument("--source", choices=["auto", "v3", "clips", "kitti"], default="auto")
    g.add_argument("--clip-glob")
    g.add_argument("--ego-suffix", default=".egomotion.offline.parquet")
    g.add_argument("--lens-match", type=float, metavar="TARGET", help="--root/--set on a benchmark sequence set: its built-in camera at TARGET")
    c = f.add_argument_group("the camera (--video); nothing known: the generic presentation")
    c.add_argument("--fx", type=float, help="focal length in pixels")
    c.add_argument("--fy", type=float, help="default fx (square pixels)")
    c.add_argument("--width", type=int, help="image size the focal length refers to (default the video's)")
    c.add_argument("--height", type=int)
    c.add_argument("--hfov-deg", dest="hfov_deg", type=float, help="horizontal field of view, instead of --fx")
    c.add_argument("--camera", help="a JSON file with any of fx, fy, width, height, hfov_deg")
    c.add_argument("--camera-source", help="where the camera parameters come from (recorded)")
    c.add_argument("--target", type=float, default=0.60, help="focal / width a narrower lens is brought to (0.60)")
    k = f.add_argument_group("the calibration")
    k.add_argument("--outputs", default="speed", help=f"comma-separated: {', '.join(OUTPUTS)} (default speed; '' for none)")
    k.add_argument("--windows", type=int, default=10, help="usable labelled windows to fit on, in id order (10)")
    k.add_argument("--update", action="store_true", help="keep the factors already in --out and add these outputs (e.g. speed "
                                                         "fitted at --dtype bf16, the track outputs at fp32, as the benchmark rows run)")
    k.add_argument("--min-windows", type=int, help="refuse to fit on fewer usable windows (default 10; lower it knowingly)")
    m = f.add_argument_group("the model")
    m.add_argument("--model", help="from_pretrained directory or hub id (default nexar-ai/badas-3.0)")
    m.add_argument("--revision")
    m.add_argument("--device", default="cuda:0")
    m.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    f.set_defaults(fn=fit)
    s = ps.add_parser("show", help="print a saved profile")
    s.add_argument("profile")
    s.set_defaults(fn=cmd_show)


__all__ = ["fit", "describe", "add_commands", "FIT_TASK"]
