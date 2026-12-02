#!/usr/bin/env python3
"""Level 3 of benchmarks/future_trajectory: rebuild a v3 set from its official upstream. A thin wrapper over the
dataset adapters (badas3/eval/datasets), which are the one code path:

    python recut.py fetch   <set> --upstream DIR [--poses-only]           # = python -m badas3.eval fetch   <adapter> --set <set>
    python recut.py verify  <set> --upstream DIR [--poses-only]           # = python -m badas3.eval verify  <adapter> --set <set>
    python recut.py build   <set> --upstream DIR --out DIR [--poses-only] [--ffmpeg BIN] [--ids FILE] [--limit N] [--lens-match 0.60]
                                                                          # = python -m badas3.eval prepare <adapter> --set <set>
    python recut.py compare <set> --shipped DIR --rebuilt DIR --ffmpeg BIN [--n 5]   # operator: decoded-frame fidelity

Sets: av2-sensor, av2-tbv (av2), nuscenes, waymo, gold-eval-644, chunk99-eval-100 and gold-eval-644.4cam (physicalai).
`build` writes <out>/<set>/ (manifest.parquet, clips/, prepare_report.json with tiers A, B and the clip bytes); the
windows are exactly the published ids (badas3/eval/datasets/ids/<set>.ids.parquet), verified upstream files only.
`compare` needs the shipped clips of the private mirror and is operator-only.

Options with environment defaults (flags win):
  --upstream DIR    RECUT_UPSTREAM     upstream files, laid out as the provider names them
  --work DIR        RECUT_WORK         scratch for indices and extracted sources (default <out>/_work)
  --ffmpeg BIN      IMAGEIO_FFMPEG_EXE the encoder (and decoder for `compare`); required for build with clips and compare
  --gcloud BIN      RECUT_GCLOUD       the pinned Google Cloud SDK's gcloud, absolute path; required for `fetch waymo`
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]   # the badas3 checkout
sys.path.insert(0, str(REPO_ROOT))

from badas3.eval.datasets import adapter_for_set  # noqa: E402  (no torch)
from badas3.eval.datasets.encoder import decode_rgb, encoder_pin, ffmpeg_bin, ffmpeg_version  # noqa: E402

SETS = ("av2-sensor", "av2-tbv", "nuscenes", "waymo", "gold-eval-644", "chunk99-eval-100", "gold-eval-644.4cam")


def cmd_fetch(a) -> None:
    opts = {k: v for k, v in (("gcloud", a.gcloud), ("kinds", a.kinds), ("work", a.work)) if v}
    adapter_for_set(a.set).fetch(Path(a.upstream), a.set, a.poses_only, **opts)


def cmd_verify(a) -> None:
    v = adapter_for_set(a.set).check(Path(a.upstream), a.set, a.poses_only)
    for p in v["problems"][:20]:
        print(f"   {p}")
    if a.report:
        Path(a.report).write_text(json.dumps(v, indent=1) + "\n")
    if not v["ok"]:
        sys.exit(f"FAIL: {a.set}: {len(v['problems'])} upstream files missing or not as pinned")
    print(f"== {a.set}: every upstream file matches its pins ({len(v['touched'])} checked, {v['wall_s']} s)")


def cmd_build(a) -> None:
    ad = adapter_for_set(a.set)
    rep = ad.prepare(Path(a.upstream), Path(a.out), a.set, a.poses_only, ffmpeg=a.ffmpeg, ids=a.ids, limit=a.limit,
                     work=a.work, overwrite=a.overwrite,
                     profile=None if a.lens_match is None else ad.set_profile(a.set, a.lens_match))
    if not rep.exact:
        sys.exit(1)


def cmd_compare(a) -> None:
    """Decoded-frame fidelity of rebuilt clips against the shipped ones, both decoded by --ffmpeg."""
    import numpy as np
    exe = ffmpeg_bin(a.ffmpeg)
    shipped, rebuilt = Path(a.shipped), Path(a.rebuilt)
    names = sorted(p.name for p in (rebuilt / "clips").glob("*.mp4"))
    step = max(1, len(names) // a.n)
    out = []
    for n in names[::step][:a.n]:
        x = decode_rgb(exe, shipped / "clips" / n).astype(np.float64)
        y = decode_rgb(exe, rebuilt / "clips" / n).astype(np.float64)
        if x.shape != y.shape:
            out.append({"clip": n, "error": f"shape {x.shape} vs {y.shape}"})
            continue
        mse = ((x - y) ** 2).reshape(len(x), -1).mean(1)
        diff = mse > 0
        psnr = [float(10 * np.log10(255.0 ** 2 / m)) for m in mse[diff]]
        out.append({"clip": n, "frames": len(x), "frames_identical": int((~diff).sum()),
                    "psnr_min": min(psnr) if psnr else None, "psnr_mean_differing": float(np.mean(psnr)) if psnr else None,
                    "max_abs_diff": int(np.abs(x - y).max()), "mean_abs_diff": float(np.abs(x - y).mean())})
    ok = [c for c in out if "error" not in c]
    diff = [c for c in ok if c["frames_identical"] < c["frames"]]
    worst = np.asarray([c["psnr_min"] for c in diff]) if diff else np.asarray([np.inf])
    summary = {"clips": len(out), "clips_errored": len(out) - len(ok), "clips_identical": len(ok) - len(diff),
               "frames": sum(c["frames"] for c in ok), "frames_identical": sum(c["frames_identical"] for c in ok),
               "per_clip_min_psnr_db_over_differing_clips": {
                   q: float(np.quantile(worst, v)) for q, v in (("min", 0), ("p10", .1), ("p50", .5), ("p90", .9))},
               "per_clip_max_abs_diff": {q: float(np.quantile([c["max_abs_diff"] for c in ok] or [0], v))
                                         for q, v in (("p50", .5), ("p90", .9), ("p99", .99), ("max", 1))},
               "mean_abs_diff_overall": float(np.mean([c["mean_abs_diff"] for c in ok])) if ok else None}
    res = {"set": a.set, "decoder": ffmpeg_version(exe), "decoder_pin": encoder_pin(exe), "summary": summary, "clips": out}
    print(json.dumps(res, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(res, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, upstream=True):
        p.add_argument("set", choices=SETS)
        if upstream:
            p.add_argument("--upstream", default=os.environ.get("RECUT_UPSTREAM"), required=not os.environ.get("RECUT_UPSTREAM"))
            p.add_argument("--poses-only", action="store_true", help="only what the poses need: no clip frames, no clips")
        p.add_argument("--ffmpeg", help="encoder/decoder binary (default: $IMAGEIO_FFMPEG_EXE; never PATH)")

    p = sub.add_parser("fetch", help="download the pinned upstream files from the official source")
    common(p)
    p.add_argument("--gcloud", default=os.environ.get("RECUT_GCLOUD"), help="waymo: the pinned Google Cloud SDK's bin/gcloud")
    p.add_argument("--kinds", help="nuscenes: archive kinds to download (default meta,blobs_camera)")
    p.add_argument("--work", default=os.environ.get("RECUT_WORK"), help="waymo: where gcloud keeps its throwaway state")
    p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("verify", help="check the upstream files against their pins; exit 1 on any miss")
    common(p)
    p.add_argument("--report", help="write the result as JSON here")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("build", help="verify, then prepare the set from the published ids")
    common(p)
    p.add_argument("--out", required=True, help="output root; the set is written to <out>/<set>/")
    p.add_argument("--work", default=os.environ.get("RECUT_WORK"))
    p.add_argument("--ids", help="another id list (default the published one); with pose columns tier B is checked")
    p.add_argument("--limit", type=int, help="first N ids only (smoke runs)")
    p.add_argument("--overwrite", action="store_true", help="re-encode clips that already exist")
    p.add_argument("--lens-match", type=float, metavar="TARGET",
                   help="present each frame lens-matched before the square resize (0.60: the published cut of nuscenes, av2-sensor, "
                        "av2-tbv and waymo from v1.20-cvpr on); default: off, the plain squash")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("compare", help="operator: decoded-frame PSNR / max abs diff of rebuilt vs shipped clips")
    common(p, upstream=False)
    p.add_argument("--shipped", required=True, help="the shipped v3 set directory (operator mirror)")
    p.add_argument("--rebuilt", required=True, help="the prepared <out>/<set>")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--report")
    p.set_defaults(fn=cmd_compare)

    a = ap.parse_args()
    if getattr(a, "upstream", None):
        a.upstream = os.path.abspath(os.path.expanduser(a.upstream))
    a.fn(a)


if __name__ == "__main__":
    main()
