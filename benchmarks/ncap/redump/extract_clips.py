#!/usr/bin/env python3
"""The commit-step clips of the two dashcam rigs, out of the HF mirror's framestore tars.

    PYTHONPATH=<checkout> python extract_clips.py --hf <snapshot> --out <work>/clips [--rigs dashcam75 dashcam_3cam150]

The code is `badas3.eval.tasks.ncap.extract_clips`, which the `ncap` task also calls when its clips are
absent; this is the command line for the redump's fetch stage, which drops the tars right after.
The 75 deg store ships as two tars, `dashcam75_straight` and `dashcam75_junction`, and lands in
`<out>/dashcam75/`; the 150 deg store is one tar and lands in `<out>/dashcam_3cam150/`. Only the
mp4s are extracted; members are streamed, so a 10 GB tar costs no extra disk beyond the clips
(about 0.5 GB per rig).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from badas3.eval.tasks.ncap import EXPECTED_WINDOWS, RIG_TARS, extract_clips


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hf", required=True, type=Path, help="local snapshot of the ncap HF repo")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rigs", nargs="+", default=list(RIG_TARS), choices=list(RIG_TARS))
    ap.add_argument("--expect", type=int, default=EXPECTED_WINDOWS,
                    help="at least this many clips per rig: the roster's windows (0 to skip the check). "
                         "A store may hold more, since the render grid runs past the last-chance instant.")
    a = ap.parse_args()
    extract_clips(a.hf, a.out, a.rigs, a.expect)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
