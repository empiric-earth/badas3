#!/usr/bin/env python3
"""Dump SimWAM (SFT and/or RL) trajectories for ncap_bench (v2 #285, v3 #421/#422).

Separate from the crash bench's ``dump_predictions_simwam.py`` (#263): that
script reads Nexar clips through ``V3WindowLoader`` and builds ego state from
our own manifest's rebased pose history, zero-filling ``driving_command``
(Nexar carries no route intent). Here the input is ncap_bench's rendered
frames (``manifests/simwam/<uuid>_c<NNN>.jpg``: one frame per 0.25 s commit
step from SimWAM's own single front camera, ``rigs/simwam_rig.json`` on v3,
#417; the dashcam-derived frame on v2, #281) and ego state is built from the
**scripted** ego's own esmini trace, never the model, via the bench's poses
manifest (``stage/manifest.parquet`` on v3) — never the render's, which is
the #397 defect, and never a dummy one, the #284 trap.

On ncap_bench_v3 this runs on SageMaker through ``sagemaker/entrypoint_r1.py``
(``model=simwam``), one job per ``--shard``; ``--pilot`` restricts the roster
to the pairs of a pilot csv first (same file as the Alpamayo rows) and
``--timing-out`` records the throughput the full run is sized from.

**driving_command = "go straight" (index 1 of SimWAM's own
``[left, straight, right, unknown]`` one-hot — confirmed from
``navsim_dataset.py::_one_hot_to_cmd``), not zero-filled.** Every window in
the frozen 256-pair straight-road catalogue is, by construction, a straight
approach (spec #278's whole population is "the full Euro NCAP 2026
straight-road catalogue") — unlike Nexar clips, where "go straight" would be
an invented default, here it is the scripted ground truth, so the crash
bench's zero-fill approximation is replaced by the true class on this bench.

**Ego state.** ``present_pose_ego`` in the poses manifest is (20, 7)
WORLD-frame ``[x, y, 0, qx, qy, qz, qw]`` at 0.1 s spacing (the same esmini
trace the phys family's real poses come from). Velocity/acceleration are
backward-differenced in world frame from the last three rows, then rotated
into the ego (anchor) frame at the commit step — forward = x, left = y,
matching NAVSIM's ``ego_status.ego_velocity``/``ego_acceleration``
convention SimWAM's adapter expects (see ``ego_state_from_world_pose``).

Run inside the dedicated SimWAM venv/PYTHONPATH (see
``adapters/simwam.py``'s module docstring):

    python scripts/dump_predictions_simwam_ncap.py \
        --frames-root simwam_framestore/manifests/simwam \
        --poses-manifest stage/manifest.parquet --roster stage/roster.csv \
        --ckpt weights/SimWAM.pt --out preds_simwam_sft_seed0.parquet --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from badas_autonomy.core.models.adapters.simwam import (  # noqa: E402
    SimWAMAdapter, resample_to_crash_bench_horizon,
)
from badas_autonomy.viz.adapters import write_prediction_dump  # noqa: E402

DT_S = 0.1  # present_pose_ego row spacing (POSE_DT in crash_bench_synth_windows)
# [left, straight, right, unknown] -- confirmed from SimWAM's own
# navsim_dataset.py::_one_hot_to_cmd; every ncap_bench window is a straight
# approach, so this is the scripted ground truth, not a fill choice.
DRIVING_COMMAND_STRAIGHT = (0.0, 1.0, 0.0, 0.0)


def _yaw_from_quat(qz: float, qw: float) -> float:
    return 2.0 * float(np.arctan2(qz, qw))


def ego_state_from_world_pose(present_pose_ego: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(20, 7) world-frame poses, 0.1s spacing, last row = the commit-step
    anchor -> (velocity_xy, acceleration_xy) in the ego frame at that anchor.
    """
    xy = present_pose_ego[:, :2]
    if xy.shape[0] < 3:
        raise ValueError(f"need >= 3 pose rows, got {xy.shape[0]}")
    p2, p1, p0 = xy[-3], xy[-2], xy[-1]
    v1_world = (p1 - p2) / DT_S
    v0_world = (p0 - p1) / DT_S
    a0_world = (v0_world - v1_world) / DT_S
    yaw0 = _yaw_from_quat(present_pose_ego[-1, 5], present_pose_ego[-1, 6])
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    rot = np.array([[c, -s], [s, c]])
    return rot @ v0_world, rot @ a0_world


def pair_of(uuid: str) -> str:
    """``ncap-ccrs-30kph-ov0-crash`` -> ``ncap-ccrs-30kph-ov0``."""
    for suffix in ("-crash", "-nocrash"):
        if uuid.endswith(suffix):
            return uuid[: -len(suffix)]
    return uuid


def roster_keys(roster_path: str, pilot_path: str | None) -> list[tuple[str, int]]:
    """(uuid, window_idx) of every included roster window, optionally only the
    pairs listed in a pilot csv (``pair`` column, the Alpamayo rows' file)."""
    roster = pd.read_csv(roster_path)
    if "include" in roster.columns:
        roster = roster[roster["include"].astype(bool)]
    if pilot_path:
        with open(pilot_path, newline="") as fh:
            pairs = {row["pair"] for row in csv.DictReader(fh)}
        before = len(roster)
        roster = roster[roster["uuid"].map(pair_of).isin(pairs)]
        if roster.empty:
            raise SystemExit(f"--pilot {pilot_path}: none of its pairs are in the roster")
        print(f"[dump] pilot: {len(pairs)} pairs -> {len(roster)} of {before} windows",
              flush=True)
    return [(u, int(w)) for u, w in roster[["uuid", "window_idx"]].drop_duplicates()
            .itertuples(index=False, name=None)]


def roster_commit_times(roster_path: str) -> dict[tuple[str, int], float]:
    """(uuid, window_idx) -> commit_time from the roster, the bench's own
    clock. v3's stage manifest carries no commit_time column (v2's poses
    manifest did), and the scorer checks every prediction against the
    roster's value anyway, so the roster is the one source used here."""
    roster = pd.read_csv(roster_path)
    return {(u, int(w)): float(t) for u, w, t in
            roster[["uuid", "window_idx", "commit_time"]].itertuples(index=False, name=None)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--poses-manifest", required=True)
    ap.add_argument("--roster", required=True)
    ap.add_argument("--pilot", default=None,
                    help="a pilot csv (pair column): restrict the roster to its pairs")
    ap.add_argument("--ckpt", required=True, help="SimWAM.pt (SFT) or SimWAM-RL.pt (RL)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-inference-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", default=None, metavar="I/N",
                    help="run only every N-th (uuid, window_idx) row, offset I -- e.g. --shard 0/8")
    ap.add_argument("--checkpoint-every", type=int, default=200,
                    help="re-write --out from progress so far, every N rows; 0 disables")
    ap.add_argument("--timing-out", default=None,
                    help="json: per-window seconds and the mean, for sizing the full run")
    args = ap.parse_args()

    keys = roster_keys(args.roster, args.pilot)
    commit_times = roster_commit_times(args.roster)
    n_roster = len(keys)
    if args.shard:
        i_s, n_s = (int(x) for x in args.shard.split("/"))
        if not (0 <= i_s < n_s):
            raise SystemExit(f"--shard {args.shard}: need 0 <= I < N")
        keys = keys[i_s::n_s]
        print(f"[dump] shard {i_s}/{n_s}: {len(keys)} of {n_roster} rows", flush=True)

    poses = pd.read_parquet(args.poses_manifest).set_index(["uuid", "window_idx"])

    adapter = SimWAMAdapter(ckpt=args.ckpt, device=args.device,
                            num_inference_steps=args.num_inference_steps, seed=args.seed)
    label = adapter.label
    print(f"[dump] {label} ckpt={args.ckpt} seed={args.seed}", flush=True)

    out_rows: list[dict] = []

    def _flush(tag: str) -> None:
        write_prediction_dump(args.out, out_rows, args.poses_manifest)
        print(f"[dump] {tag}: wrote {args.out} ({len(out_rows)} rows)", flush=True)

    t_start = time.time()
    n_missing = 0
    timings: list[dict] = []
    for i, (uuid, widx) in enumerate(keys, 1):
        widx = int(widx)
        key = (uuid, widx)
        t_win = time.time()
        if key not in poses.index:
            n_missing += 1
            print(f"[dump] [{i}/{len(keys)}] {uuid} c{widx:03d}: no pose row, skip", flush=True)
            continue
        prow = poses.loc[key]
        # np.asarray(..., dtype=float64) on a numpy object-array-of-arrays
        # (what a pyarrow list<list<double>> column round-trips to) raises
        # under numpy>=2 even when every sub-array is uniform length 7 --
        # np.stack first, then cast, is the robust conversion.
        present = np.stack(prow["present_pose_ego"]).astype(np.float64).reshape(-1, 7)
        commit_time = commit_times[key]

        jpg = Path(args.frames_root) / f"{uuid}_c{widx:03d}.jpg"
        frame_hwc = np.asarray(Image.open(jpg).convert("RGB"))

        velocity_xy, acceleration_xy = ego_state_from_world_pose(present)
        native_xy = adapter.predict(frame_hwc, velocity_xy, acceleration_xy,
                                    driving_command=np.array(DRIVING_COMMAND_STRAIGHT))
        pred_xy = resample_to_crash_bench_horizon(native_xy)

        out_rows.append({
            "uuid": uuid, "window_idx": widx, "model": label,
            "xy_anchor": pred_xy, "goal_conditioned": False,
            "commit_time": commit_time,
        })
        elapsed = time.time() - t_win
        timings.append({"uuid": uuid, "window_idx": widx, "elapsed_s": elapsed})
        if i <= 5 or i % 50 == 0 or i == len(keys):
            print(f"[dump] [{i}/{len(keys)}] {uuid} c{widx:03d} v0={velocity_xy} "
                  f"a0={acceleration_xy} {elapsed:.2f}s", flush=True)
        if args.checkpoint_every and i % args.checkpoint_every == 0:
            _flush(f"checkpoint {i}/{len(keys)}")

    _flush("final")
    total_s = time.time() - t_start
    n = max(len(out_rows), 1)
    per = [t["elapsed_s"] for t in timings] or [0.0]
    print(f"[dump] {label}: {len(out_rows)} rows ({n_missing} missing pose rows skipped), "
          f"{total_s:.1f}s total, {total_s/n:.2f}s/window wall, "
          f"{sum(per)/len(per):.2f}s/window inference mean", flush=True)
    if args.timing_out:
        Path(args.timing_out).write_text(json.dumps({
            "label": label, "ckpt": args.ckpt, "seed": args.seed,
            "num_inference_steps": args.num_inference_steps, "shard": args.shard,
            "pilot": args.pilot, "n_windows": len(timings), "n_missing": n_missing,
            "total_s": total_s, "mean_s_per_window": sum(per) / len(per),
            "per_window": timings}, indent=1))


if __name__ == "__main__":
    main()
