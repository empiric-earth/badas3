#!/usr/bin/env python3
"""Dump Qwen-Drive-1.0-4B (SFT and RL) trajectories for ncap_bench v2 (#285).

Separate from the crash bench's ``dump_predictions_qwen_drive.py`` (#264):
that script reads Nexar clips through ``V3WindowLoader`` (front-only) and
duplicates the front frame into FRONT_LEFT/FRONT_RIGHT, so every row it
writes is out-of-contract and carries a ``*``. Here the input is
ncap_bench's rendered Qwen-Drive manifest
(``manifests/qwen_drive/<uuid>_p<NNN>/{FRONT,FRONT_LEFT,FRONT_RIGHT}_<k>.jpg``,
#281) — **three real, distinct cameras** (the PhysicalAI-AV rig's
front_wide/cross_left/cross_right, per ``rigs/qwen_drive_rig.json``'s
documented stand-in decision, since Qwen-Drive publishes no camera geometry
of its own) at Qwen's own four timestamps (t-1.5/-1.0/-0.5/-0 s). No row
here needs an asterisk for the camera fill (spec #278 explicitly replaces
the crash bench's front-only-duplicated fill with this).

Ego history/velocity/acceleration come from the scripted ego's real esmini
poses in ``manifests/physicalai_4cam/manifest.parquet`` (the SAME real-pose
manifest #284 built for the phys/0.5s family — read that ticket's fix before
touching this: ``ncap_bench_score_phys.py``'s module docstring). Reuses
``rebase_window_poses_to_t0``/``_yaw_from_rotmat``/``_finite_diff`` from the
crash-bench adapter's ``v3_window_loader``/``qwen_drive`` modules directly —
those functions are generic over any (present, future) world-pose pair, not
Nexar-specific, so nothing there needed changing.

``driving_command`` = "go straight" (index 1 of the model's own
``[left, straight, right, unknown]`` one-hot) and ``nav_command`` = "GO
STRAIGHT" (0) are **both true** on this bench (every window is a scripted
straight-road approach, spec #278), not the crash bench's no-command
fallback -- reusing ``DRIVING_COMMAND_UNKNOWN``/``NAV_COMMAND_STRAIGHT``
from the crash-bench module would be wrong here (that constant documents an
absence of intent; this bench has a real, known intent) so this script
defines its own ``DRIVING_COMMAND_STRAIGHT``.

RL only supports reasoning mode (the model card's requirement); SFT plans
direct by default; ``--mode`` overrides either — same convention as #264.

Run inside the delta env from #264 (transformers==5.14.1, causal-conv1d,
flash-linear-attention layered over ``badas-mn5-alpamayo.sif`` via
PYTHONPATH, plus ``qwen_drive`` on PYTHONPATH):

v3 (#397) -- Qwen's own frame store, one self-contained manifest, the 0.25 s
commit grid, and PYTHONNOUSERSITE=1 because ~/.local's torchaudio shadows the
venv's torch and breaks the qwen_drive import:

    PYTHONNOUSERSITE=1 /opt/dlami/nvme/qwen_env/.venv/bin/python \
        scripts/dump_predictions_qwen_drive_ncap.py \
        --manifest /opt/dlami/nvme/ncap_v3/qwen_framestore/manifests/qwen_drive/manifest.parquet \
        --framestore-root /opt/dlami/nvme/ncap_v3/qwen_framestore \
        --roster /opt/dlami/nvme/ncap_v3/stage/roster.csv \
        --planner sft --out preds_qwen_sft_v3.parquet --seed 0

v2 (#285), kept so the published v2 rows stay reproducible:

    python scripts/dump_predictions_qwen_drive_ncap.py \
        --qwen-frames-root catalogue/frames/manifests/qwen_drive \
        --poses-manifest catalogue/frames/manifests/physicalai_4cam/manifest.parquet \
        --roster catalogue/stage_phys/roster.csv \
        --planner sft --out preds_qwen_sft_ncap_seed0.parquet --seed 0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from badas_autonomy.core.models.adapters.qwen_drive import (  # noqa: E402
    QwenDriveAdapter, DEFAULT_CKPT, N_HISTORY, _yaw_from_rotmat, _finite_diff,
    _extend_to_bench_horizon,
)
from badas_autonomy.core.models.adapters.v3_window_loader import (  # noqa: E402
    rebase_window_poses_to_t0,
)
from badas_autonomy.viz.adapters import write_prediction_dump  # noqa: E402

# [left, straight, right, unknown] -- same slot order the crash-bench adapter
# documents for DRIVING_COMMAND_UNKNOWN; here the true class, not a fallback.
DRIVING_COMMAND_STRAIGHT = (0.0, 1.0, 0.0, 0.0)
NAV_COMMAND_STRAIGHT = 0
CAM_SLOTS = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT")
CAM_VIEW_NAMES = {"FRONT": "<FRONT VIEW>", "FRONT_LEFT": "<FRONT LEFT VIEW>",
                  "FRONT_RIGHT": "<FRONT RIGHT VIEW>"}


def build_scene_ncap(adapter: QwenDriveAdapter, frames_by_slot: dict,
                     present_pose_ego: np.ndarray, future_pose_ego: np.ndarray,
                     token: str):
    """ncap_bench's rendered 3-camera frames + scripted-ego poses -> a
    Qwen-Drive ``DrivingScene``. Mirrors ``QwenDriveAdapter._build_scene``'s
    history/velocity/acceleration math exactly (generic, reused unchanged);
    only the camera source and the driving_command/nav_command truth differ.
    """
    hist_xyz, hist_rot, _fut_xyz, _fut_rot = rebase_window_poses_to_t0(
        present_pose_ego, future_pose_ego, n_history=N_HISTORY)
    yaw = _yaw_from_rotmat(hist_rot)
    history = np.stack([hist_xyz[:, 0], hist_xyz[:, 1], yaw], axis=1)       # (16, 3)
    history_velocity = _finite_diff(history[:, :2], dt=0.1)                # (16, 2)
    history_acceleration = _finite_diff(history_velocity, dt=0.1)          # (16, 2)

    views = {}
    for slot in CAM_SLOTS:
        # No target_size: the model resizes inside its own history/current
        # pixel budgets (rigs/qwen_drive_rig.json), which is why #397 renders
        # above the current-frame budget rather than at the rig's old 576x320.
        views[CAM_VIEW_NAMES[slot]] = [adapter._CameraFrame(image=Image.open(f))
                                       for f in frames_by_slot[slot]]

    return adapter._DrivingScene(
        views=views,
        history=history,
        history_velocity=history_velocity,
        history_acceleration=history_acceleration,
        ego_velocity=history_velocity[-1].tolist(),
        ego_acceleration=history_acceleration[-1].tolist(),
        driving_command=list(DRIVING_COMMAND_STRAIGHT),
        nav_command=NAV_COMMAND_STRAIGHT,
        token=token,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    # v3 (#397): the Qwen manifest names the frames; poses come from the
    # bench. They MUST NOT come from the Qwen manifest: its poses are raw
    # esmini world poses, while the bench's are rebased to the scenario start,
    # and write_prediction_dump anchors the plan in whichever frame it is
    # handed. Anchoring in one and scoring in the other put the plan ~52 m
    # from where the scorer looked for it, which scored as a flawless row.
    ap.add_argument("--manifest", default=None,
                    help="qwen_framestore/manifests/qwen_drive/manifest.parquet -- frames only")
    ap.add_argument("--framestore-root", default=None,
                    help="root the manifest's frame_paths are relative to "
                         "(the --out of ncap_bench_render_qwen_frames.py)")
    # v2 (#285): symlink tree + the PhysicalAI pose manifest. Kept so the
    # published v2 rows stay reproducible; not used by the v3 path.
    ap.add_argument("--qwen-frames-root", default=None,
                    help=".../catalogue/frames/manifests/qwen_drive")
    ap.add_argument("--poses-manifest", default=None,
                    help=".../catalogue/frames/manifests/physicalai_4cam/manifest.parquet")
    ap.add_argument("--roster", required=True, help="stage_phys/roster.csv")
    ap.add_argument("--planner", required=True, choices=["sft", "rl"])
    ap.add_argument("--mode", default=None,
                    choices=["direct_planning", "reasoning_planning"])
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--attn", default="flash_attention_2",
                    choices=["flash_attention_2", "sdpa", "eager"],
                    help="attention kernel; sdpa where flash-attn is not installed")
    ap.add_argument("--num-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timing-out", default=None)
    ap.add_argument("--shard", default=None, metavar="I/N")
    ap.add_argument("--checkpoint-every", type=int, default=100)
    args = ap.parse_args()

    v3 = args.manifest is not None
    if v3:
        if not args.framestore_root:
            raise SystemExit("--manifest requires --framestore-root")
        if not args.poses_manifest:
            raise SystemExit("--manifest requires --poses-manifest (the bench's own window "
                             "manifest); the Qwen manifest's poses are in a different frame")
        if args.qwen_frames_root:
            raise SystemExit("--manifest supersedes --qwen-frames-root")
        if Path(args.manifest).resolve() == Path(args.poses_manifest).resolve():
            raise SystemExit(
                "--poses-manifest is the SAME file as --manifest. The Qwen render's "
                "manifest carries raw esmini world poses; the bench's window manifest "
                "is rebased. Anchoring in one and scoring in the other put the plan "
                "~52 m from where the scorer looked and scored a never-braking model "
                "as a never-crashing one (#397). Pass the bench's manifest.")
    elif not (args.qwen_frames_root and args.poses_manifest):
        raise SystemExit("pass --manifest + --framestore-root (v3), or "
                         "--qwen-frames-root + --poses-manifest (v2)")

    roster = pd.read_csv(args.roster)
    if "include" in roster.columns:
        roster = roster[roster["include"].astype(bool)]
    keys = list(roster[["uuid", "window_idx"]].drop_duplicates()
               .itertuples(index=False, name=None))
    if args.shard:
        i_s, n_s = (int(x) for x in args.shard.split("/"))
        if not (0 <= i_s < n_s):
            raise SystemExit(f"--shard {args.shard}: need 0 <= I < N")
        keys = keys[i_s::n_s]
        print(f"[dump] shard {i_s}/{n_s}: {len(keys)} of {len(roster)} rows", flush=True)

    # Poses (and therefore the anchor) always come from the bench's manifest.
    pose_src = args.poses_manifest
    poses = pd.read_parquet(pose_src)
    if "source_uuid" not in poses.columns:      # the bench's own manifest is
        poses["source_uuid"] = poses["uuid"]    # already keyed by source uuid
    if "commit_time_s" not in poses.columns:
        poses["commit_time_s"] = np.nan
    frames = None
    if v3:
        frames = pd.read_parquet(args.manifest, columns=["source_uuid", "window_idx",
                                                         "frame_paths", "slots",
                                                         "commit_time_s",
                                                         "present_pose_ego"])
        # frame_paths is split positionally against CAM_SLOTS below, but the
        # render wrote it in the rig's `input_contract.slots` order. Nothing
        # otherwise ties those two orderings together, so a future edit to the
        # rig JSON would feed FRONT_RIGHT frames to the FRONT_LEFT view with no
        # error -- silently, exactly the way the duplicated-slot bug degraded a
        # row before. The manifest records the true order; hold it to it.
        bad = {tuple(s_) for s_ in frames["slots"] if tuple(s_) != CAM_SLOTS}
        if bad:
            raise SystemExit(
                f"{args.manifest}: frame slots {sorted(bad)} != this script's "
                f"CAM_SLOTS {list(CAM_SLOTS)}. frame_paths is split positionally, "
                f"so the views would be mismatched. Re-render, or fix CAM_SLOTS.")
        frames = frames.set_index([frames["source_uuid"],
                                   frames["window_idx"].astype(int)])
    # keyed by (source scenario, commit-step index) -- the roster's own key --
    # NOT the tagged "<uuid>_p<NNN>" loader-key the manifest's own uuid column uses.
    poses_by_source = poses.set_index(
        [poses["source_uuid"], poses["window_idx"].astype(int)])

    adapter = QwenDriveAdapter(ckpt=args.ckpt, planner=args.planner, mode=args.mode,
                              device=args.device, num_steps=args.num_steps, seed=args.seed,
                              attn_implementation=args.attn)
    label = adapter.label
    adapter._ensure_loaded()  # populates _model / _InferenceMode / _DrivingScene / _CameraFrame
    print(f"[dump] {label} mode={adapter.effective_mode} attn={args.attn}", flush=True)

    out_rows: list[dict] = []
    timings: list[dict] = []
    manifest_uuid_by_key: dict[tuple, str] = {}

    def _flush(tag: str) -> None:
        if not out_rows:
            print(f"[dump] {tag}: nothing to write yet", flush=True)
            return
        write_prediction_dump(args.out, out_rows, pose_src)
        # write_prediction_dump keyed rows by the manifest's own (tagged) uuid;
        # rewrite back to the source scenario uuid the scorer's roster expects
        # (same fix #284 applied for the R1 dump -- see that ticket's PR).
        dfp = pd.read_parquet(args.out)
        dfp["uuid"] = dfp["uuid"].map(lambda u: manifest_uuid_by_key.get(u, u))
        dfp.to_parquet(args.out)
        print(f"[dump] {tag}: wrote {args.out} ({len(out_rows)} rows)", flush=True)

    t_start = time.time()
    n_missing = 0
    for i, (uuid, widx) in enumerate(keys, 1):
        widx = int(widx)
        key = (uuid, widx)
        if key not in poses_by_source.index:
            n_missing += 1
            print(f"[dump] [{i}/{len(keys)}] {uuid} p{widx:03d}: no pose row, skip", flush=True)
            continue
        prow = poses_by_source.loc[key]
        tagged_uuid = str(prow["uuid"])
        # np.asarray(..., dtype=float64) on a numpy object-array-of-arrays
        # (what a pyarrow list<list<double>> column round-trips to) raises
        # under numpy>=2 even when every sub-array is uniform length 7 --
        # np.stack first, then cast, is the robust conversion (#285 smoke fix).
        present = np.stack(prow["present_pose_ego"]).astype(np.float64).reshape(-1, 7)
        future = np.stack(prow["future_pose_ego"]).astype(np.float64).reshape(-1, 7)
        commit_time = float(prow["commit_time_s"])
        manifest_uuid_by_key[tagged_uuid] = uuid

        if v3:
            if key not in frames.index:
                n_missing += 1
                print(f"[dump] [{i}/{len(keys)}] {uuid} {widx:03d}: no rendered frames, skip",
                      flush=True)
                continue
            frow = frames.loc[key]
            # The two tables must agree on which instant this window is, or the
            # frames and the anchor describe different moments.
            ct_f = float(frow["commit_time_s"])
            if not np.isnan(commit_time) and abs(ct_f - commit_time) > 1e-6:
                raise AssertionError(
                    f"{uuid} {widx:03d}: frames are for commit_time {ct_f}, poses for "
                    f"{commit_time}")
            commit_time = ct_f
            # ...and they must NOT agree on the poses. The two tables describe
            # the same window in DIFFERENT frames -- the render's are raw
            # esmini world poses, the bench's are rebased -- so identical
            # poses mean the render's manifest was handed in as
            # --poses-manifest under a different path. That is the defect that
            # scored a never-braking model as a never-crashing one (#397), and
            # it is silent: every downstream check still passes. Compared
            # rather than assumed, so this holds for whatever frame the bench
            # manifest is in (v2's and v3's are not the same).
            f_present = np.stack(frow["present_pose_ego"]).astype(np.float64).reshape(-1, 7)
            if f_present.shape == present.shape and np.allclose(f_present, present, atol=1e-6):
                raise AssertionError(
                    f"{uuid} {widx:03d}: --poses-manifest poses are identical to the "
                    f"render manifest's, so the plan would be anchored in the render's "
                    f"frame and scored in the bench's. Pass the bench's own window "
                    f"manifest (#397).")
            # frame_paths is emitted slot-major, n_timestamps per slot, in
            # CAM_SLOTS order (ncap_bench_render_qwen_frames.build_commit_manifests).
            fps = [str(Path(args.framestore_root) / f) for f in frow["frame_paths"]]
            n = len(fps) // len(CAM_SLOTS)
            frames_by_slot = {slot: fps[i * n:(i + 1) * n] for i, slot in enumerate(CAM_SLOTS)}
        else:
            d = Path(args.qwen_frames_root) / tagged_uuid
            frames_by_slot = {slot: [d / f"{slot}_{k}.jpg" for k in range(4)]
                              for slot in CAM_SLOTS}
        t0 = time.time()
        scene = build_scene_ncap(adapter, frames_by_slot, present, future, token=tagged_uuid)
        out = adapter._model.run(
            adapter._InferenceMode(adapter.effective_mode), scene=scene, num_samples=1,
            num_steps=adapter.num_steps, seed=adapter.seed,
        )
        traj = out.trajectories[0]
        pred_xy = _extend_to_bench_horizon(traj[:, :2].astype(np.float64))
        elapsed = time.time() - t0

        out_rows.append({
            "uuid": tagged_uuid, "window_idx": widx, "model": label,
            "xy_anchor": pred_xy, "goal_conditioned": False,
            "commit_time": commit_time,
        })
        timings.append({"uuid": uuid, "window_idx": widx, "elapsed_s": elapsed})
        print(f"[dump] [{i}/{len(keys)}] {uuid} p{widx:03d}: {elapsed:.2f}s", flush=True)
        if args.checkpoint_every and i % args.checkpoint_every == 0:
            _flush(f"checkpoint {i}/{len(keys)}")

    _flush("final")
    total_s = time.time() - t_start
    per = [t["elapsed_s"] for t in timings] or [0.0]
    print(f"[dump] {label}: {len(out_rows)} rows ({n_missing} missing pose rows skipped), "
          f"{total_s:.1f}s total, {sum(per)/len(per):.2f}s/window mean "
          f"({adapter.effective_mode})", flush=True)

    if args.timing_out:
        import json
        Path(args.timing_out).write_text(json.dumps({
            "label": label, "mode": adapter.effective_mode, "n_windows": len(out_rows),
            "total_s": total_s, "mean_s_per_window": sum(per) / len(per),
            "per_window": timings,
        }, indent=2))
        print(f"[dump] wrote timing to {args.timing_out}", flush=True)


if __name__ == "__main__":
    main()
