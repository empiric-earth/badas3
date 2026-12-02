#!/usr/bin/env python3
"""Manifest rows and model input clips for anchors the mining run never cut.

`crash_bench_reanchor.py --extend-windows` places the last-avoidable anchor
wherever the reconstruction supports it, including between and past the windows
the V3 mining run happened to produce. Those anchors have no manifest row and no
input clip, so the GT gate and the kinematic controls can score them but a model
cannot. This script closes that gap: it cuts the 2 s input clip and writes the
manifest row a model loader needs.

    python scripts/crash_bench_synth_windows.py \
        --windows synth.csv --tier3-dir .../tier3 --videos-dir .../videos \
        --labels outcome_labels.parquet --template-manifest manifest.parquet \
        --out-dir .../synth

`synth.csv` carries `uuid,anchor` (anchor in **video** seconds, the manifest's
own convention) plus an optional `window_idx` to name the row.

The contract, verified against real rows rather than assumed:

- `present_pose_ego` is 20 poses at 10 Hz and `future_pose_ego` is 64, both in
  the **window-start frame** (present[0] is the origin, heading along +x), so
  the window spans 2.0 s of past and 6.4 s of future and the anchor sits at
  present[19], 1.9 s in.
- the input clip is 16 frames at 8 fps, 256x256, cut at ``anchor - 2.0``
  (``mining.nexar_video_cut``'s convention, which is not the 1.9 s pose
  offset — cutting at 1.9 lands most of a frame late).
- quaternions are `[qx, qy, qz, qw]`, scalar **last**.

A synthesised row takes the clip-level columns from a sibling window, but the
**window-specific QC metrics are recomputed, not copied** — they differ between
windows of the same clip (`hp_lat_rms_m` spans 39x within one clip), and
`max_kf_gap_m` and `hp_lat_rms_m` are the inputs to
`mining.window_qc_rules.accept`, so copying them would let a window pass that
gate on a neighbour's numbers. `--metadata-dir` supplies the per-clip
`metadata_recon.csv` (S3: `<clip>/undistorted/sparse_enu/`) and
`mining.window_qc_signals` produces the same five metrics the mining run does:
recomputing a *mined* window reproduces the manifest exactly, 70 of 70 values
across one clip's windows.

Without `--metadata-dir` the metrics are set to None rather than copied.
`window_qc_rules` treats a missing `max_kf_gap_m`/`hp_lat_rms_m` as fail-closed,
so an un-measured row is rejected by the gate rather than passing on borrowed
evidence.

Two columns are neither recomputed nor copied and are always None:
`doppler_speed_abs_diff_mps` and `yaw_vs_pos_abs_diff_deg` come from the GPS
stream in `mining.nexar_convert`, not from the window, and no gate reads them.

A synthesised row is not a mined one and nothing should quote it as though the
pipeline produced it.

`--verify-window` regenerates an existing mined window instead and reports the
pose and pixel difference against the real row. Run it before trusting any
output: hand-written manifest parquets have twice shipped a double-anchoring bug
in this repo.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from badas_autonomy.evaluation.crash import tier3 as t3   # noqa: E402

# recomputed per window; copying a sibling's would let a window pass the QC gate
# on a neighbour's evidence (see the module docstring)
QC_WINDOW_COLS = ("max_kf_gap_s", "max_kf_gap_m", "kf_step_bad_n",
                  "stream_suspect_n", "hp_lat_rms_m")
# from the GPS stream rather than the window; no gate reads them
QC_UNCOMPUTABLE_COLS = ("doppler_speed_abs_diff_mps", "yaw_vs_pos_abs_diff_deg")

N_PRESENT = 20          # poses before and including the anchor, 10 Hz
N_FUTURE = 64           # poses after it
POSE_DT = 0.1
ANCHOR_OFFSET_S = 1.9   # the anchor sits this far into the *pose* window
# The clip is cut on the mining pipeline's own convention, which is NOT the
# pose offset: mining.nexar_video_cut uses `start = anchor_time_s - 2.0` and
# takes 2.0 s. Cutting at anchor - 1.9 instead lands ~0.8 of a frame late —
# measurably worse against real clips (4.70 -> 5.18 mean abs pixel difference).
CLIP_WINDOW_S = 2.0
CLIP_FPS = 8
CLIP_FRAMES = 16
CLIP_SIZE = 256


def yaw_to_quat(yaw: np.ndarray) -> np.ndarray:
    """Heading to `[qx, qy, qz, qw]` — scalar last, matching the manifest."""
    h = yaw / 2.0
    q = np.zeros((len(yaw), 4))
    q[:, 2] = np.sin(h)
    q[:, 3] = np.cos(h)
    return q


def window_poses(clip: t3.Tier3Clip, start_t: float) -> np.ndarray | None:
    """The window's 84 poses in the window-start frame, or None if uncovered."""
    ts = start_t + np.arange(N_PRESENT + N_FUTURE) * POSE_DT
    if ts[0] < float(clip.ego_t[0]) or ts[-1] > float(clip.ego_t[-1]):
        return None
    xy = np.stack([np.interp(ts, clip.ego_t, clip.ego_xy[:, 0]),
                   np.interp(ts, clip.ego_t, clip.ego_xy[:, 1])], axis=1)
    yaw = np.interp(ts, clip.ego_t, np.unwrap(clip.ego_yaw))
    yaw0 = float(yaw[0])
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    rel = (xy - xy[0]) @ np.array([[c, -s], [s, c]]).T
    pose = np.zeros((len(ts), 7))
    pose[:, 0:2] = rel
    pose[:, 3:7] = yaw_to_quat(yaw - yaw0)
    return pose


def cut_clip(video: Path, start_s: float, dest: Path) -> bool:
    """The model's 2 s input: 16 frames at 8 fps, 256x256, from ``start_s``.

    A negative ``start_s`` is refused. ``cap.set`` silently clamps a negative
    frame position to 0 and ``cap.read`` still succeeds, so the alternative is
    a clip whose first frames are duplicates of frame 0 while the manifest row
    claims a full 2 s of past — wrong, and silent. ``mining.nexar_video_cut``
    clamps here instead; for a synthesised row a missing window is safer than a
    misaligned one, since the poses would no longer describe the pixels.
    """
    if start_s < 0:
        return False
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return False
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        cap.release()
        return False
    frames = []
    for k in range(CLIP_FRAMES):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((start_s + k / CLIP_FPS) * fps)))
        ok, fr = cap.read()
        if not ok:
            cap.release()
            return False
        frames.append(cv2.resize(fr, (CLIP_SIZE, CLIP_SIZE), interpolation=cv2.INTER_AREA))
    cap.release()
    dest.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"),
                         CLIP_FPS, (CLIP_SIZE, CLIP_SIZE))
    for fr in frames:
        vw.write(fr)
    vw.release()
    return dest.exists() and dest.stat().st_size > 0


def window_qc(uuid: str, anchor: float, metadata_dir: str | None,
              cache: dict) -> dict:
    """The window's own QC metrics, or None where they cannot be measured.

    None is the safe value, not a gap: ``window_qc_rules.accept`` treats a
    missing ``max_kf_gap_m``/``hp_lat_rms_m`` as fail-closed, so an unmeasured
    row is refused rather than admitted on a neighbour's numbers.
    """
    out = {c: None for c in QC_WINDOW_COLS + QC_UNCOMPUTABLE_COLS}
    if not metadata_dir:
        return out
    if uuid not in cache:
        try:
            from badas_autonomy.mining import window_qc_signals as qs
            cache[uuid] = qs.clip_arrays(Path(metadata_dir) / uuid)
        except Exception as e:                                   # noqa: BLE001
            print(f"[synth] {uuid[:8]}: QC unavailable ({type(e).__name__}: {e})",
                  file=sys.stderr)
            cache[uuid] = None
    if cache[uuid] is None:
        return out
    from badas_autonomy.mining import window_qc_signals as qs
    out.update(qs.window_signals(*cache[uuid], anchor))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", required=True, help="csv: uuid,anchor[,window_idx]")
    ap.add_argument("--tier3-dir", required=True)
    ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--template-manifest", required=True,
                    help="real manifest; supplies the clip-level columns and the schema")
    ap.add_argument("--metadata-dir", default=None,
                    help="dir of <uuid>/metadata_recon.csv; enables the "
                         "window QC metrics to be recomputed rather than left unset")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verify-window", nargs=2, metavar=("UUID", "WINDOW_IDX"),
                    help="regenerate a mined window and diff it against the real row")
    ap.add_argument("--allow-missing-sibling", action="store_true",
                    help="cut clips the mining run never touched (outside "
                         "`full_run_v1`): the row is built from nulls with only "
                         "uuid, batch and split filled, because the "
                         "reconstruction provenance a sibling row would carry "
                         "is not this clip's to inherit")
    ap.add_argument("--batches", default=None,
                    help="CSV of 'batch,uuid' (no header) — supplies `batch` "
                         "for clips with no sibling row")
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    labels = pd.read_parquet(args.labels)

    if args.verify_window:
        uuid, widx = args.verify_window[0], int(args.verify_window[1])
        return verify(uuid, widx, args, labels, out)

    want = pd.read_csv(args.windows)
    uuids = sorted(set(want.uuid))
    man = pq.read_table(args.template_manifest,
                        filters=[("uuid", "in", uuids)]).to_pandas()
    man_schema = list(pq.read_schema(args.template_manifest).names)
    batch_of: dict[str, str] = {}
    if args.batches:
        b = pd.read_csv(args.batches, names=["batch", "uuid"])
        batch_of = dict(zip(b.uuid, b.batch))

    rows, skipped, qc_cache = [], [], {}
    for r in want.itertuples(index=False):
        sib = man[man.uuid == r.uuid]
        if sib.empty and not args.allow_missing_sibling:
            skipped.append((r.uuid, "no sibling manifest row")); continue
        ev = float(labels[labels.uuid == r.uuid].ev_time.iloc[0])
        clip = t3.parse_tier3(Path(args.tier3_dir) / f"{r.uuid}.json", uuid=r.uuid)
        base = clip.time_base(ev)
        start_t = clip.anchor_time(float(r.anchor) - ANCHOR_OFFSET_S, ev,
                                   base=base, anchor_base=t3.ANCHOR_BASE_VIDEO)
        pose = window_poses(clip, start_t)
        if pose is None:
            skipped.append((r.uuid, "tier3 does not cover the 8.4 s window")); continue
        raw_widx = float(getattr(r, "window_idx", -1))
        if raw_widx != int(raw_widx):
            # the manifest stores window_idx as int64, so a sub-grid index
            # cannot round-trip; truncating it collides 16.5 and 16.7 onto one
            # row and one clip filename, silently overwriting a window
            skipped.append((r.uuid, f"window_idx {raw_widx} is not an integer; "
                                    "assign unique integer ids before cutting"))
            continue
        widx = int(raw_widx)
        name = f"{r.uuid}_w{widx:03d}.mp4"
        if not cut_clip(Path(args.videos_dir) / f"{r.uuid}.mp4",
                        float(r.anchor) - CLIP_WINDOW_S, out / "clips" / name):
            skipped.append((r.uuid, "could not cut the input clip "
                                    "(anchor before the video start, or unreadable)"))
            continue
        row = (sib.iloc[0].to_dict() if not sib.empty
               else null_row(man_schema, r.uuid, batch_of.get(r.uuid)))
        row.update({"window_idx": widx, "mp4_path": f"clips/{name}",
                    "anchor_time_s": float(r.anchor),
                    "present_pose_ego": list(pose[:N_PRESENT]),
                    "future_pose_ego": list(pose[N_PRESENT:]),
                    "anchor_speed_mps": float(np.linalg.norm(
                        pose[N_PRESENT - 1, :2] - pose[N_PRESENT - 2, :2]) / POSE_DT)})
        row.update(window_qc(r.uuid, float(r.anchor), args.metadata_dir, qc_cache))
        rows.append(row)

    if not rows:
        print("[synth] nothing produced", file=sys.stderr)
        return 1
    df = pd.DataFrame(rows)
    df.to_parquet(out / "manifest.parquet", index=False)
    df[["uuid", "window_idx"]].to_csv(out / "windows.csv", index=False)
    print(f"[synth] {len(df)} rows -> {out/'manifest.parquet'}")
    for u, why in skipped:
        print(f"[synth] skipped {u[:8]}: {why}")
    return 0


# Clip-level columns the template's sibling row would have supplied. A clip
# mining never touched has no sibling, and copying another clip's row would
# plant a provenance tag that is simply false — the defect #209's review
# caught. So the row is built from nulls, and only what is genuinely known
# about this clip is filled in.
DERIVABLE = ("uuid", "batch", "split")


def null_row(schema_columns, uuid: str, batch: str | None) -> dict:
    """A manifest row for a clip outside the mining corpus.

    Everything the mining run would have recorded about the reconstruction —
    `sim3_scale`, `recon_code_commit`, `converter_sha`, `pose_source_artifact`,
    `recon_status`, `incident_id` — is left **None** rather than guessed: it
    lives in the clip's own reconstruction artifacts, which this script does
    not read. `split` says where the clip sits instead of inheriting a
    stranger's label, which is the field a leak check would consult.
    """
    row = {c: None for c in schema_columns}
    row["uuid"] = uuid
    row["batch"] = batch
    row["split"] = "outside_full_run_v1"
    return row


def verify(uuid: str, widx: int, args, labels, out: Path) -> int:
    """Rebuild a mined window and report how far it lands from the real one."""
    man = pq.read_table(args.template_manifest,
                        filters=[("uuid", "=", uuid)]).to_pandas()
    real = man[man.window_idx == widx]
    if real.empty:
        print(f"[verify] {uuid} w{widx} is not in the manifest", file=sys.stderr)
        return 1
    real = real.iloc[0]
    ev = float(labels[labels.uuid == uuid].ev_time.iloc[0])
    clip = t3.parse_tier3(Path(args.tier3_dir) / f"{uuid}.json", uuid=uuid)
    base = clip.time_base(ev)
    anchor = float(real.anchor_time_s)
    start_t = clip.anchor_time(anchor - ANCHOR_OFFSET_S, ev, base=base,
                               anchor_base=t3.ANCHOR_BASE_VIDEO)
    pose = window_poses(clip, start_t)
    if pose is None:
        print("[verify] tier3 does not cover this window"); return 1
    P = np.stack([np.asarray(x) for x in real.present_pose_ego])
    F = np.stack([np.asarray(x) for x in real.future_pose_ego])
    dp = np.linalg.norm(pose[:N_PRESENT, :2] - P[:, :2], axis=1)
    df_ = np.linalg.norm(pose[N_PRESENT:, :2] - F[:, :2], axis=1)
    print(f"[verify] {uuid[:8]} w{widx} anchor={anchor}")
    print(f"  present xy error: median {np.median(dp):.3f} m  max {dp.max():.3f} m")
    print(f"  future  xy error: median {np.median(df_):.3f} m  max {df_.max():.3f} m")

    mine = out / "clips" / f"verify_{uuid}_w{widx:03d}.mp4"
    if cut_clip(Path(args.videos_dir) / f"{uuid}.mp4", anchor - CLIP_WINDOW_S, mine):
        realclip = Path(args.template_manifest).parent / real.mp4_path
        if realclip.exists():
            a = read_frames(mine); b = read_frames(realclip)
            n = min(len(a), len(b))
            if n:
                d = np.abs(a[:n].astype(float) - b[:n].astype(float)).mean(axis=(1, 2, 3))
                print(f"  clip: {len(a)} frames vs {len(b)}; "
                      f"mean abs pixel diff median {np.median(d):.1f}/255 max {d.max():.1f}")
    return 0


def read_frames(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    return np.array(fr)


if __name__ == "__main__":
    raise SystemExit(main())
