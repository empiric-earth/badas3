#!/usr/bin/env python3
"""Render the cylindrical dashcam on ncap_bench_v3's commit grid (#445).

**Why a separate rig.** Ninety of the 356 pairs are never held in frame by the
frozen 75 deg dashcam: a crossing target on a collision course keeps a constant
bearing ``atan(v_target/v_ego)``, and the rig holds it only while the target is
slower than about 0.77x the ego (#389). The roster table reports those pairs as
a separate in-frame layer for exactly that reason, which means the published
score mixes two different failures -- plans that saw the hazard and reacted
badly, and plans that could not have seen it at all.

**Why cylindrical rather than a wider lens.** Measured three ways at 150 deg
(``ncap_bench_hfov_sweep.py``, all 356 pairs, no GPU):

* a wider **lens** frames all 356 but costs the 266 already-framed pairs 96% of
  their target's pixel area, and drops the vertical field far enough that the
  ego's own bonnet takes 35-45% of the image;
* a wider **sensor** at the frozen focal length keeps the vertical field, but
  horizontal resolution still collapses to 0.60 px/deg, and rectilinear edge
  stretch smears a 70 deg-bearing target over 2.9x its true height;
* a **cylinder** -- three narrow cameras stitched -- is uniform at 1.71 px/deg,
  leaves the 266 pairs 2.6x the width either rectilinear option does, and puts
  recovered targets at their true angular size.

So this pass is three 60 deg cameras at the frozen focal length, remapped into
one 256x256 whose column is proportional to bearing. Every number and its
source is in ``rigs/dashcam_3cam150_rig.json``.

**What is shared with the Qwen/SimWAM/R1 v3 passes**, deliberately: scenario
placement imported unchanged, read and not re-derived (``--spawn-from``), so a
cylindrical frame shows the same world at the same place the published rows
saw; real files and one manifest, so the store is ``aws s3 sync``-able as it
stands.

**What differs from those passes.** Our own models read 16-frame mp4 clips, not
a parquet of jpg paths, so ``--commit-manifests`` writes
``manifests/ours_clips_3cam150/<uuid>_c<NNN>.mp4`` in the same mp4v-at-8-fps format
the frozen rig's loader opens.

exp002 and 3.2.0 are trained on the 75 deg dashcam, so this input is off their
training distribution -- as every external planner's CARLA render is off its
own. The rows are ranked in the roster table beside the 75 deg rows of the same
checkpoints (#445).

    python scripts/ncap_bench_render_cyl_frames.py \
        --cells benchmarks/ncap_bench_v3/cells.json \
        --out /opt/dlami/nvme/ncap_v3/dashcam_3cam150_framestore \
        --spawn-from /opt/dlami/nvme/ncap_v3/framestore [--only uuid ...]
    python scripts/ncap_bench_render_cyl_frames.py --cells ... --out ... --commit-manifests
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ncap_bench_twins import read_esmini_csv, resolve_csv  # noqa: E402
from ncap_bench_replay import extend  # noqa: E402
from ncap_bench_render_frames import (  # noqa: E402
    BASE_F_PX, CAM_HEIGHT_M, CAM_PITCH_DEG, OURS_SIZE, SETTLE_TICKS,
    assert_grid_covers, build_ego_pose_at, commit_steps_for, cyl_remap, cyl_sub_h,
    cyl_sub_w, cyl_sub_yaws, esmini_row_idx, pair_id, tkey, unique_sorted_times,
)
from ncap_bench_rig_scene import SceneBuilder, read_record, sync_settings  # noqa: E402

RIG_PATH = Path(__file__).resolve().parent.parent / "benchmarks/ncap_bench_v3/rigs/dashcam_3cam150_rig.json"
SLOT = "dashcam_3cam150"


def load_rig(path: Path = RIG_PATH) -> dict:
    """Read the rig and check it against the geometry this script implements.

    The rig file is the lock record, so a disagreement between it and the code
    is a defect in one of them and must stop the render rather than be silently
    resolved in the code's favour.
    """
    r = json.loads(path.read_text())
    cam, proj, ic = r["camera"], r["projection"], r["input_contract"]
    assert proj["kind"] == "cylindrical", f"{path.name}: not a cylindrical rig"
    assert cam["sub_cameras"] == 3, f"{path.name}: this pass stitches three cameras"
    yaws = cyl_sub_yaws(proj["hfov_deg"], cam["sub_hfov_deg"], cam["sub_overlap_deg"])
    assert [round(y, 3) for y in yaws] == [round(y, 3) for y in cam["sub_yaws_deg"]], (
        f"{path.name}: records sub_yaws_deg {cam['sub_yaws_deg']} but the span, sub-FOV and "
        f"overlap give {[round(y, 3) for y in yaws]}")
    w = cyl_sub_w(cam["sub_hfov_deg"])
    h = cyl_sub_h(proj["hfov_deg"], OURS_SIZE, cam["sub_hfov_deg"], cam["sub_overlap_deg"])
    assert [w, h] == list(cam["sub_resolution"]), (
        f"{path.name}: records sub_resolution {cam['sub_resolution']} but the geometry gives "
        f"[{w}, {h}]")
    assert abs(cam["focal_px"] - BASE_F_PX) < 0.5, (
        f"{path.name}: records focal_px {cam['focal_px']}, the frozen rig's is {BASE_F_PX:.1f}")
    assert list(cam["mount_xyz_m"]) == [1.5, 0.0, CAM_HEIGHT_M] and cam["pitch_deg"] == CAM_PITCH_DEG, (
        f"{path.name}: the mount must be the frozen dashcam's; this rig changes the projection, "
        f"not where the camera sits")
    assert tuple(ic["final_size"]) == (OURS_SIZE, OURS_SIZE), f"{path.name}: final_size"
    offs = tuple(ic["timestamps_s_before_commit"])
    assert len(offs) == ic["history_frames"] and abs(offs[0] - (ic["history_frames"] - 1)
                                                     * ic["frame_dt_s"]) < 1e-9, (
        f"{path.name}: timestamps_s_before_commit does not match history_frames x frame_dt_s")
    return r


def wanted_times(commit_steps, offsets):
    return [tc - off for tc in commit_steps for off in offsets]


def render_cyl_pass(carla, world, bp_lib, actors, place, ents, t, grid, out_dir, rig):
    """One CARLA pass, three cameras ticked together, remapped to 256x256.

    The remap is built once: it is a property of the rig, not of the scene.
    """
    import cv2
    cam, proj = rig["camera"], rig["projection"]
    hfov, sub_hfov, ov = proj["hfov_deg"], cam["sub_hfov_deg"], cam["sub_overlap_deg"]
    sub_w, sub_h = cam["sub_resolution"]
    yaws, which, maps, _ = cyl_remap(hfov, sub_w, (OURS_SIZE, OURS_SIZE), sub_h, sub_hfov, ov)
    x, y_left, z = cam["mount_xyz_m"]

    cams, qs = [], []
    try:
        for y in yaws:
            bp = bp_lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(sub_w)); bp.set_attribute("image_size_y", str(sub_h))
            bp.set_attribute("fov", str(sub_hfov)); bp.set_attribute("sensor_tick", "0.0")
            tf = carla.Transform(carla.Location(x=x, y=-y_left, z=z),
                                 carla.Rotation(pitch=cam["pitch_deg"], yaw=y))
            c = world.spawn_actor(bp, tf, attach_to=actors["Ego"])
            q = queue.Queue(); c.listen(q.put)
            cams.append(c); qs.append(q)

        (out_dir / SLOT).mkdir(parents=True, exist_ok=True)
        idx = esmini_row_idx(t, np.asarray(grid))
        paths = []
        for k, i in enumerate(idx):
            for _ in range(SETTLE_TICKS if k == 0 else 1):
                for n, e in ents.items():
                    place(n, e, i)
                frame_no = world.tick()
                imgs = []
                for q in qs:
                    while True:
                        img = q.get(timeout=10.0)
                        if img.frame >= frame_no:
                            break
                    imgs.append(img)
            subs = [np.frombuffer(im.raw_data, dtype=np.uint8).reshape(sub_h, sub_w, 4)[:, :, :3]
                    for im in imgs]
            pano = np.zeros((OURS_SIZE, OURS_SIZE, 3), np.uint8)
            for si, (mu, mv) in enumerate(maps):
                warped = cv2.remap(subs[si], mu, mv, cv2.INTER_AREA,
                                   borderMode=cv2.BORDER_CONSTANT)
                sel = which == si
                pano[sel] = warped[sel]
            rel = f"{SLOT}/f_{k:04d}.jpg"
            cv2.imwrite(str(out_dir / rel), pano, [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths.append(rel)
        return paths
    finally:
        for c in cams:
            for fn in (c.stop, c.destroy):
                try:
                    fn()
                except Exception:
                    pass


def render_one_window(carla, world, bp_lib, c, grid, win_out, cells_path, rig, scene, rec):
    t, ents = read_esmini_csv(resolve_csv(c, cells_path))
    t, ents = extend(t, ents, grid[-1] + 0.5)
    actors = {}
    try:
        place, sp = scene.place(c, rec, ents, bp_lib, actors)
        win_out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        paths = render_cyl_pass(carla, world, bp_lib, actors, place, ents, t, grid, win_out, rig)
        t1 = time.time()
    finally:
        for v in actors.values():
            try:
                v.destroy()
            except Exception:
                pass
        for _ in range(5):
            try:
                world.tick()
            except Exception:
                pass
    return dict(paths=paths, spawn=sp, t_render_s=t1 - t0)


def build_commit_manifests(out: Path, cells, cells_path, rig, only=None):
    """GPU-free post-process: the 16-frame clips our own loader opens.

    Written in the frozen rig's format -- mp4v at 8 fps, ``<uuid>_c<NNN>.mp4``
    under ``manifests/ours_clips_3cam150/`` -- so scoring exp002 or 3.2.0 on this
    rig is a path change and nothing else. Every frame muxed is an exact
    timestamp match, asserted, never a nearest-neighbour snap.
    """
    import cv2
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import crash_bench_synth_windows as synth  # noqa: E402

    ic = rig["input_contract"]
    offsets = tuple(ic["timestamps_s_before_commit"])
    fps = ic["fps"]
    step_s = rig["commit_step_s"]
    root = out / "manifests" / "ours_clips_3cam150"
    root.mkdir(parents=True, exist_ok=True)

    rows = []
    for c in cells:
        uuid = c["uuid"]
        if only and uuid not in only:
            continue
        grid_path = out / "frames" / uuid / "grid.json"
        if not grid_path.exists():
            print(f"[commit-manifests] {uuid}: no rendered frames, skip", flush=True)
            continue
        g = json.loads(grid_path.read_text())
        grid, commit_steps = g["grid"], g["commit_steps"]
        _, lookup = unique_sorted_times(grid)
        assert_grid_covers(grid, lookup, wanted_times(commit_steps, offsets),
                           label=f"{uuid} dashcam_3cam150")

        t, ents = read_esmini_csv(resolve_csv(c, cells_path))
        t, ents = extend(t, ents, max(commit_steps) + synth.N_FUTURE * synth.POSE_DT + 1.0)
        ego = ents["Ego"]
        win_dir = out / "frames" / uuid

        for ci, t_commit in enumerate(commit_steps):
            tag = f"{uuid}_c{ci:03d}"
            didx = [lookup[tkey(t_commit - off)] for off in offsets]
            mp4 = root / f"{tag}.mp4"
            vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (OURS_SIZE, OURS_SIZE))
            for di in didx:
                fr = cv2.imread(str(win_dir / f"{SLOT}/f_{di:04d}.jpg"))
                if fr is None:
                    raise AssertionError(
                        f"{tag}: manifest names a frame that was not rendered: {SLOT}/f_{di:04d}.jpg")
                vw.write(fr)
            vw.release()
            present = build_ego_pose_at(
                t, ego, t_commit - synth.POSE_DT * np.arange(synth.N_PRESENT - 1, -1, -1), synth)
            future = build_ego_pose_at(
                t, ego, t_commit + synth.POSE_DT * np.arange(1, synth.N_FUTURE + 1), synth)
            rows.append(dict(uuid=tag, window_idx=ci,
                             mp4_path=str(mp4.relative_to(out)), slots=[SLOT],
                             n_timestamps=len(offsets),
                             present_pose_ego=present.tolist(), future_pose_ego=future.tolist(),
                             commit_time_s=t_commit, commit_step_s=step_s, source_uuid=uuid))
        print(f"[commit-manifests] {uuid}: {len(commit_steps)} commit steps", flush=True)

    pq.write_table(pa.Table.from_pylist(rows), root / "manifest.parquet")
    pd.DataFrame([{"uuid": r["uuid"], "window_idx": r["window_idx"]} for r in rows]).to_csv(
        root / "windows.csv", index=False)
    print(f"[commit-manifests] {len(rows)} (uuid, commit_step) rows -> {root}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default="Town04")
    ap.add_argument("--rig", default=str(RIG_PATH))
    ap.add_argument("--commit-manifests", action="store_true")
    ap.add_argument("--spawn-from", default=None, metavar="V3_FRAMESTORE",
                    help="existing v3 dashcam frame store; each window renders at the placement "
                         "its dashcam render recorded, so the cylindrical frame shows the same "
                         "world our published rows saw. Required for a real render.")
    a = ap.parse_args()

    rig = load_rig(Path(a.rig))
    cells = json.loads(Path(a.cells).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.commit_manifests:
        build_commit_manifests(out, cells, a.cells, rig, only=a.only)
        return
    if not a.spawn_from:
        raise SystemExit("--spawn-from is required: this rig's whole claim is that it renders the "
                         "same world at the same place as the published rows, and that placement "
                         "is read from the dashcam store, never re-derived")

    impact = {pair_id(c["uuid"]): c["impact_s"] for c in cells if c["twin"] == "crash"}
    offsets = tuple(rig["input_contract"]["timestamps_s_before_commit"])
    step_s = rig["commit_step_s"]

    import carla
    client = carla.Client(a.host, a.port); client.set_timeout(180.0)
    world = client.get_world()
    world.set_weather(carla.WeatherParameters.ClearNoon)
    sync_settings(world, True)
    scene = SceneBuilder(carla, client, world, a.town)
    bp_lib = world.get_blueprint_library()

    timing = []
    try:
        for c in cells:
            uuid = c["uuid"]
            if a.only and uuid not in a.only:
                continue
            win_out = out / "frames" / uuid
            if (win_out / "grid.json").exists():
                print(f"[{uuid}] exists, skip", flush=True)
                continue
            t_wall0 = time.time()
            imp = impact[pair_id(uuid)]
            commit_steps = commit_steps_for(imp, step_s)
            grid, lookup = unique_sorted_times(wanted_times(commit_steps, offsets))
            assert_grid_covers(grid, lookup, wanted_times(commit_steps, offsets),
                               label=f"{uuid} dashcam_3cam150")

            rec = read_record(Path(a.spawn_from), uuid)
            world = scene.ensure_map(rec)
            bp_lib = world.get_blueprint_library()
            scene.set_weather(c)
            try:
                r = render_one_window(carla, world, bp_lib, c, grid, win_out, a.cells,
                                      rig, scene, rec)
            except RuntimeError as e:
                print(f"[{uuid}] SKIPPED at its recorded placement: {e}", flush=True)
                continue

            (win_out / "grid.json").write_text(json.dumps(dict(
                commit_steps=commit_steps, commit_step_s=step_s, offsets_s=list(offsets),
                grid=grid, paths=r["paths"], impact_s=imp,
                projection=rig["projection"]["kind"], hfov_deg=rig["projection"]["hfov_deg"],
                sub_resolution=rig["camera"]["sub_resolution"],
                sub_yaws_deg=rig["camera"]["sub_yaws_deg"],
                out_size=[OURS_SIZE, OURS_SIZE],
                spawn=[r["spawn"].location.x, r["spawn"].location.y, r["spawn"].location.z],
                spawn_source="v3-dashcam-record", map=list(scene.cur_map),
                junction_anchor=rec.get("junction_anchor"),
            ), indent=1))
            row = dict(uuid=uuid, n_commit_steps=len(commit_steps), n_frames=len(grid),
                       t_render_s=r["t_render_s"], t_total_s=time.time() - t_wall0)
            timing.append(row)
            print(f"[{uuid}] {row}", flush=True)
    finally:
        try:
            sync_settings(scene.world, False)
        except Exception:
            pass
        tj = out / "timing.json"
        prev = json.loads(tj.read_text()) if tj.exists() else []
        tj.write_text(json.dumps(prev + timing, indent=1))

    print(f"[render_cyl_frames] {len(timing)} windows -> {out}", flush=True)


if __name__ == "__main__":
    main()
