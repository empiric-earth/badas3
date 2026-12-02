"""ncap_bench: Alpamayo-R1's native four-camera input, rendered in CARLA (#260).

The bench video is synthetic, so R1 can have its real rig instead of the
front-only fill the crash bench row carries. For every cell this places the
entities at the four R1 frame times (anchor - 0.3, -0.2, -0.1, 0 s), renders
the four slots of the PhysicalAI-AV rig and writes the ``R1FourCamLoader``
layout (#104):

    <out>/manifest.parquet            uuid, window_idx, frame_paths, present/future_pose_ego
    <out>/windows.csv                 copied from the stage
    <out>/frames/<uuid>/<slot>_<k>.jpg   4 slots x 4 frames, 320x576, JPEG q95

Rig from ``calibration/sensor_extrinsics`` of nvidia/PhysicalAI-Autonomous-
Vehicles (median over 100 clips, chunk 0; vehicle frame at the rear axle,
z up): front_wide 120 deg at (1.75, 0.00, 1.43) looking forward; front_tele
30 deg at (1.72, 0.09, 1.44); cross_left 120 deg at (2.52, 0.94, 0.90) yawed
67 deg left; cross_right 120 deg at (2.52, -0.93, 0.90) yawed 67 deg right.
Here the ego actor origin stands in for the rear axle with the front_wide
camera at the closed_loop rig's x = 1.5 m, so every camera is shifted by the
same -0.25 m. Frames are rendered at 1152x640 (the loader's 1.8:1) and
resized to 576x320: no crop, no squish.

Runs under /mnt/data/carla/venv against a listening CARLA server, after the
stage (needs stage/manifest.parquet for the poses and stage/roster.csv for
the anchors).

  python ncap_bench_r1_frames.py --cells esmini/cells.json --stage stage --out r1_4cam
"""
import argparse
import json
import math
import queue
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ncap_bench_twins import read_esmini_csv, resolve_csv  # noqa: E402
from ncap_bench_replay import BLUEPRINTS, choose_spawn, extend  # noqa: E402

FRAME_DT_S = 0.1
N_FRAMES = 4
RENDER_W, RENDER_H = 1152, 640
OUT_W, OUT_H = 576, 320
X_SHIFT = 1.5 - 1.75   # PhysicalAI rear-axle frame -> this rig's actor-origin frame

# slot -> (x, y_left, z, yaw_left_deg, hfov_deg) in the PhysicalAI vehicle frame (y left)
RIG = {
    "cross_left": (2.52, 0.94, 0.90, 67.0, 120.0),
    "front_wide": (1.75, 0.00, 1.43, 0.0, 120.0),
    "cross_right": (2.52, -0.93, 0.90, -67.0, 120.0),
    "front_tele": (1.72, 0.09, 1.44, 0.0, 30.0),
}
SLOT_ORDER = ("cross_left", "front_wide", "cross_right", "front_tele")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default="Town04")
    a = ap.parse_args()
    import cv2
    import carla
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(a.out); (out / "frames").mkdir(parents=True, exist_ok=True)
    cells = json.loads(Path(a.cells).read_text())
    roster = pd.read_csv(Path(a.stage) / "roster.csv").set_index("uuid")
    stage_manifest = pq.read_table(Path(a.stage) / "manifest.parquet",
                                   columns=["uuid", "window_idx", "present_pose_ego", "future_pose_ego"])
    poses = {u: (p, f) for u, p, f in zip(stage_manifest["uuid"].to_pylist(),
                                          stage_manifest["present_pose_ego"].to_pylist(),
                                          stage_manifest["future_pose_ego"].to_pylist())}

    client = carla.Client(a.host, a.port); client.set_timeout(180.0)
    world = client.load_world(a.town)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / 30
    world.apply_settings(settings)
    bp_lib = world.get_blueprint_library()

    rows = []
    for c in cells:
        uuid = c["uuid"]
        if a.only and uuid not in a.only:
            continue
        anchor = float(roster.loc[uuid, "anchor"])
        t, ents = read_esmini_csv(resolve_csv(c, a.cells))
        t, ents = extend(t, ents, anchor + 1.0)
        ego = ents["Ego"]
        x0, y0, yaw_road = ego["x"][0], ego["y"][0], float(ego["yaw"][0])
        s_max = max(e["x"].max() for e in ents.values()) - x0
        sp, wp0, straight, kerb = choose_spawn(world, s_max + 20)

        def lane_tf(s, lat, dyaw_rad):
            wp = wp0 if s < 0.05 else wp0.next(float(s))[0]
            tf = wp.transform
            right = tf.get_right_vector()
            loc = tf.location + carla.Location(x=-right.x * lat, y=-right.y * lat, z=0.0)
            rot = carla.Rotation(pitch=tf.rotation.pitch, roll=tf.rotation.roll,
                                 yaw=tf.rotation.yaw - math.degrees(dyaw_rad))
            return carla.Transform(loc, rot)

        entries = {m["name"]: m["entry"] for m in c["entities"]}
        actors, boff, ground = {}, {}, {}
        for name, e in ents.items():
            bpn = BLUEPRINTS[entries.get(name, "NCAP_GlobalVehicleTarget")]
            tf = lane_tf(e["x"][0] - x0, e["y"][0] - y0, e["yaw"][0] - yaw_road)
            tf.location.z += 1.0 if bpn.startswith("walker") else 0.3
            actor = world.spawn_actor(bp_lib.find(bpn), tf)
            actor.set_simulate_physics(False)
            actors[name] = actor
        world.tick()
        for name, actor in actors.items():
            bb = actor.bounding_box
            boff[name] = bb.location
            ground[name] = bb.extent.z - bb.location.z

        def place(name, e, i):
            tf = lane_tf(e["x"][i] - x0, e["y"][i] - y0, e["yaw"][i] - yaw_road)
            fwd = tf.get_forward_vector(); o = boff[name]
            tf.location = tf.location - carla.Location(x=fwd.x * o.x, y=fwd.y * o.x, z=0.0)
            tf.location.z += ground[name] + 0.05
            actors[name].set_transform(tf)
            if name != "Ego" and not actors[name].type_id.startswith("walker"):
                braking = i >= 5 and e["speed"][i] < e["speed"][i - 5] - 0.05
                st = carla.VehicleLightState.Brake if braking else carla.VehicleLightState.NONE
                actors[name].set_light_state(carla.VehicleLightState(st))

        cams, queues = {}, {}
        for slot in SLOT_ORDER:
            x, y_left, z, yaw_left, hfov = RIG[slot]
            bp = bp_lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(RENDER_W)); bp.set_attribute("image_size_y", str(RENDER_H))
            bp.set_attribute("fov", str(hfov)); bp.set_attribute("sensor_tick", "0.0")
            # CARLA: y right, yaw positive to the right
            tf = carla.Transform(carla.Location(x=x + X_SHIFT, y=-y_left, z=z),
                                 carla.Rotation(yaw=-yaw_left))
            cam = world.spawn_actor(bp, tf, attach_to=actors["Ego"])
            q = queue.Queue(); cam.listen(q.put)
            cams[slot], queues[slot] = cam, q

        (out / "frames" / uuid).mkdir(exist_ok=True)
        times = anchor - FRAME_DT_S * np.arange(N_FRAMES - 1, -1, -1)
        idx = np.searchsorted(t, times).clip(0, len(t) - 1)
        frame_paths = {slot: [None] * N_FRAMES for slot in SLOT_ORDER}
        for k, i in enumerate(idx):
            # settle: two ticks at the same pose, keep the second image
            for _ in range(2):
                for n, e in ents.items():
                    place(n, e, i)
                frame_no = world.tick()
                imgs = {}
                for slot in SLOT_ORDER:
                    while True:
                        img = queues[slot].get(timeout=10.0)
                        if img.frame >= frame_no:
                            imgs[slot] = img
                            break
            for slot in SLOT_ORDER:
                arr = np.frombuffer(imgs[slot].raw_data, dtype=np.uint8).reshape(RENDER_H, RENDER_W, 4)[:, :, :3]
                small = cv2.resize(arr, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
                rel = f"frames/{uuid}/{slot}_{k}.jpg"
                cv2.imwrite(str(out / rel), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
                frame_paths[slot][k] = rel
        ordered = [frame_paths[s][k] for s in SLOT_ORDER for k in range(N_FRAMES)]
        present, future = poses[uuid]
        rows.append(dict(uuid=uuid, window_idx=int(roster.loc[uuid, "window_idx"]),
                         frame_paths=ordered, present_pose_ego=present, future_pose_ego=future,
                         anchor_time_s=anchor, frame_times_s=[float(x) for x in times]))
        print(f"[{uuid}] 16 frames at t={times[0]:.2f}..{times[-1]:.2f} s -> {out / 'frames' / uuid}", flush=True)
        for cam in cams.values():
            cam.stop(); cam.destroy()
        for v in actors.values():
            v.destroy()
        world.tick()

    settings.synchronous_mode = False; settings.fixed_delta_seconds = None
    world.apply_settings(settings)
    pq.write_table(pa.Table.from_pylist(rows), out / "manifest.parquet")
    import shutil
    shutil.copy(Path(a.stage) / "windows.csv", out / "windows.csv")
    json.dump(dict(rig=RIG, x_shift=X_SHIFT, render=[RENDER_W, RENDER_H], out=[OUT_W, OUT_H],
                   frame_dt_s=FRAME_DT_S, n_frames=N_FRAMES,
                   source="nvidia/PhysicalAI-Autonomous-Vehicles calibration/sensor_extrinsics chunk_0000, median of 100 clips"),
              open(out / "rig.json", "w"), indent=1)
    print(f"[r1_frames] {len(rows)} windows -> {out}", flush=True)


if __name__ == "__main__":
    main()
