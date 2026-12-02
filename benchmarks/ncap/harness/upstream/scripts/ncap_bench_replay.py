"""ncap_bench: replay esmini pose logs in CARLA and record the dashcam (#260).

Generalises the #259 prototype to any entity count: the ego, a vehicle or
pedestrian target, and (CPNCO) two parked obstruction vehicles. Runs under
``/mnt/data/carla/venv`` (carla 0.9.16) against a server already listening.
No physics, no traffic: every entity is placed with ``set_transform`` each
tick from the esmini CSV along the longest straight lane run of the town, on
the rightmost driving lane where one qualifies so the nearside kerb (esmini
lateral -4 m) falls on the shoulder. The camera is the closed_loop rig
(1920x1080, 75 deg HFOV, x=1.5 z=1.45, pitch -3).

Known sim gaps, carried from #259 and listed in the bench README: CARLA
vehicle models are larger than the Golf / GVT catalogue boxes (bounding-box
centres are matched, so free gaps differ by the size delta), pedestrians are
moved rigidly (no walking animation), Town04's highway stands in for Euro
NCAP's flat test track, and far-side pedestrians (CPFA) start on the adjacent
lane rather than a pavement.

  python ncap_bench_replay.py --cells /mnt/data/ncap_bench/esmini/cells.json \
      --out /mnt/data/ncap_bench/videos
"""
import argparse
import json
import math
import queue
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ncap_bench_twins import read_esmini_csv, resolve_csv  # noqa: E402

CAM_W, CAM_H = 1920, 1080
CAM_HFOV_DEG = 75.0
CAM_HEIGHT_M = 1.45
CAM_PITCH_DEG = -3.0
SIM_FPS = 30
VIDEO_TAIL_S = 2.5   # record until the crash twin's impact + this (covers anchor + 4 s)

BLUEPRINTS = {
    "VW_Golf_Sportsvan_2015": "vehicle.lincoln.mkz_2020",
    "NCAP_GlobalVehicleTarget": "vehicle.tesla.model3",
    "NCAP_ObstructionVehicle_Small": "vehicle.nissan.micra",
    "NCAP_ObstructionVehicle_Large": "vehicle.audi.etron",
    "NCAP_Adult": "walker.pedestrian.0001",
    "NCAP_Child": "walker.pedestrian.0012",
    # #282: cyclist (CBNA/CBNAO/CBFA/CBLA) and motorcycle (CMRs/CMRb)
    # blueprints, confirmed present on this box's CARLA 0.9.16 content
    # (queried live: vehicle.*, base_type bicycle/motorcycle, 2 wheels).
    "NCAP_Bicycle": "vehicle.gazelle.omafiets",
    "NCAP_Motorcycle": "vehicle.yamaha.yzf",
}

# #282: night preset for CPNA/CPFA/CPNCO/CPLA's LightingConditions=Night cells
# (esmini's own Environments catalog reference already switches its road
# actor/lighting; CARLA renders the camera-visible scene, which has no such
# catalog -- ClearNight is CARLA's stock nighttime weather preset, the
# closest built-in match to Vector's streetlit-road intent, sun altitude
# below the horizon with street-level illumination).
WEATHER_BY_LIGHTING = {"Sunny": "ClearNoon", "Night": "ClearNight"}


def extend(t, ents, t_end, dt=0.01):
    """Continue every entity at its last velocity to ``t_end`` (esmini stops a
    few seconds after the collision; the scripted world is non-reactive)."""
    if t[-1] >= t_end:
        return t, ents
    extra = np.arange(t[-1] + dt, t_end + 1e-9, dt)
    out = {}
    for n, e in ents.items():
        k = min(10, len(t) - 1)
        vx = (e["x"][-1] - e["x"][-1 - k]) / (t[-1] - t[-1 - k])
        vy = (e["y"][-1] - e["y"][-1 - k]) / (t[-1] - t[-1 - k])
        d = extra - t[-1]
        e2 = dict(e)
        e2["x"] = np.concatenate([e["x"], e["x"][-1] + vx * d])
        e2["y"] = np.concatenate([e["y"], e["y"][-1] + vy * d])
        e2["yaw"] = np.concatenate([e["yaw"], np.full(len(extra), e["yaw"][-1])])
        e2["speed"] = np.concatenate([e["speed"], np.full(len(extra), e["speed"][-1])])
        e2["collision"] = np.concatenate([e["collision"], np.zeros(len(extra), bool)])
        out[n] = e2
    return np.concatenate([t, extra]), out


def straight_run(amap, sp, max_len=600.0):
    wp = amap.get_waypoint(sp.location)
    if wp is None:
        return None, 0.0
    yaw0 = wp.transform.rotation.yaw
    dist, cur = 0.0, wp
    while dist < max_len:
        nxt = cur.next(5.0)
        if not nxt:
            break
        cur = nxt[0]
        d = abs(((cur.transform.rotation.yaw - yaw0) + 180) % 360 - 180)
        if d > 2.0:
            break
        dist += 5.0
    return wp, dist


def choose_spawn(world, min_len, rank=0):
    """Longest straight run; among runs long enough prefer a lane with no driving
    lane on its right (nearside kerb on the shoulder).

    ``rank`` picks the rank-th best candidate instead of the best. #388: the
    repaired cyclist approach lengthened s_max, which re-ranked the candidates,
    and CBNAO 50 km/h landed on one where a parked obstruction spawns inside
    static geometry -- a real blocked position, not the transient broadphase
    residue ``spawn_entities`` already retries through. Callers that hit that
    walk down the ranking rather than losing the cell.
    """
    import carla
    amap = world.get_map()
    cands = []
    # #282: straight_run's own default max_len (600.0) silently capped every
    # candidate's measured distance at 600m, so any min_len over 600 found
    # "no straight run" even on Town04's real 710m longest straight (every
    # candidate reported dist<=600 regardless of its true length). Measure
    # to what this call actually needs, not the old hardcoded default.
    for sp in amap.get_spawn_points():
        wp, dist = straight_run(amap, sp, max_len=min_len + 20)
        if wp is None or dist < min_len:
            continue
        right = wp.get_right_lane()
        kerb = right is None or right.lane_type != carla.LaneType.Driving
        cands.append((kerb, dist, sp, wp))
    if not cands:
        raise RuntimeError(f"no straight run >= {min_len} m")
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    if rank >= len(cands):
        raise RuntimeError(f"only {len(cands)} straight runs >= {min_len} m, rank {rank} requested")
    kerb, dist, sp, wp = cands[rank]
    return sp, wp, dist, kerb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="uuids to render")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default="Town04")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cells = json.loads(Path(a.cells).read_text())
    # #282: keyed on the pair's own uuid stem, not (scenario, ego_kph) -- see
    # ncap_bench_render_frames.py::pair_id for why (the full catalogue has
    # many overlaps/lighting/second-speeds sharing one ego_kph per scenario).
    impact = {c["uuid"].rsplit("-", 1)[0]: c["impact_s"] for c in cells if c["twin"] == "crash"}

    import carla
    client = carla.Client(a.host, a.port); client.set_timeout(180.0)
    world = client.load_world(a.town)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    cur_weather = "Sunny"
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / SIM_FPS
    world.apply_settings(settings)
    bp_lib = world.get_blueprint_library()

    for c in cells:
        if a.only and c["uuid"] not in a.only:
            continue
        uuid = c["uuid"]
        mp4 = out / f"{uuid}.mp4"
        if mp4.exists() and (out / f"{uuid}_frames.json").exists():
            print(f"[{uuid}] exists, skip", flush=True)
            continue
        # #282: night cells (CPNA/CPFA/CPNCO/CPLA's LightingConditions=Night)
        # need CARLA's own night weather preset -- see WEATHER_BY_LIGHTING.
        lighting = c.get("params", {}).get("LightingConditions", "Sunny")
        if lighting != cur_weather:
            world.set_weather(getattr(carla.WeatherParameters, WEATHER_BY_LIGHTING[lighting]))
            cur_weather = lighting
        t_video_end = impact[uuid.rsplit("-", 1)[0]] + VIDEO_TAIL_S
        t, ents = read_esmini_csv(resolve_csv(c, a.cells))
        t, ents = extend(t, ents, t_video_end + 0.5)
        ego = ents["Ego"]
        x0, y0, yaw_road = ego["x"][0], ego["y"][0], float(ego["yaw"][0])
        s_max = max(e["x"].max() for e in ents.values()) - x0
        sp, wp0, straight, kerb = choose_spawn(world, s_max + 20)
        print(f"[{uuid}] spawn {sp.location} straight {straight:.0f} m (need {s_max:.0f}) "
              f"kerb_right={kerb} video to {t_video_end:.2f} s", flush=True)

        def lane_tf(s, lat, dyaw_rad):
            wp = wp0 if s < 0.05 else wp0.next(float(s))[0]
            tf = wp.transform
            right = tf.get_right_vector()
            loc = tf.location + carla.Location(x=-right.x * lat, y=-right.y * lat, z=0.0)
            rot = carla.Rotation(pitch=tf.rotation.pitch, roll=tf.rotation.roll,
                                 yaw=tf.rotation.yaw - math.degrees(dyaw_rad))  # CARLA yaw is left-handed
            return carla.Transform(loc, rot)

        entries = {m["name"]: m["entry"] for m in c["entities"]}
        actors, boff, ground = {}, {}, {}
        for name, e in ents.items():
            entry = entries.get(name, "NCAP_GlobalVehicleTarget")
            bpn = BLUEPRINTS.get(entry)
            if bpn is None:
                raise SystemExit(f"no blueprint for catalogue entry {entry} ({name})")
            bp = bp_lib.find(bpn)
            tf = lane_tf(e["x"][0] - x0, e["y"][0] - y0, e["yaw"][0] - yaw_road)
            tf.location.z += 1.0 if bpn.startswith("walker") else 0.3
            actor = world.spawn_actor(bp, tf)
            actor.set_simulate_physics(False)
            actors[name] = actor
        world.tick()
        for name, actor in actors.items():
            bb = actor.bounding_box
            boff[name] = bb.location            # actor origin -> bbox centre (local)
            ground[name] = bb.extent.z - bb.location.z   # origin height above the bbox bottom
        print("  extents", {n: (round(2 * v.bounding_box.extent.x, 2), round(2 * v.bounding_box.extent.y, 2))
                            for n, v in actors.items()}, flush=True)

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

        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(CAM_W))
        cam_bp.set_attribute("image_size_y", str(CAM_H))
        cam_bp.set_attribute("fov", str(CAM_HFOV_DEG))
        cam_bp.set_attribute("sensor_tick", "0.0")
        cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.5, z=CAM_HEIGHT_M),
                                                        carla.Rotation(pitch=CAM_PITCH_DEG)),
                                attach_to=actors["Ego"])
        q = queue.Queue()
        cam.listen(q.put)

        ts = np.arange(0.0, t_video_end + 1e-9, 1.0 / SIM_FPS)
        idx = np.searchsorted(t, ts).clip(0, len(t) - 1)
        ff = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", "bgra", "-s", f"{CAM_W}x{CAM_H}", "-r", str(SIM_FPS), "-i", "-",
             "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
             str(mp4)], stdin=subprocess.PIPE)
        meta, t0 = [], time.time()
        for _ in range(5):
            for n, e in ents.items():
                place(n, e, 0)
            world.tick()
            try:
                q.get(timeout=5.0)
            except queue.Empty:
                pass
        for k, i in enumerate(idx):
            for n, e in ents.items():
                place(n, e, i)
            frame_no = world.tick()
            while True:
                img = q.get(timeout=10.0)
                if img.frame >= frame_no:
                    break
            ff.stdin.write(img.raw_data.tobytes())
            el = actors["Ego"].get_transform().location
            meta.append(dict(frame=k, t=float(ts[k]), esmini_row=int(i),
                             ego_speed=float(ego["speed"][i]),
                             gaps={n: float(el.distance(v.get_transform().location))
                                   for n, v in actors.items() if n != "Ego"}))
        ff.stdin.close(); ff.wait()
        (out / f"{uuid}_frames.json").write_text(json.dumps(dict(
            fps=SIM_FPS, town=a.town, spawn=[sp.location.x, sp.location.y, sp.location.z],
            kerb_right=kerb, blueprints={n: v.type_id for n, v in actors.items()},
            csv=c["csv"], t_video_end=t_video_end, wall_s=time.time() - t0, frames=meta), indent=1))
        print(f"[{uuid}] {len(meta)} frames -> {mp4} in {time.time() - t0:.0f} s", flush=True)
        cam.stop(); cam.destroy()
        for v in actors.values():
            v.destroy()
        world.tick()

    settings.synchronous_mode = False; settings.fixed_delta_seconds = None
    world.apply_settings(settings)


if __name__ == "__main__":
    main()
