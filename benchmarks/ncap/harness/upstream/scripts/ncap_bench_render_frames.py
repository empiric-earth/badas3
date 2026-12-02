"""ncap_bench v2: frames-only CARLA renderer for the sliding-commit protocol (#281).

Spec #278 replaces the single fixed anchor (v1, #259/#260) with a **sliding
commit**: the model is asked for a plan along the scripted approach — every
0.25 s for our own models, every 0.5 s for the external PhysicalAI-rig
models (Alpamayo-R1, Alpamayo 1.5, Qwen-Drive; spec #278 explicitly allows
the coarser step for "external planners with expensive inference" —
``COMMIT_STEP_S`` / ``PHYS_COMMIT_STEP_S``, 2026-09-05 speed pass). Each
rig gets its OWN commit-step sequence and its own exact-union grid; a
window's two commit-step lists are independent (``commit_steps_ours``,
``commit_steps_phys`` in ``grid.json``), so the per-commit-step manifest tag
carries a different letter per family (``_c<NNN>`` for the 0.25 s "ours"
family — our own model clips and SimWAM; ``_p<NNN>`` for the 0.5 s
PhysicalAI family — R1/1.5's four-camera manifest and Qwen-Drive's frame
dirs) to make clear they are not the same index space. Rendering only the
frames each model's loader reads (#278, "the bench renders the whole
approach at the frame rate each loader needs") is what keeps that inside
about two hours for the full catalogue instead of twelve; a full 30 Hz
video per commit step never happens (see ``ncap_bench_replay.py``, kept
unchanged for the QC-subset video path).

Two CARLA camera-geometry passes per window, each rendered ONCE over the
whole approach (not once per commit step, not once per model):

  * **dashcam** rig (1920x1080, 75 deg HFOV; unchanged from v1) serves our
    own model rows (16 frames @ 8 fps, cut to 256x256, the frozen dashcam
    contract) AND SimWAM (single current frame, centre-cropped to 1890x1080
    then resized — no stretch — to 384x672; see ``rigs/simwam_rig.json``).
  * **PhysicalAI** four-camera rig (unchanged from v1's ``r1_rig.json``)
    serves Alpamayo-R1 and 1.5 (4 frames @ 10 Hz, all four slots) AND
    Qwen-Drive (front_wide/cross_left/cross_right at its own 4 timestamps,
    1.5/1.0/0.5/0 s before the commit step — see ``rigs/qwen_drive_rig.json``).

**Exact timestamp grids, not a dense arange + nearest-neighbour snap.** A
0.25 s commit step is not a multiple of the PhysicalAI rig's 0.1 s frame
period (0.25 / 0.1 = 2.5), so a naive dense 0.1 s grid from the first to the
last commit step does NOT contain every commit step's exact required
timestamps (t_c-0.3, -0.2, -0.1, -0.0) — snapping to the nearest grid point
gives uneven frame spacing on half of all commit steps. The fix: for each
camera set, compute the exact UNION of every commit step's own required
offsets (``dash_wanted_times`` / ``phys_wanted_times`` below), de-duplicate
to microsecond precision, and render exactly those timestamps — nothing
else, no snapping. ``assert_grid_covers`` re-derives this union from
``commit_steps`` and asserts every wanted timestamp is present in the
rendered grid within 1e-6 s, raising otherwise; it is called both right
after building each grid (render time) and again when the manifests are
built from ``grid.json`` (so a corrupted/hand-edited grid file fails loudly
too).

Every unique (camera-set, timestamp) pair is rendered exactly once per
window and stored under ``frames/<uuid>/<camera_set>/f_<idx>.jpg``, indexed
by its position in that camera set's own sorted, de-duplicated timestamp
list (``grid.json``'s ``dash_grid`` / ``phys_grid``). Per-commit-step
manifests then reference these files (via a real filesystem symlink where a
loader's own naming contract requires a specific basename, e.g.
R1FourCamLoader's ``<slot>_<k>.jpg``) rather than duplicating pixels.

Output layout::

  <out>/frames/<uuid>/grid.json                        commit steps + both exact grids
  <out>/frames/<uuid>/dashcam/f_<idx>.jpg               native 1920x1080 render
  <out>/frames/<uuid>/dashcam_256/f_<idx>.jpg           256x256, our contract (squish, frozen v1)
  <out>/frames/<uuid>/simwam_384x672/f_<idx>.jpg        384x672, centre-crop + resize, no stretch
  <out>/frames/<uuid>/physicalai/<slot>/f_<idx>.jpg     576x320, 4 slots
  <out>/frames/timing.json                              per-window wall time

  <out>/manifests/ours_clips/<uuid>_c<NNN>.mp4                    16 frames muxed (not re-rendered);
                                                                    "_c" = 0.25 s "ours" commit steps
  <out>/manifests/simwam/<uuid>_c<NNN>.jpg                        single frame per commit step, "_c"
  <out>/manifests/physicalai_4cam/manifest.parquet                one row per (uuid, "_p" commit step);
  <out>/manifests/physicalai_4cam/frames/<uuid>_p<NNN>/<slot>_<k>.jpg   R1FourCamLoader-format-
                                                                    compatible (symlinks; shared
                                                                    by the R1 four-camera and
                                                                    Alpamayo 1.5 rig rows); "_p"
                                                                    = 0.5 s PhysicalAI commit steps
  <out>/manifests/qwen_drive/<uuid>_p<NNN>/{FRONT,FRONT_LEFT,FRONT_RIGHT}_<k>.jpg  symlinks, "_p"

Runs under ``/mnt/data/carla/venv`` against a listening CARLA server.

  python ncap_bench_render_frames.py --cells /mnt/data/ncap_bench_v1/esmini/cells.json \
      --out /opt/dlami/nvme/ncap_v2/frames
  python ncap_bench_render_frames.py --cells ... --out ... --commit-manifests
  python ncap_bench_render_frames.py --cells ... --emit-qc-subset qc_subset.json
"""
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
from ncap_bench_replay import BLUEPRINTS, choose_spawn, extend  # noqa: E402

SPAWN_RANKS = 8   # #388: how far down choose_spawn's ranking to walk on a blocked spawn
from ncap_bench_r1_frames import RIG as PHYSICALAI_RIG, SLOT_ORDER, X_SHIFT  # noqa: E402

# ---- sliding-commit protocol (spec #278) ----
COMMIT_STEP_S = 0.25          # our own models: every 0.25 s (spec #278)
PHYS_COMMIT_STEP_S = 0.5      # R1 / Alpamayo 1.5 / Qwen-Drive: spec #278 explicitly allows 0.5 s
                              # steps for "external planners with expensive inference"
MIN_LOOKBACK_S = 2.0     # our own 16 @ 8 fps history — the binding constraint on the
                         # first commit step (R1/1.5's 4 @ 10 Hz needs only 0.4 s more;
                         # Qwen-Drive's 1.5 s needs less too) — shared as the start
                         # instant for both commit-step sequences, for simplicity
TIME_TOL_S = 1e-6
IMPACT_MARGIN_S = 1.5    # #278/#280 scoring horizon (impact_s + this); #282: the renderer
                         # never needs a pose past this either, but extend() only extends a
                         # too-short esmini log, never truncates a too-long one -- a no-crash
                         # twin plays for the full SIM_CAP_S=18s (nothing stops it early), so
                         # naively taking max(x) over the whole log asks choose_spawn for a
                         # straight the town does not have (CCRm's 120/130 kph no-crash twins,
                         # up to ~830m of travel, vs Town04's actual longest straight, 710m).
                         # Bounding the spawn-length requirement to impact_s + this fixes it
                         # without touching SIM_CAP_S (the esmini self-test needs the full log).

# ---- dashcam rig (unchanged from v1, rigs/dashcam_rig.json) ----
CAM_W, CAM_H = 1920, 1080
CAM_HFOV_DEG = 75.0
CAM_HEIGHT_M = 1.45
CAM_PITCH_DEG = -3.0
DASHCAM_DT_S = 1.0 / 8.0
DASHCAM_HISTORY = 16
OURS_SIZE = 256
# SimWAM: centre-crop the native 16:9 render to the 1.75:1 aspect its 384x672
# contract needs (1080 * 672/384 = 1890 px wide, 15 px dropped each side),
# THEN resize — no stretch. See rigs/simwam_rig.json.
SIMWAM_SIZE = (672, 384)   # (w, h) for cv2.resize
SIMWAM_CROP_W = round(CAM_H * SIMWAM_SIZE[0] / SIMWAM_SIZE[1])  # 1890

# ---- PhysicalAI rig (unchanged from v1, rigs/physicalai_rig.json) ----
PHYSICALAI_DT_S = 0.1
PHYSICALAI_HISTORY = 4
RENDER_W, RENDER_H = 1152, 640
OUT_W, OUT_H = 576, 320

# ---- Qwen-Drive's 3-cam subset of the PhysicalAI render (rigs/qwen_drive_rig.json) ----
QWEN_SLOT_MAP = {"FRONT": "front_wide", "FRONT_LEFT": "cross_left", "FRONT_RIGHT": "cross_right"}
QWEN_OFFSETS_S = (1.5, 1.0, 0.5, 0.0)
SIMWAM_OFFSETS_S = (0.0,)   # single current frame, no history

SIM_TICK_HZ = 30
SETTLE_TICKS = 2

# ---- per-camera-set offsets (seconds BEFORE the commit step), the single
# source of truth for both what gets rendered and what a manifest reads ----
DASH_OFFSETS_S = tuple(DASHCAM_DT_S * k for k in range(DASHCAM_HISTORY - 1, -1, -1))  # 1.875 .. 0.0
PHYS_R1_OFFSETS_S = tuple(PHYSICALAI_DT_S * k for k in range(PHYSICALAI_HISTORY - 1, -1, -1))  # 0.3..0.0
PHYS_OFFSETS_S = tuple(sorted(set(PHYS_R1_OFFSETS_S) | set(QWEN_OFFSETS_S), reverse=True))


def tkey(t: float) -> int:
    """Microsecond-precision dedup/lookup key — matches the 1e-6 s tolerance."""
    return int(round(t * 1e6))


def dash_wanted_times(commit_steps):
    return [tc - off for tc in commit_steps for off in DASH_OFFSETS_S]


def phys_wanted_times(commit_steps):
    return [tc - off for tc in commit_steps for off in PHYS_OFFSETS_S]


def unique_sorted_times(times):
    """De-duplicate to microsecond precision, ascending. Returns (grid, lookup)
    where ``lookup[tkey(t)] == grid.index(t)`` for every t within TIME_TOL_S."""
    seen = {}
    for t in times:
        seen.setdefault(tkey(t), t)
    keys = sorted(seen)
    grid = [seen[k] for k in keys]
    lookup = {k: i for i, k in enumerate(keys)}
    return grid, lookup


def assert_grid_covers(grid, lookup, wanted_times, tol=TIME_TOL_S, label=""):
    """Every time in ``wanted_times`` must be present in ``grid`` (via
    ``lookup``) within ``tol``. Raises AssertionError otherwise — this is the
    check that would have caught the PhysicalAI grid/commit-step misalignment
    (0.25 s commit steps vs a 0.1 s dense grid, 0.25/0.1 = 2.5)."""
    for w in wanted_times:
        k = tkey(w)
        if k not in lookup:
            raise AssertionError(f"{label}: grid missing wanted time {w!r} (tol {tol}s)")
        got = grid[lookup[k]]
        if abs(got - w) > tol:
            raise AssertionError(f"{label}: wanted {w!r}, nearest grid entry {got!r} "
                                 f"(diff {abs(got - w):.2e}s > tol {tol}s)")


def pair_id(uuid):
    """uuid minus its trailing "-crash"/"-nocrash" twin tag -- the pair's own
    identity (#282: the full catalogue's uuids carry overlap/lighting/second-
    speed tags too, e.g. "ncap-ccrs-30kph-ov50-crash"; only the last token is
    the twin tag)."""
    return uuid.rsplit("-", 1)[0]


def commit_steps_for(impact_s, step_s=COMMIT_STEP_S):
    n = int(math.floor((impact_s - MIN_LOOKBACK_S) / step_s + 1e-9))
    return [round(MIN_LOOKBACK_S + k * step_s, 6) for k in range(n + 1)]


def qc_subset(cells):
    """Default QC-video-subset rule (spec #278: 'one speed per scenario
    kind'): the lowest catalogue ``ego_kph`` for each scenario. Returns a
    sorted list of uuids (both twins of every kept pair)."""
    by_scenario = {}
    for c in cells:
        by_scenario.setdefault(c["scenario"], set()).add(c["ego_kph"])
    keep_speed = {s: min(speeds) for s, speeds in by_scenario.items()}
    return sorted(c["uuid"] for c in cells if c["ego_kph"] == keep_speed[c["scenario"]])


# ---- #381: rendering on Vector's own OpenDRIVE (junction families) ----
# On an xodr world built by ``generate_opendrive_world`` the scenario frame IS
# the map frame: esmini simulated the scenario on this exact road file, so an
# actor's esmini pose is its map pose and placement is a rigid transform.
# CARLA is left-handed (UE): OpenDRIVE (x, y, heading) -> CARLA (x, -y, -yaw).
# ``lane_tf_factory`` below (Frenet projection onto one Town04 lane) is what
# #367 found breaks on a turning ego -- s stops being monotonic -- and it
# keeps serving the straight-road families untouched.
XODR_GEN = dict(vertex_distance=2.0, max_road_length=50.0, wall_height=0.0,
                additional_width=0.6, smooth_junctions=True,
                enable_mesh_visibility=True, enable_pedestrian_navigation=False)
XODR_ON_ROAD_TOL_M = 0.6   # first ego pose must sit on a driving lane this close to its centre


def world_tf_factory(carla, dx=0.0, dy=0.0):
    """Rigid esmini->CARLA transform, with ``lane_tf``'s (s, lat, dyaw) call
    signature so ``spawn_entities``/``place_factory`` need no branch: callers
    pass absolute esmini x, y, yaw (x0 = y0 = yaw_road = 0). ``dx``/``dy`` is
    a CARLA-frame translation applied to every actor alike (see
    ``snap_to_lane``); zero on a cell's own road file."""
    def world_tf(x, y, yaw_rad):
        return carla.Transform(carla.Location(x=float(x) + dx, y=-float(y) + dy, z=0.0),
                               carla.Rotation(yaw=-math.degrees(float(yaw_rad))))
    return world_tf


def snap_to_lane(carla, world, tf):
    """Translation that puts ``tf`` on the nearest driving-lane centre. Only
    for ``--force-xodr`` with ``--snap-lane``: a scenario simulated on one road
    file (Vector's straight pad is a 28 m lane, ego at its centre 14 m from the
    reference line) transplanted onto another (the Roadmarks variant has 3.5 m
    lanes). Every actor is shifted by the same vector, so the relative geometry
    the scorer sees is untouched; only where the road paint falls changes."""
    wp = world.get_map().get_waypoint(tf.location, project_to_road=True,
                                      lane_type=carla.LaneType.Driving)
    if wp is None:
        raise RuntimeError("snap_to_lane: no driving lane anywhere near the ego")
    return wp.transform.location.x - tf.location.x, wp.transform.location.y - tf.location.y


def xodr_junction_centre(xodr_path):
    """Centre of the one junction in a Vector NCAP xodr: the mean of every
    approach road's junction-side end point (X-Intersection: (261.5, 0))."""
    import xml.etree.ElementTree as ET
    root = ET.parse(str(xodr_path)).getroot()
    pts = []
    for road in root.findall("road"):
        if road.get("junction") != "-1":
            continue
        link = road.find("link")
        pred = link.find("predecessor") if link is not None else None
        succ = link.find("successor") if link is not None else None
        g = road.find("planView").findall("geometry")
        if succ is not None and succ.get("elementType") == "junction":
            last = g[-1]
            x, y, h, L = (float(last.get(k)) for k in ("x", "y", "hdg", "length"))
            pts.append((x + L * math.cos(h), y + L * math.sin(h)))
        elif pred is not None and pred.get("elementType") == "junction":
            pts.append((float(g[0].get("x")), float(g[0].get("y"))))
    if len(pts) < 3:
        raise RuntimeError(f"{xodr_path}: found {len(pts)} junction approach roads, expected >= 3")
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def town_junction_centre(carla, world, junction_id):
    """Where the town junction's road centrelines cross, from the map API:
    for each approach, the midpoint between the two inner lanes is a point on
    the centreline; two perpendicular approaches give the crossing."""
    amap = world.get_map()
    lines = {}
    junction = None
    for wp in amap.generate_waypoints(5.0):
        if wp.is_junction and wp.get_junction().id == junction_id:
            junction = wp.get_junction()
            break
    if junction is None:
        raise RuntimeError(f"junction {junction_id} not in {amap.name}")
    for a, _ in junction.get_waypoints(carla.LaneType.Driving):
        prev = a.previous(2.0)
        if not prev or prev[0].is_junction or abs(prev[0].lane_id) != 1:
            continue
        e = prev[0]
        opp = e.get_left_lane()
        if opp is None or opp.lane_id * e.lane_id > 0:
            continue
        mid = (e.transform.location + opp.transform.location) * 0.5
        hd = round(e.transform.rotation.yaw / 45) * 45 % 360
        lines[hd] = (mid.x, mid.y, math.radians(e.transform.rotation.yaw))
    perp = [(a, b) for a in lines for b in lines if (b - a) % 360 == 90]
    if not perp:
        raise RuntimeError(f"junction {junction_id}: no two perpendicular approaches found ({sorted(lines)})")
    (x1, y1, t1), (x2, y2, t2) = lines[perp[0][0]], lines[perp[0][1]]
    d1, d2 = (math.cos(t1), math.sin(t1)), (math.cos(t2), math.sin(t2))
    den = d1[0] * d2[1] - d1[1] * d2[0]
    s_ = ((x2 - x1) * d2[1] - (y2 - y1) * d2[0]) / den
    return x1 + s_ * d1[0], y1 + s_ * d1[1], sorted(lines)


def anchor_tf_factory(carla, scen_centre, town_centre, phi_deg, dx=0.0, dy=0.0):
    """Rigid esmini->CARLA transform that lands Vector's junction on a town
    junction: translate the scenario so its junction centre is the origin,
    flip y (left-handed CARLA), rotate by ``phi_deg`` (which town arm the ego
    approaches on), translate to the town junction centre. Same call signature
    as ``lane_tf``; callers pass absolute esmini x, y, yaw."""
    cx, cy = scen_centre
    tx, ty = town_centre
    ph = math.radians(phi_deg)
    cph, sph = math.cos(ph), math.sin(ph)

    def anchor_tf(x, y, yaw_rad):
        px, py = float(x) - cx, -(float(y) - cy)
        rx, ry = px * cph - py * sph, px * sph + py * cph
        return carla.Transform(carla.Location(x=tx + rx + dx, y=ty + ry + dy, z=0.0),
                               carla.Rotation(yaw=-math.degrees(float(yaw_rad)) + phi_deg))
    anchor_tf.snapped = lambda ddx, ddy: anchor_tf_factory(carla, scen_centre, town_centre, phi_deg,
                                                           dx + ddx, dy + ddy)
    return anchor_tf


def parse_anchor(spec):
    """``TOWN:JUNCTION_ID:EGO_ARM_HEADING_DEG`` -> (town, id, heading)."""
    town, jid, hd = spec.split(":")
    return town, int(jid), float(hd)


def freeze_lights_green(carla, world):
    """Junction cells drive through a signalised town junction; the scenario
    has no lights, so every light is green and frozen for the whole render."""
    n = 0
    for tl in world.get_actors().filter("traffic.traffic_light"):
        tl.set_state(carla.TrafficLightState.Green)
        tl.freeze(True)
        n += 1
    return n


def map_key_for(c, town, force_xodr=None, anchor=None):
    """Which CARLA map a cell renders on: ``("xodr", path)`` or ``("town", name)``.
    Cells carry ``render_map`` + ``xodr`` from ``ncap_bench_twins.py`` (#381);
    older cells.json entries have neither and render on the town, as before.
    ``force_xodr`` overrides every cell -- the #367 domain control renders an
    already-working Town04 family on the straight-road xodr to measure the
    visual-domain shift before any junction row is trusted."""
    if force_xodr:
        return ("xodr", str(force_xodr))
    if c.get("render_map") == "xodr":
        return ("xodr", c["xodr"])
    if c.get("render_map") == "junction":
        if not anchor:
            raise SystemExit(f"{c['uuid']}: a junction cell needs --junction-anchor TOWN:ID:HEADING")
        return ("town", anchor[0])
    return ("town", town)


def ensure_map(carla, client, world, current, key):
    """Load ``key`` only if it differs from ``current`` -- repeated
    ``load_world`` calls segfault the server (carla-physics-on-ncap). Returns
    (world, key)."""
    if key == current:
        return world, current
    if key[0] == "town":
        world = client.load_world(key[1])
    else:
        xodr = Path(key[1]).read_text()
        client.generate_opendrive_world(xodr, carla.OpendriveGenerationParameters(**XODR_GEN))
        # Every generated map is named "OpenDriveMap", and the client caches a
        # Map by name -- so re-fetch the world and prove the OpenDRIVE it holds
        # is the file just sent, or a second xodr in one session renders on
        # the first one's road (seen on the #381 domain control).
        world = client.get_world()
        held = world.get_map().to_opendrive()
        want = _xodr_header_name(xodr)
        if want and want != _xodr_header_name(held):
            raise RuntimeError(f"CARLA holds OpenDRIVE {_xodr_header_name(held)!r} after loading {want!r}")
    print(f"[map] loaded {key[0]} {key[1]}", flush=True)
    return world, key


def _xodr_header_name(xodr_text):
    import re
    m = re.search(r'<header[^>]*\sname="([^"]*)"', xodr_text)
    return m.group(1) if m else None


def assert_on_road(carla, world, tf, label="", anchored=False):
    """The one check that catches a wrong handedness or origin: the ego's first
    pose must land on a driving lane, near its centre, heading along it.

    ``anchored`` (a junction cell on a town junction, #381): the town's arms
    are shorter than Vector's 250 m, so a fast ego legitimately starts inside
    the *previous* junction of the grid, where the nearest lane heading is the
    cross street's. There the check only refuses a pose far from any asphalt;
    the off-lane distance is returned for the record."""
    wp = world.get_map().get_waypoint(tf.location, project_to_road=True,
                                      lane_type=carla.LaneType.Driving)
    if wp is None:
        raise RuntimeError(f"{label}: ego spawn {tf.location} is off every driving lane")
    d = tf.location.distance(wp.transform.location)
    dyaw = abs((tf.rotation.yaw - wp.transform.rotation.yaw + 180.0) % 360.0 - 180.0)
    if anchored and (wp.is_junction or d <= XODR_ON_ROAD_TOL_M):
        if wp.is_junction:
            print(f"[{label}] ego starts inside a junction ({d:.2f} m from a lane centre); arm shorter "
                  f"than the approach", flush=True)
        return d, dyaw
    if d > XODR_ON_ROAD_TOL_M or dyaw > 10.0:
        raise RuntimeError(f"{label}: ego spawn is {d:.2f} m from the lane centre, "
                           f"{dyaw:.1f} deg off the lane heading -- frame convention wrong?")
    return d, dyaw


def lane_tf_factory(carla, wp0, x0, y0, yaw_road):
    def lane_tf(s, lat, dyaw_rad):
        wp = wp0 if s < 0.05 else wp0.next(float(s))[0]
        tf = wp.transform
        right = tf.get_right_vector()
        loc = tf.location + carla.Location(x=-right.x * lat, y=-right.y * lat, z=0.0)
        rot = carla.Rotation(pitch=tf.rotation.pitch, roll=tf.rotation.roll,
                             yaw=tf.rotation.yaw - math.degrees(dyaw_rad))
        return carla.Transform(loc, rot)
    return lane_tf


AIRBORNE_SPAWN_Z = 30.0   # #381: anchored cells spawn actors in the air, clear of static meshes


def spawn_entities(carla, world, bp_lib, ents, c, x0, y0, yaw_road, lane_tf, actors, airborne=False):
    """``actors`` is the caller's dict, mutated in place as each entity spawns
    — so a mid-loop exception (a bad blueprint, a failed spawn) still leaves
    every actor spawned so far in the caller's dict for its `finally` cleanup
    to destroy, instead of only appearing there on a full successful return."""
    entries = {m["name"]: m["entry"] for m in c["entities"]}
    boff, ground = {}, {}
    for name, e in ents.items():
        bpn = BLUEPRINTS[entries.get(name, "NCAP_GlobalVehicleTarget")]
        tf = lane_tf(e["x"][0] - x0, e["y"][0] - y0, e["yaw"][0] - yaw_road)
        tf.location.z += 1.0 if bpn.startswith("walker") else 0.3
        if airborne:
            # #381: on a town junction the oncoming target starts 100-180 m out,
            # past the end of a 60 m arm and inside the next block's buildings.
            # spawn_actor refuses a spawn that overlaps static geometry;
            # set_transform (place(), first frame) does not. Physics and
            # gravity are off, so the actor waits in the air until placed.
            tf.location.z += AIRBORNE_SPAWN_Z
        # #282: every window reuses the one spawn point choose_spawn always
        # picks; at high spawn/destroy churn CARLA's broadphase can report a
        # transient "collision at spawn position" against a just-destroyed
        # actor's not-yet-cleared shape. Retry with a few extra ticks before
        # giving up -- cheap, and the failure mode is exactly this residue,
        # not a real occupied position (nothing else is ever placed here).
        for attempt in range(4):
            try:
                actor = world.spawn_actor(bp_lib.find(bpn), tf)
                break
            except RuntimeError as e_spawn:
                if "collision" not in str(e_spawn).lower() or attempt == 3:
                    raise
                for _ in range(10):
                    world.tick()
        actor.set_simulate_physics(False)
        try:
            actor.set_enable_gravity(False)
        except AttributeError:
            pass  # older CARLA python API without this call; simulate_physics(False) already covers it
        actors[name] = actor
    world.tick()
    for name, actor in actors.items():
        bb = actor.bounding_box
        boff[name] = bb.location
        ground[name] = bb.extent.z - bb.location.z
    return boff, ground


def place_factory(carla, ents, lane_tf, actors, boff, ground, x0, y0, yaw_road):
    def place(name, e, i):
        tf = lane_tf(e["x"][i] - x0, e["y"][i] - y0, e["yaw"][i] - yaw_road)
        fwd = tf.get_forward_vector(); o = boff[name]
        tf.location = tf.location - carla.Location(x=fwd.x * o.x, y=fwd.y * o.x, z=0.0)
        tf.location.z += ground[name] + 0.05
        actors[name].set_transform(tf)
        if name != "Ego" and not actors[name].type_id.startswith("walker"):
            braking = i >= 5 and e["speed"][i] < e["speed"][i - 5] - 0.05
            st = carla.VehicleLightState.Brake if braking else carla.VehicleLightState.NONE
            try:
                actors[name].set_light_state(carla.VehicleLightState(st))
            except RuntimeError:
                pass  # #282: some two-wheeler blueprints (bicycle/motorcycle) have no brake light
    return place


def esmini_row_idx(t, times):
    """Nearest esmini CSV row (10 ms log) for each real-world render
    timestamp — an unavoidable, negligible (<=5 ms) approximation of where to
    place actors, distinct from the exact camera-set frame-selection grids
    above (which must never snap)."""
    return np.searchsorted(t, times).clip(0, len(t) - 1)


def to_simwam_frame(arr, cv2):
    h, w = arr.shape[:2]
    x0 = (w - SIMWAM_CROP_W) // 2
    cropped = arr[:, x0:x0 + SIMWAM_CROP_W]
    return cv2.resize(cropped, SIMWAM_SIZE, interpolation=cv2.INTER_AREA)


DASHCAM_HFOV_OVERRIDE = None   # #382 rig experiment: set from --dashcam-hfov; None = the frozen 75 deg rig
DASHCAM_SENSOR_W_OVERRIDE = None  # #445 rig experiment: set from --dashcam-wide; None = the frozen 1920

# #445: the frozen rig's focal length in pixels. CARLA derives focal length from
# image_size_x and fov together, so widening the lens alone widens BOTH FOVs and
# drops the horizon far enough to bring the ego's own bonnet into frame. Holding
# this constant and widening the sensor instead buys horizontal coverage at an
# unchanged vertical FOV: the target keeps its full height in the 256-space and
# no bonnet appears.
BASE_F_PX = (CAM_W / 2.0) / math.tan(math.radians(CAM_HFOV_DEG) / 2.0)


def wide_sensor_w(hfov_deg: float) -> int:
    """Sensor width that reaches ``hfov_deg`` at the frozen focal length."""
    return int(round(2.0 * BASE_F_PX * math.tan(math.radians(hfov_deg) / 2.0) / 2.0) * 2)


def render_dashcam_pass(carla, world, bp_lib, actors, place, ents, t, grid, out_dir):
    import cv2
    cam_w = DASHCAM_SENSOR_W_OVERRIDE or CAM_W
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(cam_w)); cam_bp.set_attribute("image_size_y", str(CAM_H))
    cam_bp.set_attribute("fov", str(DASHCAM_HFOV_OVERRIDE or CAM_HFOV_DEG)); cam_bp.set_attribute("sensor_tick", "0.0")
    cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.5, z=CAM_HEIGHT_M),
                                                    carla.Rotation(pitch=CAM_PITCH_DEG)),
                            attach_to=actors["Ego"])
    q = queue.Queue(); cam.listen(q.put)
    try:
        (out_dir / "dashcam").mkdir(parents=True, exist_ok=True)
        (out_dir / "dashcam_256").mkdir(parents=True, exist_ok=True)
        (out_dir / "simwam_384x672").mkdir(parents=True, exist_ok=True)
        idx = esmini_row_idx(t, np.asarray(grid))
        paths = []
        for k, i in enumerate(idx):
            for _ in range(SETTLE_TICKS if k == 0 else 1):
                for n, e in ents.items():
                    place(n, e, i)
                frame_no = world.tick()
                while True:
                    img = q.get(timeout=10.0)
                    if img.frame >= frame_no:
                        break
            arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(CAM_H, cam_w, 4)[:, :, :3]
            rel = f"dashcam/f_{k:04d}.jpg"
            cv2.imwrite(str(out_dir / rel), arr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out_dir / f"dashcam_256/f_{k:04d}.jpg"),
                        cv2.resize(arr, (OURS_SIZE, OURS_SIZE), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            if DASHCAM_SENSOR_W_OVERRIDE is None:
                # SimWAM's crop is defined against the frozen 1920-wide sensor; on a
                # widened one the same crop is a different lens, so don't write a file
                # that claims to be SimWAM's contract.
                cv2.imwrite(str(out_dir / f"simwam_384x672/f_{k:04d}.jpg"),
                            to_simwam_frame(arr, cv2), [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths.append(rel)
        return paths
    finally:
        for fn in (cam.stop, cam.destroy):
            try:
                fn()
            except Exception:
                pass


# ---- #445 cylindrical dashcam: three narrow cameras stitched, not one wide lens ----
DASHCAM_CYL_HFOV = None     # set from --dashcam-cyl; None = no cylindrical pass
CYL_SUB_HFOV_DEG = 60.0     # per sub-camera; three of them, Qwen's rig shape
CYL_SUB_OVERLAP_DEG = 10.0  # seam margin, so no output column falls off a sub-camera's edge


def cyl_sub_yaws(hfov_deg: float, sub_hfov_deg: float = None, overlap_deg: float = None):
    """Yaw offsets (deg, positive RIGHT) of the sub-cameras covering ``hfov_deg``.

    Right-positive to match the bearing ``cyl_remap`` computes and CARLA's own
    yaw, so a sub-camera's pixels land on the side of the panorama they came
    from. Left-positive here mirrors every pane.

    A rectilinear camera spends its pixels at the edges (``u = f*tan(theta)``),
    which is why one wide lens starves the centre. Several narrow ones at the
    frozen focal length spend them evenly, and the stitch is what the model is
    fed. Three at +-(hfov/2 - sub/2) reach the full span with overlap to spare.
    """
    sub = CYL_SUB_HFOV_DEG if sub_hfov_deg is None else sub_hfov_deg
    ov = CYL_SUB_OVERLAP_DEG if overlap_deg is None else overlap_deg
    step = hfov_deg / 2.0 - sub / 2.0 + ov / 2.0
    return (step, 0.0, -step)


def cyl_sub_h(hfov_deg: float, out_h: int, sub_hfov_deg: float = None,
               overlap_deg: float = None) -> int:
    """Sub-camera height that contains every ray the cylinder asks it for.

    A cylindrical output row is the ray's vertical tangent about its horizontal
    *distance*; a rectilinear sub-camera row is the tangent about its own
    optical axis. Off that axis the two differ by ``1/cos(theta - yaw)``, so the
    corners of a sub-camera's columns need rows a 1080-tall frame does not
    contain -- 3.1% of the output at 150 deg. Taller here changes nothing about
    the output's vertical field; it only stops the corners being clipped.
    """
    yaws = cyl_sub_yaws(hfov_deg, sub_hfov_deg, overlap_deg)
    half = math.radians(hfov_deg) / 2.0
    # widest bearing any sub-camera is asked to serve, given nearest-yaw selection
    worst = max(min(abs(th - math.radians(y)) for y in yaws)
                for th in (half, -half, 0.0, *[math.radians(y) for y in yaws]))
    worst = max(worst, half - max(abs(math.radians(y)) for y in yaws))
    f_v = (out_h / 2.0) / (CAM_H / 2.0) * BASE_F_PX
    half_h = BASE_F_PX * ((out_h / 2.0) / f_v) / math.cos(worst)
    return int(math.ceil(half_h * 2.0 * 1.02 / 16.0) * 16)


def cyl_sub_w(sub_hfov_deg: float = None) -> int:
    """Sub-camera width that renders ``sub_hfov_deg`` at the frozen focal length."""
    sub = CYL_SUB_HFOV_DEG if sub_hfov_deg is None else sub_hfov_deg
    return int(round(2.0 * BASE_F_PX * math.tan(math.radians(sub) / 2.0) / 2.0) * 2)


def cyl_remap(hfov_deg: float, sub_w: int, out_wh, sub_h: int, sub_hfov_deg: float = None,
              overlap_deg: float = None):
    """Per-output-pixel (sub-camera index, u, v) maps for the cylindrical stitch.

    Built once and reused for every frame: the mapping is a property of the rig,
    not of the scene. Output column is proportional to bearing (``u = f*theta``)
    and output row to the ray's vertical tangent about the horizontal distance,
    which is exactly the projection ``ncap_bench_hfov_sweep --mode cylindrical``
    measures.
    """
    import cv2
    out_w, out_h = out_wh
    yaws = cyl_sub_yaws(hfov_deg, sub_hfov_deg, overlap_deg)
    half = math.radians(hfov_deg) / 2.0
    f_cyl = (out_w / 2.0) / half                      # px per radian of bearing
    f_v = (out_h / 2.0) / (CAM_H / 2.0) * BASE_F_PX   # vertical, frozen focal length
    sub_f = (sub_w / 2.0) / math.tan(
        math.radians(CYL_SUB_HFOV_DEG if sub_hfov_deg is None else sub_hfov_deg) / 2.0)

    u = (np.arange(out_w) - out_w / 2.0)[None, :]
    v = (np.arange(out_h) - out_h / 2.0)[:, None]
    th = u / f_cyl                                    # bearing, radians, + = right (CARLA yaw sign)
    # unit ray in camera axes, rho = 1 in the horizontal plane
    xc = np.broadcast_to(np.sin(th), (out_h, out_w))
    zc = np.broadcast_to(np.cos(th), (out_h, out_w))
    yc = np.broadcast_to(v / f_v, (out_h, out_w))

    # nearest sub-camera by bearing; ties impossible for three distinct yaws
    yaw_r = np.array([math.radians(y) for y in yaws])
    which = np.argmin(np.abs(th[0][None, :] - yaw_r[:, None]), axis=0)
    which = np.broadcast_to(which[None, :], (out_h, out_w))

    maps = []
    for k, y in enumerate(yaws):
        c, sn = math.cos(math.radians(y)), math.sin(math.radians(y))
        # rotate the ray into sub-camera k's frame (its optical axis is at yaw y)
        xk = xc * c - zc * sn
        zk = xc * sn + zc * c
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = (sub_w / 2.0 + sub_f * xk / zk).astype(np.float32)
            mv = (sub_h / 2.0 + sub_f * yc / zk).astype(np.float32)
        mu[zk <= 0] = -1.0
        mv[zk <= 0] = -1.0
        maps.append((mu, mv))
    return yaws, which, maps, sub_f


def render_dashcam_cyl_pass(carla, world, bp_lib, actors, place, ents, t, grid, out_dir):
    """The dashcam pass again, as a stitch of narrow cameras rather than one lens.

    Writes ``dashcam_cyl_256`` beside the frozen rig's own directories. Nothing
    else reads it yet: it is a diagnostic rig (#445), not a published one.
    """
    import cv2
    hfov = DASHCAM_CYL_HFOV
    sub_w = cyl_sub_w()
    sub_h = cyl_sub_h(hfov, OURS_SIZE)
    yaws, which, maps, _ = cyl_remap(hfov, sub_w, (OURS_SIZE, OURS_SIZE), sub_h)
    cams, qs = [], []
    try:
        for y in yaws:
            bp = bp_lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(sub_w)); bp.set_attribute("image_size_y", str(sub_h))
            bp.set_attribute("fov", str(CYL_SUB_HFOV_DEG)); bp.set_attribute("sensor_tick", "0.0")
            tf = carla.Transform(carla.Location(x=1.5, z=CAM_HEIGHT_M),
                                 carla.Rotation(pitch=CAM_PITCH_DEG, yaw=y))
            cam = world.spawn_actor(bp, tf, attach_to=actors["Ego"])
            q = queue.Queue(); cam.listen(q.put)
            cams.append(cam); qs.append(q)

        (out_dir / "dashcam_cyl_256").mkdir(parents=True, exist_ok=True)
        idx = esmini_row_idx(t, np.asarray(grid))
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
            cv2.imwrite(str(out_dir / f"dashcam_cyl_256/f_{k:04d}.jpg"), pano,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
    finally:
        for cam in cams:
            for fn in (cam.stop, cam.destroy):
                try:
                    fn()
                except Exception:
                    pass


def render_physicalai_pass(carla, world, bp_lib, actors, place, ents, t, grid, out_dir):
    import cv2
    cams, qs = {}, {}
    try:
        for slot in SLOT_ORDER:
            x, y_left, z, yaw_left, hfov = PHYSICALAI_RIG[slot]
            bp = bp_lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(RENDER_W)); bp.set_attribute("image_size_y", str(RENDER_H))
            bp.set_attribute("fov", str(hfov)); bp.set_attribute("sensor_tick", "0.0")
            tf = carla.Transform(carla.Location(x=x + X_SHIFT, y=-y_left, z=z), carla.Rotation(yaw=-yaw_left))
            cam = world.spawn_actor(bp, tf, attach_to=actors["Ego"])
            q = queue.Queue(); cam.listen(q.put)
            cams[slot], qs[slot] = cam, q
            (out_dir / "physicalai" / slot).mkdir(parents=True, exist_ok=True)
        idx = esmini_row_idx(t, np.asarray(grid))
        paths = {slot: [] for slot in SLOT_ORDER}
        for k, i in enumerate(idx):
            for _ in range(SETTLE_TICKS if k == 0 else 1):
                for n, e in ents.items():
                    place(n, e, i)
                frame_no = world.tick()
                imgs = {}
                for slot in SLOT_ORDER:
                    while True:
                        img = qs[slot].get(timeout=10.0)
                        if img.frame >= frame_no:
                            imgs[slot] = img
                            break
            for slot in SLOT_ORDER:
                arr = np.frombuffer(imgs[slot].raw_data, dtype=np.uint8).reshape(RENDER_H, RENDER_W, 4)[:, :, :3]
                small = cv2.resize(arr, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
                rel = f"physicalai/{slot}/f_{k:04d}.jpg"
                cv2.imwrite(str(out_dir / rel), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
                paths[slot].append(rel)
        return paths
    finally:
        for cam in cams.values():
            for fn in (cam.stop, cam.destroy):
                try:
                    fn()
                except Exception:
                    pass


def build_ego_pose_at(t, ego, ts, synth):
    """(N,) times -> (N, 7) world-frame ego poses [x, y, 0, qx, qy, qz, qw]."""
    x = np.interp(ts, t, ego["x"]); y = np.interp(ts, t, ego["y"])
    yaw = np.interp(ts, t, np.unwrap(ego["yaw"]))
    pose = np.zeros((len(ts), 7))
    pose[:, 0] = x; pose[:, 1] = y
    pose[:, 3:7] = synth.yaw_to_quat(yaw)
    return pose


def _symlink(root, rel_link, target_abs):
    import os
    link = root / rel_link
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(Path(os.path.relpath(target_abs, link.parent)))


def build_commit_manifests(out: Path, cells, impact, cells_path, only=None):
    """Post-process, GPU-free: turn the two rendered camera passes into a
    per-commit-step manifest for every model row. Reads ``frames/<uuid>/grid.json``
    written by the render passes above; no CARLA connection needed. Every
    frame selected here is an EXACT match (asserted) against a rendered
    timestamp — no nearest-neighbour snapping.
    """
    import cv2
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(Path(__file__).parent))
    import crash_bench_synth_windows as synth  # noqa: E402

    r1_root = out / "manifests" / "physicalai_4cam"
    qwen_root = out / "manifests" / "qwen_drive"
    simwam_root = out / "manifests" / "simwam"
    ours_root = out / "manifests" / "ours_clips"
    for d in (r1_root, qwen_root, simwam_root, ours_root):
        d.mkdir(parents=True, exist_ok=True)

    r1_rows = []
    for c in cells:
        uuid = c["uuid"]
        if only and uuid not in only:
            continue
        grid_path = out / "frames" / uuid / "grid.json"
        if not grid_path.exists():
            print(f"[commit-manifests] {uuid}: no rendered frames, skip", flush=True)
            continue
        g = json.loads(grid_path.read_text())
        dash_grid = g["dash_grid"]; phys_grid = g["phys_grid"]
        commit_steps_ours = g["commit_steps_ours"]; commit_steps_phys = g["commit_steps_phys"]

        # Re-derive and assert coverage from grid.json alone (a corrupted or
        # hand-edited grid file must fail here too, not just at render time).
        _, dash_lookup = unique_sorted_times(dash_grid)
        _, phys_lookup = unique_sorted_times(phys_grid)
        assert_grid_covers(dash_grid, dash_lookup, dash_wanted_times(commit_steps_ours), label=f"{uuid} dashcam")
        assert_grid_covers(phys_grid, phys_lookup, phys_wanted_times(commit_steps_phys), label=f"{uuid} physicalai")

        t, ents = read_esmini_csv(resolve_csv(c, cells_path))
        t, ents = extend(t, ents, max(commit_steps_ours + commit_steps_phys) + synth.N_FUTURE * synth.POSE_DT + 1.0)
        ego = ents["Ego"]

        win_dir = out / "frames" / uuid

        # ---- our own models + SimWAM: keyed by the 0.25 s "_c" commit steps ----
        for ci, t_commit in enumerate(commit_steps_ours):
            tag = f"{uuid}_c{ci:03d}"

            # ---- ours: mux 16 dashcam_256 frames @ 8 fps ending at t_commit ----
            didx = [dash_lookup[tkey(t_commit - off)] for off in DASH_OFFSETS_S]
            mp4 = ours_root / f"{tag}.mp4"
            vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8, (OURS_SIZE, OURS_SIZE))
            for di in didx:
                fr = cv2.imread(str(win_dir / f"dashcam_256/f_{di:04d}.jpg"))
                vw.write(fr)
            vw.release()

            # ---- simwam: single dashcam_384x672 frame at t_commit ----
            si = dash_lookup[tkey(t_commit - SIMWAM_OFFSETS_S[0])]
            _symlink(simwam_root, f"{tag}.jpg", (win_dir / f"simwam_384x672/f_{si:04d}.jpg").resolve())

        # ---- R1/1.5 + Qwen-Drive: keyed by the 0.5 s "_p" commit steps (spec #278) ----
        for ci, t_commit in enumerate(commit_steps_phys):
            tag = f"{uuid}_p{ci:03d}"

            # ---- physicalai 4cam (R1 four-cam + Alpamayo 1.5, shared rig): symlink layout ----
            pidx = [phys_lookup[tkey(t_commit - off)] for off in PHYS_R1_OFFSETS_S]
            present = build_ego_pose_at(
                t, ego, t_commit - synth.POSE_DT * np.arange(synth.N_PRESENT - 1, -1, -1), synth)
            future = build_ego_pose_at(
                t, ego, t_commit + synth.POSE_DT * np.arange(1, synth.N_FUTURE + 1), synth)
            frame_paths = []
            for slot in SLOT_ORDER:
                for k, pi in enumerate(pidx):
                    rel = f"frames/{tag}/{slot}_{k}.jpg"
                    _symlink(r1_root, rel, (win_dir / f"physicalai/{slot}/f_{pi:04d}.jpg").resolve())
                    frame_paths.append(rel)
            r1_rows.append(dict(uuid=tag, window_idx=ci, frame_paths=frame_paths,
                                present_pose_ego=present.tolist(), future_pose_ego=future.tolist(),
                                commit_time_s=t_commit, commit_step_s=PHYS_COMMIT_STEP_S, source_uuid=uuid))

            # ---- qwen-drive: 3-of-4 slots at its own 0.5 s-spaced offsets ----
            for label, slot in QWEN_SLOT_MAP.items():
                qidx = [phys_lookup[tkey(t_commit - off)] for off in QWEN_OFFSETS_S]
                for k, qi in enumerate(qidx):
                    _symlink(qwen_root, f"{tag}/{label}_{k}.jpg",
                             (win_dir / f"physicalai/{slot}/f_{qi:04d}.jpg").resolve())
        print(f"[commit-manifests] {uuid}: {len(commit_steps_ours)} ours + "
             f"{len(commit_steps_phys)} phys commit steps", flush=True)

    pq.write_table(pa.Table.from_pylist(r1_rows), r1_root / "manifest.parquet")
    pd.DataFrame([{"uuid": r["uuid"], "window_idx": r["window_idx"]} for r in r1_rows]).to_csv(
        r1_root / "windows.csv", index=False)
    print(f"[commit-manifests] {len(r1_rows)} (uuid, commit_step) rows -> {r1_root}", flush=True)


def render_one_window(carla, world, bp_lib, c, dash_grid, phys_grid, win_out, cells_path, impact_s,
                      spawn_rank=0, on_xodr=False, snap_lane=False, anchor_tf=None):
    """Spawn, render both passes, and guarantee actor/sensor cleanup even on
    an exception (queue timeout, KeyboardInterrupt, ...). Returns the timing
    row; does not touch ``world``'s synchronous-mode settings (the caller's
    job, reset once for the whole run in a `finally`)."""
    t, ents = read_esmini_csv(resolve_csv(c, cells_path))
    t, ents = extend(t, ents, max(dash_grid[-1], phys_grid[-1]) + 0.5)
    ego = ents["Ego"]
    if anchor_tf is not None:
        # #381: junction cell on a town junction; rigid, no spawn search.
        x0 = y0 = yaw_road = 0.0
        lane_tf = anchor_tf
        # The town centre from inner-lane midpoints is good to ~1 m, which is
        # more than the on-road tolerance on some junctions (1574: 1.1 m).
        # Snap the whole scenario laterally so the ego's first pose is on its
        # lane centre; every actor moves by the same vector.
        first = lane_tf(ego["x"][0], ego["y"][0], ego["yaw"][0])
        dx, dy = snap_to_lane(carla, world, first)
        if math.hypot(dx, dy) > 2.0:
            raise RuntimeError(f"{c['uuid']}: anchor snap of {math.hypot(dx, dy):.2f} m is not a centreline "
                               f"error -- wrong arm or wrong junction?")
        lane_tf = anchor_tf.snapped(dx, dy)
        print(f"[{c['uuid']}] anchor snapped by ({dx:.2f}, {dy:.2f}) m", flush=True)
        assert_on_road(carla, world, lane_tf(ego["x"][0], ego["y"][0], ego["yaw"][0]), label=c["uuid"],
                       anchored=True)
        sp = lane_tf(ego["x"][0], ego["y"][0], ego["yaw"][0])
    elif on_xodr:
        # #381: scenario frame == map frame; no spawn search, no projection.
        x0 = y0 = yaw_road = 0.0
        lane_tf = world_tf_factory(carla)
        if snap_lane:
            dx, dy = snap_to_lane(carla, world, lane_tf(ego["x"][0], ego["y"][0], ego["yaw"][0]))
            lane_tf = world_tf_factory(carla, dx, dy)
            print(f"[{c['uuid']}] snapped to lane by ({dx:.2f}, {dy:.2f}) m", flush=True)
        assert_on_road(carla, world, lane_tf(ego["x"][0], ego["y"][0], ego["yaw"][0]), label=c["uuid"])
        sp = lane_tf(ego["x"][0], ego["y"][0], ego["yaw"][0])
    else:
        x0, y0, yaw_road = ego["x"][0], ego["y"][0], float(ego["yaw"][0])
        # #282: bound the spawn-length requirement to the scoring horizon
        # (impact_s + IMPACT_MARGIN_S), not the full (possibly SIM_CAP_S=18s-long)
        # esmini log -- see IMPACT_MARGIN_S's comment.
        cap_t = impact_s + IMPACT_MARGIN_S
        mask = t <= cap_t + 1e-6
        s_max = max(e["x"][mask].max() for e in ents.values()) - x0
        sp, wp0, straight, kerb = choose_spawn(world, s_max + 20, rank=spawn_rank)
        lane_tf = lane_tf_factory(carla, wp0, x0, y0, yaw_road)

    actors = {}   # mutated in place by spawn_entities as each actor spawns —
                  # see its docstring — so this `finally` sees a partial spawn too
    try:
        boff, ground = spawn_entities(carla, world, bp_lib, ents, c, x0, y0, yaw_road, lane_tf, actors,
                                      airborne=anchor_tf is not None)
        place = place_factory(carla, ents, lane_tf, actors, boff, ground, x0, y0, yaw_road)
        win_out.mkdir(parents=True, exist_ok=True)
        t_dash0 = time.time()
        dash_paths = render_dashcam_pass(carla, world, bp_lib, actors, place, ents, t, dash_grid, win_out)
        if DASHCAM_CYL_HFOV:
            render_dashcam_cyl_pass(carla, world, bp_lib, actors, place, ents, t, dash_grid, win_out)
        t_dash1 = time.time()
        phys_paths = render_physicalai_pass(carla, world, bp_lib, actors, place, ents, t, phys_grid, win_out)
        t_phys1 = time.time()
    finally:
        # #282: every window reuses the SAME spawn point (choose_spawn always
        # returns its one best candidate); a single post-destroy tick left
        # every window after CPNCO onward failing to spawn ("collision at
        # spawn position") once the world had processed ~300 spawn/destroy
        # cycles there -- CARLA's physics broadphase needs more than one tick
        # to actually clear a destroyed actor's collision shape at high churn.
        # A few extra ticks here is the direct fix; see RENDERER.md's own
        # tick-count-dependent engine quirks for the same class of issue.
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

    return dict(dash_paths=dash_paths, phys_paths=phys_paths, spawn=sp,
               t_dash0=t_dash0, t_dash1=t_dash1, t_phys1=t_phys1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", default=None, help="required unless --emit-qc-subset is used")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default="Town04")
    ap.add_argument("--force-xodr", default=None, metavar="XODR",
                    help="#381 domain control: render EVERY selected cell on this OpenDRIVE file "
                         "via generate_opendrive_world instead of its own map")
    ap.add_argument("--junction-anchor", default=None, metavar="TOWN:ID:HEADING",
                    help="#381: render junction cells on this town junction, ego approaching along the "
                         "arm with this CARLA heading (deg), e.g. Town05:1427:90")
    ap.add_argument("--dashcam-hfov", type=float, default=None,
                    help="#382 rig experiment: render the dashcam pass at this horizontal FOV (deg) instead of "
                         "the frozen 75; NOT the published rig -- output must live in its own directory")
    ap.add_argument("--dashcam-wide", action="store_true",
                    help="#445 rig experiment: reach --dashcam-hfov by widening the SENSOR at the "
                         "frozen focal length instead of widening the lens, so vertical FOV, the "
                         "horizon and the bonnet line are unchanged and only the horizontal squeeze "
                         "into 256x256 changes; requires --dashcam-hfov")
    ap.add_argument("--dashcam-cyl", type=float, default=None, metavar="HFOV",
                    help="#445 rig experiment: also render a cylindrical dashcam of this horizontal "
                         "FOV, stitched from three narrow cameras at the frozen focal length, into "
                         "dashcam_cyl_256. Uniform px/deg across the field instead of a rectilinear "
                         "lens starving the centre to feed the edges.")
    ap.add_argument("--snap-lane", action="store_true",
                    help="with --force-xodr: translate every actor so the ego starts on the nearest "
                         "driving-lane centre (a scenario from one road file shown on another)")
    ap.add_argument("--commit-manifests", action="store_true",
                     help="also build the per-commit-step manifests (ours clips, "
                          "R1/1.5 4cam parquet, Qwen 3cam dirs, SimWAM single frames)")
    ap.add_argument("--emit-qc-subset", metavar="PATH", default=None,
                     help="write the QC-video subset (default rule: one speed per "
                          "scenario kind, the lowest catalogue ego_kph) as a JSON uuid "
                          "list to PATH and exit; no CARLA connection needed")
    ap.add_argument("--qc-subset-file", default=None,
                     help="explicit JSON uuid list overriding the default QC-subset rule")
    a = ap.parse_args()
    cells = json.loads(Path(a.cells).read_text())

    if a.emit_qc_subset:
        uuids = (json.loads(Path(a.qc_subset_file).read_text()) if a.qc_subset_file
                else qc_subset(cells))
        Path(a.emit_qc_subset).write_text(json.dumps(uuids, indent=1))
        print(f"[qc-subset] {len(uuids)} uuids -> {a.emit_qc_subset}", flush=True)
        return

    if not a.out:
        raise SystemExit("--out is required unless --emit-qc-subset is used")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # #282: keyed on the pair's own uuid stem (uuid minus the trailing
    # "-crash"/"-nocrash"), NOT (scenario, ego_kph) -- v1's population had at
    # most one crash cell per (scenario, ego_kph) (a single overlap/lighting
    # per speed), so that key was unique there; the full catalogue has many
    # overlaps/lighting/second-speeds sharing one ego_kph within a scenario
    # (e.g. CCRs alone has 5 overlaps per speed), so (scenario, ego_kph) would
    # silently collapse distinct pairs onto one impact time.
    impact = {pair_id(c["uuid"]): c["impact_s"] for c in cells if c["twin"] == "crash"}

    if a.commit_manifests:
        build_commit_manifests(out, cells, impact, a.cells, only=a.only)
        return

    import carla
    from ncap_bench_replay import WEATHER_BY_LIGHTING  # noqa: E402
    global DASHCAM_HFOV_OVERRIDE, DASHCAM_SENSOR_W_OVERRIDE, DASHCAM_CYL_HFOV
    if a.dashcam_cyl:
        DASHCAM_CYL_HFOV = float(a.dashcam_cyl)
        print(f"[rig] cylindrical dashcam {DASHCAM_CYL_HFOV} deg from three "
              f"{CYL_SUB_HFOV_DEG} deg cameras at yaws "
              f"{tuple(round(y, 1) for y in cyl_sub_yaws(DASHCAM_CYL_HFOV))}, each "
              f"{cyl_sub_w()}x{cyl_sub_h(DASHCAM_CYL_HFOV, OURS_SIZE)} (experiment)", flush=True)
    if a.dashcam_wide and not a.dashcam_hfov:
        raise SystemExit("--dashcam-wide needs --dashcam-hfov: it is a way of reaching a wider "
                         "horizontal FOV, not a FOV of its own")
    if a.dashcam_hfov:
        DASHCAM_HFOV_OVERRIDE = float(a.dashcam_hfov)
        print(f"[rig] dashcam HFOV {DASHCAM_HFOV_OVERRIDE} deg (experiment, not the frozen rig)", flush=True)
    if a.dashcam_wide:
        DASHCAM_SENSOR_W_OVERRIDE = wide_sensor_w(DASHCAM_HFOV_OVERRIDE)
        vfov = 2.0 * math.degrees(math.atan((CAM_H / 2.0) / BASE_F_PX))
        print(f"[rig] wide sensor {DASHCAM_SENSOR_W_OVERRIDE}x{CAM_H} at the frozen focal length "
              f"{BASE_F_PX:.1f} px: vertical FOV {vfov:.1f} deg, unchanged; no simwam frames written",
              flush=True)
    client = carla.Client(a.host, a.port); client.set_timeout(180.0)
    # #381: cells may live on different maps. Group by map so each is loaded
    # once (repeated load_world segfaults the server); town first, so an
    # unchanged run still loads exactly what it used to.
    todo = [c for c in cells if not (a.only and c["uuid"] not in a.only)]
    anchor = parse_anchor(a.junction_anchor) if a.junction_anchor else None
    keys = {c["uuid"]: map_key_for(c, a.town, a.force_xodr, anchor) for c in todo}
    anchor_tfs = {}   # per (town, xodr) -- built once the town is loaded
    todo.sort(key=lambda c: (keys[c["uuid"]][0] != "town", keys[c["uuid"]][1]))
    world, cur_map = ensure_map(carla, client, None, None, keys[todo[0]["uuid"]] if todo else ("town", a.town))
    world.set_weather(carla.WeatherParameters.ClearNoon)
    cur_weather = "Sunny"
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / SIM_TICK_HZ
    world.apply_settings(settings)
    bp_lib = world.get_blueprint_library()

    timing = []
    try:
        for c in todo:
            uuid = c["uuid"]
            if keys[uuid] != cur_map:
                settings.synchronous_mode = False; settings.fixed_delta_seconds = None
                world.apply_settings(settings)
                world, cur_map = ensure_map(carla, client, world, cur_map, keys[uuid])
                settings = world.get_settings()
                settings.synchronous_mode = True; settings.fixed_delta_seconds = 1.0 / SIM_TICK_HZ
                world.apply_settings(settings)
                bp_lib = world.get_blueprint_library()
                cur_weather = None
            on_xodr = cur_map[0] == "xodr"
            anchor_tf = None
            if c.get("render_map") == "junction" and not a.force_xodr:
                akey = (cur_map[1], c["xodr"])
                if akey not in anchor_tfs:
                    tx, ty, arms = town_junction_centre(carla, world, anchor[1])
                    sc = xodr_junction_centre(c["xodr"])
                    if anchor[2] not in arms:
                        raise SystemExit(f"junction {anchor[1]} has approaches at {arms}, not {anchor[2]}")
                    n = freeze_lights_green(carla, world)
                    print(f"[anchor] {c['xodr']} centre {sc} -> {cur_map[1]} junction {anchor[1]} "
                          f"centre ({tx:.2f}, {ty:.2f}), ego arm heading {anchor[2]}, {n} lights frozen green",
                          flush=True)
                    anchor_tfs[akey] = anchor_tf_factory(carla, sc, (tx, ty), anchor[2])
                anchor_tf = anchor_tfs[akey]
            t_wall0 = time.time()
            win_out = out / "frames" / uuid
            if (win_out / "grid.json").exists():
                print(f"[{uuid}] exists, skip", flush=True)
                continue
            lighting = c.get("params", {}).get("LightingConditions", "Sunny")
            if lighting != cur_weather:
                world.set_weather(getattr(carla.WeatherParameters, WEATHER_BY_LIGHTING[lighting]))
                cur_weather = lighting
            imp = impact[pair_id(uuid)]
            commit_steps_ours = commit_steps_for(imp, COMMIT_STEP_S)
            commit_steps_phys = commit_steps_for(imp, PHYS_COMMIT_STEP_S)
            dash_grid, dash_lookup = unique_sorted_times(dash_wanted_times(commit_steps_ours))
            phys_grid, phys_lookup = unique_sorted_times(phys_wanted_times(commit_steps_phys))
            assert_grid_covers(dash_grid, dash_lookup, dash_wanted_times(commit_steps_ours), label=f"{uuid} dashcam")
            assert_grid_covers(phys_grid, phys_lookup, phys_wanted_times(commit_steps_phys), label=f"{uuid} physicalai")

            # #282: a handful of CCRm's highest-speed no-crash twins (120/130
            # kph, no collision to stop the sim early, SIM_CAP_S=18 s of travel)
            # need a straight longer than Town04's actual longest (710 m,
            # confirmed by probing choose_spawn uncapped) -- a real town-
            # geometry limit, not a bug. Log and skip rather than abort the
            # whole run; every such uuid is reported to the orchestrator.
            # #388: a blocked spawn candidate is not a town-geometry limit.
            # The repaired cyclist approach lengthened s_max, re-ranking
            # choose_spawn's candidates, and CBNAO 50 km/h landed on one where
            # a parked obstruction spawns inside static geometry -- the four
            # cells were lost to the skip path above. Walk down the ranking
            # first; only a genuinely unrenderable cell reaches SKIPPED.
            r = None
            for rank in range(1 if (on_xodr or anchor_tf is not None) else SPAWN_RANKS):
                try:
                    r = render_one_window(carla, world, bp_lib, c, dash_grid, phys_grid,
                                          win_out, a.cells, imp, spawn_rank=rank, on_xodr=on_xodr,
                                          snap_lane=bool(a.snap_lane and a.force_xodr),
                                          anchor_tf=anchor_tf)
                    break
                except RuntimeError as e:
                    if "collision" in str(e).lower() and rank + 1 < SPAWN_RANKS:
                        print(f"[{uuid}] spawn candidate {rank} blocked, trying {rank + 1}: {e}",
                              flush=True)
                        continue
                    print(f"[{uuid}] SKIPPED: {e}", flush=True)
                    break
            if r is None:
                continue

            (win_out / "grid.json").write_text(json.dumps(dict(
                commit_steps_ours=commit_steps_ours, commit_steps_phys=commit_steps_phys,
                commit_step_s_ours=COMMIT_STEP_S, commit_step_s_phys=PHYS_COMMIT_STEP_S,
                dash_grid=dash_grid, phys_grid=phys_grid,
                dash_paths=r["dash_paths"], phys_paths=r["phys_paths"], impact_s=imp,
                spawn=[r["spawn"].location.x, r["spawn"].location.y, r["spawn"].location.z],
                map=list(cur_map), junction_anchor=a.junction_anchor if anchor_tf is not None else None,
                dashcam_hfov_deg=DASHCAM_HFOV_OVERRIDE or CAM_HFOV_DEG,
            ), indent=1))
            row = dict(uuid=uuid, n_commit_steps_ours=len(commit_steps_ours),
                      n_commit_steps_phys=len(commit_steps_phys), n_dash_frames=len(dash_grid),
                      n_phys_frames=len(phys_grid), t_dashcam_s=r["t_dash1"] - r["t_dash0"],
                      t_physicalai_s=r["t_phys1"] - r["t_dash1"], t_total_s=time.time() - t_wall0)
            timing.append(row)
            print(f"[{uuid}] {row}", flush=True)
    finally:
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        try:
            world.apply_settings(settings)
        except Exception:
            pass
        (out / "timing.json").write_text(json.dumps(timing, indent=1))

    print(f"[render_frames] {len(timing)} windows -> {out}", flush=True)


if __name__ == "__main__":
    main()
