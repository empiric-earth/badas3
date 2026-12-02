"""Scene placement shared by the per-rig render passes (#417).

The dashcam pass (``ncap_bench_render_frames.py``) decides *where* a window is
rendered -- a Town04 straight found by ``choose_spawn`` (not reproducible, so
recorded in ``grid.json``), or, for the junction families, Vector's
X-Intersection anchored rigidly onto a town junction (#381, recorded as
``junction_anchor``). A rig pass must render the same world at the same place,
or its row is not comparable with ours. This module reads that record and
rebuilds the placement for any rig, so the Qwen, SimWAM and R1 passes carry
none of it themselves.

Two placements exist:

* **straight** -- ``spawn`` recorded, ``junction_anchor`` absent. The recorded
  spawn is used verbatim (``recorded_spawn``) and actors are placed by the
  Frenet ``lane_tf``.
* **junction** -- ``junction_anchor`` recorded (``TOWN:ID:HEADING``). The map
  is the named town, the scenario frame is landed on the town junction by
  ``anchor_tf_factory`` and snapped laterally exactly as the dashcam pass did,
  with every light frozen green. Deterministic, so re-derivation reproduces
  the dashcam placement; the first ego pose is asserted against the recorded
  ``spawn`` to prove it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from ncap_bench_render_frames import (  # noqa: E402
    SIM_TICK_HZ, anchor_tf_factory, assert_on_road, freeze_lights_green, lane_tf_factory,
    parse_anchor, place_factory, snap_to_lane, spawn_entities, town_junction_centre,
    xodr_junction_centre,
)

SPAWN_TOL_M = 0.05   # re-derived junction first pose vs the dashcam pass's recorded spawn


def read_record(v3_store: Path, uuid: str) -> dict:
    """The dashcam render's ``grid.json`` for this window: ``spawn`` (always),
    ``junction_anchor`` (junction cells), ``map``."""
    g = v3_store / "frames" / uuid / "grid.json"
    if not g.exists():
        raise FileNotFoundError(
            f"{uuid}: no v3 dashcam render at {g} to take a placement from; this window "
            f"cannot be rendered into a comparable rig frame")
    rec = json.loads(g.read_text())
    if rec.get("spawn") is None:
        raise AssertionError(f"{uuid}: {g} records no spawn")
    m = rec.get("map")
    if m is not None and m[0] != "town":
        # The #367 domain control renders on a generated OpenDRIVE world whose
        # coordinates mean nothing on a town map; a rig pass has no xodr path.
        raise AssertionError(f"{uuid}: dashcam render was on {m}, not a town map; "
                             f"this store cannot be reproduced by a rig pass")
    return rec


def map_key(rec: dict, default_town: str):
    anchor = rec.get("junction_anchor")
    if anchor:
        return ("town", parse_anchor(anchor)[0])
    return ("town", default_town)


def sync_settings(world, on: bool):
    s = world.get_settings()
    s.synchronous_mode = on
    s.fixed_delta_seconds = (1.0 / SIM_TICK_HZ) if on else None
    world.apply_settings(s)


class SceneBuilder:
    """Holds the CARLA client/world and switches map only when a window needs a
    different one (repeated ``load_world`` calls segfault the server)."""

    def __init__(self, carla, client, world, default_town: str):
        self.carla, self.client, self.world = carla, client, world
        self.default_town = default_town
        self.cur_map = ("town", world.get_map().name.split("/")[-1])
        self.anchor_tfs = {}
        self.cur_weather = None

    def ensure_map(self, rec: dict):
        key = map_key(rec, self.default_town)
        if key == self.cur_map:
            return self.world
        sync_settings(self.world, False)
        self.world = self.client.load_world(key[1])
        sync_settings(self.world, True)
        self.cur_map = key
        self.anchor_tfs = {}
        self.cur_weather = None
        print(f"[map] loaded {key[0]} {key[1]}", flush=True)
        return self.world

    def anchor_tf(self, c: dict, rec: dict):
        spec = rec["junction_anchor"]
        town, jid, heading = parse_anchor(spec)
        akey = (town, jid, heading, c["xodr"])
        if akey not in self.anchor_tfs:
            tx, ty, arms = town_junction_centre(self.carla, self.world, jid)
            sc = xodr_junction_centre(c["xodr"])
            if heading not in arms:
                raise RuntimeError(f"junction {jid} has approaches at {arms}, not {heading}")
            n = freeze_lights_green(self.carla, self.world)
            print(f"[anchor] {c['xodr']} centre {sc} -> {town} junction {jid} centre "
                  f"({tx:.2f}, {ty:.2f}), ego arm heading {heading}, {n} lights frozen green", flush=True)
            self.anchor_tfs[akey] = anchor_tf_factory(self.carla, sc, (tx, ty), heading)
        return self.anchor_tfs[akey]

    def place(self, c: dict, rec: dict, ents: dict, bp_lib, actors: dict):
        """Spawn every actor of ``ents`` where the dashcam pass put it. Fills
        ``actors`` in place (so the caller can destroy a partial spawn) and
        returns ``(place_fn, spawn_transform)``."""
        carla, world = self.carla, self.world
        ego = ents["Ego"]
        sp_rec = rec["spawn"]
        if rec.get("junction_anchor"):
            x0 = y0 = yaw_road = 0.0
            atf = self.anchor_tf(c, rec)
            first = atf(ego["x"][0], ego["y"][0], ego["yaw"][0])
            dx, dy = snap_to_lane(carla, world, first)
            if math.hypot(dx, dy) > 2.0:
                raise RuntimeError(f"{c['uuid']}: anchor snap of {math.hypot(dx, dy):.2f} m is not a "
                                   f"centreline error -- wrong arm or wrong junction?")
            lane_tf = atf.snapped(dx, dy)
            sp = lane_tf(ego["x"][0], ego["y"][0], ego["yaw"][0])
            assert_on_road(carla, world, sp, label=c["uuid"], anchored=True)
            d = math.hypot(sp.location.x - sp_rec[0], sp.location.y - sp_rec[1])
            if d > SPAWN_TOL_M:
                raise RuntimeError(f"{c['uuid']}: re-derived junction placement is {d:.3f} m from the "
                                   f"dashcam pass's recorded spawn {sp_rec}")
            airborne = True
        else:
            x0, y0, yaw_road = ego["x"][0], ego["y"][0], float(ego["yaw"][0])
            loc = carla.Location(x=sp_rec[0], y=sp_rec[1], z=sp_rec[2])
            wp0 = world.get_map().get_waypoint(loc)
            if wp0 is None:
                raise RuntimeError(f"recorded spawn {sp_rec} is not on a lane of this map")
            sp = carla.Transform(loc, wp0.transform.rotation)
            lane_tf = lane_tf_factory(carla, wp0, x0, y0, yaw_road)
            airborne = False

        boff, ground = spawn_entities(carla, world, bp_lib, ents, c, x0, y0, yaw_road, lane_tf, actors,
                                      airborne=airborne)
        place = place_factory(carla, ents, lane_tf, actors, boff, ground, x0, y0, yaw_road)
        return place, sp

    def set_weather(self, c: dict):
        from ncap_bench_replay import WEATHER_BY_LIGHTING  # noqa: E402
        lighting = c.get("params", {}).get("LightingConditions", "Sunny")
        if lighting != self.cur_weather:
            self.world.set_weather(getattr(self.carla.WeatherParameters, WEATHER_BY_LIGHTING[lighting]))
            self.cur_weather = lighting
