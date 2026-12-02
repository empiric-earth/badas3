"""ncap_bench v2: generate crash / no-crash twin scenarios for the full Euro
NCAP 2026 straight-road catalogue from Vector's standard-range parameter
distribution files (#278, #282).

Every cell is a **parameter edit**, read from Vector's own distribution file,
never hand-picked: for each of the thirteen scenarios (CCRs, CCRm, CCRb,
CPNA, CPFA, CPNCO, CPLA, CBNA, CBNAO, CBFA, CBLA, CMRs, CMRb),
``OpenSCENARIO/NCAP/CA-FC_2026/Variations/StandardRange/<Scenario>.xosc`` is
itself an OpenSCENARIO ``ParameterValueDistribution``: a set of independent
axes (``DeterministicSingleParameterDistribution``, either a ``DistributionSet``
of discrete values or a ``DistributionRange``) and paired axes
(``DeterministicMultiParameterDistribution`` / ``ValueSetDistribution``, e.g.
CCRm's 11 (Ego, Target) speed pairs, or CPNA's (RoadNetwork, LightingConditions)
day/night pair). This script parses that file, takes the full cross product of
its axes exactly as Vector's own tooling would, and applies it as one
parameter edit per resulting cell to the scenario's base ``.xosc``
(``CCRs.xosc``, ``CPNA.xosc``, ``CPNCO.xosc``, ``CBNA.xosc``, ``CBNAO.xosc``,
``CBFA.xosc``, ``CBLA.xosc``) — nothing is hand-typed.

Population count, read from the vendored files (not assumed): **256 pairs,
512 windows** — one short of spec #278's estimated 257: Vector's own
``CBLA.xosc`` standard-range file gives ``Ego_speed_kph`` as a 20-60 km/h
range in steps of 10 (5 speeds), not 10-60 (6); this is the same in
``ExtendedRange/CBLA.xosc`` and is not a parsing artifact. CPLA (pedestrian
ahead in the lane, same base file) does start at 10; CBLA (cyclist ahead in
the lane) does not, in the catalogue actually vendored here. See
``README.md``'s population section for the accepted correction to #278.

For each cell the no-crash twin keeps the ego script and camera path and
changes only the target's behaviour to something plainly safe, by target
type (#278):

  lead car/motorcycle, stopped or slower cells (CCRs/CCRm/CMRs)
      cruises at the ego speed instead of standing/crawling
      (Target_init_speed_kph -> Ego_speed_kph)
  lead car/motorcycle, braking cells (CCRb/CMRb)
      never brakes (Target_final_speed_kph -> Target_init_speed_kph, i.e.
      the same speed it started at; traced once against esmini below --
      Vector's own distribution pairs Target_init_speed_kph 1:1 with
      Ego_speed_kph, so the lead already cruises at the ego speed and this
      override just removes the braking event)
  crossing pedestrian/cyclist, in view or obstructed, near/far side
  (CPNA/CPFA/CPNCO/CBNA/CBNAO/CBFA)
      stays at its kerb start (the VRU_Synchronization maneuver, which
      launches its crossing, is dropped; the trajectory init keeps it put)
  pedestrian/cyclist ahead in the lane (CPLA/CBLA)
      moves onto the pavement, PAVEMENT_OFFSET_M right of the lane centre
      (the base file's own _Target_latOffset formula is overridden directly)

For each twin the script writes the ``.xosc`` next to the base files
(relative catalogue paths must keep working), runs esmini headless with the
CSV logger, reads the CSV back and records the impact time (first tick where
esmini's own collision detection lists a partner for Ego), the braking onset
time for CCRb/CMRb (first tick the target's speed drops below its own
init-speed sample), and every resolved parameter in ``cells.json``.

  python ncap_bench_twins.py --vector-root /mnt/data/esmini/OSC-NCAP-scenarios \
      --esmini /mnt/data/esmini/esmini/bin/esmini --out /mnt/data/ncap_bench/esmini
"""
import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SIM_CAP_S = 18.0          # storyboard stop; without it no-crash cars run to the road end
SIM_CAP_TURNING_S = 25.0  # #381: CCFtap.xosc starts the ego 15 s (Ego_initTTC) from the
                          # junction, so contact lands at 15.7-17.7 s; the 18 s cap cut
                          # CMFtap's three 10 km/h crash twins off a step before contact.
POST_COLLISION_S = 3.0    # keep playing after the collision so poses cover impact + margin
PAVEMENT_OFFSET_M = -3.5  # no-crash CPLA/CBLA: target this far right of the lane centre

# scenario -> (base .xosc, no-crash rule). base file and axes are read from
# the variation file itself (<ScenarioFile filepath=...>); this table only
# carries what the variation file cannot: which no-crash rule applies, and
# (for the VRU "stays at kerb" rule) the maneuver name to drop.
NOCRASH_RULE = {
    "CCRs": ("cruise", None), "CCRm": ("cruise", None), "CMRs": ("cruise", None),
    "CCRb": ("no_brake", None), "CMRb": ("no_brake", None),
    "CPNA": ("kerb", "VRU_Synchronization"), "CPFA": ("kerb", "VRU_Synchronization"),
    "CPNCO": ("kerb", "VRU_Synchronization"),
    "CBNA": ("kerb", "VRU_Synchronization"), "CBNAO": ("kerb", "VRU_Synchronization"),
    "CBFA": ("kerb", "VRU_Synchronization"),
    "CPLA": ("pavement", None), "CBLA": ("pavement", None),
    # #381: turning-ego families. The crash twin is Vector's file as shipped:
    # SynchronizeAction times the oncoming target to meet the ego mid-turn.
    # The no-crash twin drops that maneuver, so the target holds its initial
    # speed along its own leg and is simply not there when the ego turns --
    # the same shape as the VRU "stays at kerb" rule (#370 moved the no-crash
    # twin out of the score into a standalone false-positive rate, so the
    # twin has to be a plausible non-event, not a protocol test).
    "CCFtap": ("nosync", "Target_Synchronization"), "CMFtap": ("nosync", "Target_Synchronization"),
    # #382: straight crossing. Same rule: without the SynchronizeAction the
    # crossing target keeps its initial speed and clears the junction before
    # the ego (Vector starts it at 80% of the TTC distance).
    "CCCscp": ("nosync", "Target_Synchronization"), "CMCscp": ("nosync", "Target_Synchronization"),
}
TARGET_KIND = {  # for the FMVSS/README table and roster metadata only
    "CCRs": "car", "CCRm": "car", "CCRb": "car",
    "CPNA": "pedestrian", "CPFA": "pedestrian", "CPNCO": "pedestrian", "CPLA": "pedestrian",
    "CBNA": "cyclist", "CBNAO": "cyclist", "CBFA": "cyclist", "CBLA": "cyclist",
    "CMRs": "motorcycle", "CMRb": "motorcycle",
    "CCFtap": "car", "CMFtap": "motorcycle",
    "CCCscp": "car", "CMCscp": "motorcycle",
}
ORDER = ["CCRs", "CCRm", "CCRb", "CPNA", "CPFA", "CPNCO", "CPLA",
         "CBNA", "CBNAO", "CBFA", "CBLA", "CMRs", "CMRb",
         "CCFtap", "CMFtap",   # #381: turning families (parked: no route input)
         "CCCscp", "CMCscp"]   # #382: straight crossing families

# #282 re-basing (2026-09-05): Vector's own CBNA/CBNAO/CBFA
# are built on the X-Intersection road file, the same junction-scenario class
# spec #278 parks out of scope (a turning ego path, a CARLA junction). Rather
# than drop them, they are re-based onto the straight road the CPNA/CPNCO
# family already uses, keeping the ego speeds and impact overlaps Vector's
# StandardRange files distribute (unchanged, still read from those files) and
# every VRU physical constant Vector's own CBNA/CBNAO/CBFA.xosc declares.
#
# #385/#388 (2026-09-14): the approach geometry is now read from Vector too.
# The first rebase left VRU_initLatDist/VRU_accelerationDist at the straight-
# road *pedestrian* defaults (4 m / 1 m), which a cyclist covers in ~1.2 s
# instead of the protocol's ~3-5, launching it from rest at up to 16.7 m/s^2
# one second before impact (#360). Vector's cyclist files do carry the
# approach, under another name: _VRU_initS = collisionPoint -
# VRU_steadyStateDist - 7, with TargetDistanceSteadyState = VRU_steadyStateDist
# (CBNA.xosc:33,109,279). So the approach is a 7 m run-up from rest followed by
# VRU_steadyStateDist at final speed -- 17 m (CBNA), 22 m (CBFA), 4.5 m (CBNAO,
# short by design: it is the obstructed cell).
#
# The straight-road files parameterize the same two phases differently:
# total lateral travel is VRU_initLatDist and the steady leg is
# VRU_initLatDist - VRU_accelerationDist (CPNA.xosc:200). So Vector's numbers
# map as accel_dist = 7 and init_lat_dist = steady + 7, NOT init_lat_dist =
# steady. CBNAO keeps CPNCO's own obstruction geometry, which is placed off
# VRU_initS and not off VRU_initLatDist, so it stays valid.
#
# ego_init_ttc is raised from CPNA/CPNCO's 6 s so the approach fits before
# impact. Contact lands at Ego_initTTC - _Ego_frontBumperLon/v_ego (3.528 m
# at Ego_BBcenter_x 1.349 + Ego_length/2), and the VRU needs
# steady/v + 2*7/v seconds -- 7.44 s (CBNA), 6.48 (CBFA), 6.66 (CBNAO). The
# binding case is the slowest ego cell (10 km/h in all three StandardRange
# files), where the bumper term is 1.27 s; these values clear it by ~0.25 s.
# Larger would only grow the commit grid, and so the render, for nothing.
CYCLIST_REBASE = {
    "CBNA": dict(straight_base="CPNA.xosc", orientation=1, final_speed_kph=15,
                 init_lat_dist=24, accel_dist=7, ego_init_ttc=9.0),    # 17 m steady
    "CBFA": dict(straight_base="CPNA.xosc", orientation=-1, final_speed_kph=20,
                 init_lat_dist=29, accel_dist=7, ego_init_ttc=8.0),    # 22 m steady
    "CBNAO": dict(straight_base="CPNCO.xosc", orientation=1, final_speed_kph=10,
                 init_lat_dist=11.5, accel_dist=7, ego_init_ttc=8.5),  # 4.5 m steady
}
VRU_CATALOG_RE = re.compile(
    r'(<ScenarioObject name="VRU">\s*<CatalogReference\s+entryName=")[^"]*("\s+catalogName=")[^"]*("\s*/>)')


def swap_vru_to_bicycle(text):
    """CPNA.xosc/CPNCO.xosc hardcode the VRU as a Pedestrians-catalog entity
    in <Entities> (unlike CCRs.xosc/CBLA.xosc, which parameterize
    Target_catalogName/Entry) -- there is no ParameterDeclaration to swap via
    set_param, so this is the one direct-text edit the cyclist re-base needs."""
    new, n = VRU_CATALOG_RE.subn(r'\1NCAP_Bicycle\2Vehicles\3', text, count=1)
    if n != 1:
        raise KeyError("VRU CatalogReference not found for bicycle swap")
    return new


def parse_axes(path):
    """<ScenarioFile filepath>, [axis, ...] from a StandardRange variation
    file, where each axis is a list of {param_name: value} dicts (one dict
    per paired ParameterValueSet for a DeterministicMultiParameterDistribution,
    one dict per Element for a DeterministicSingleParameterDistribution's
    DistributionSet, one dict per step for its DistributionRange). The full
    cross product of the axes is the scenario's cell population -- exactly
    what Vector's own distribution semantics specify, read here rather than
    assumed."""
    root = ET.parse(path).getroot()
    scen_file = root.find(".//ScenarioFile").get("filepath")
    axes = []
    for child in root.find(".//Deterministic"):
        if child.tag == "DeterministicSingleParameterDistribution":
            name = child.get("parameterName")
            dset = child.find("DistributionSet")
            if dset is not None:
                axes.append([{name: e.get("value")} for e in dset.findall("Element")])
            else:
                dr = child.find("DistributionRange")
                rng = dr.find("Range")
                step = float(dr.get("stepWidth"))
                lo, hi = float(rng.get("lowerLimit")), float(rng.get("upperLimit"))
                vals, v = [], lo
                while v <= hi + 1e-9:
                    vals.append(v)
                    v += step
                axes.append([{name: (int(v) if float(v).is_integer() else v)} for v in vals])
        elif child.tag == "DeterministicMultiParameterDistribution":
            sets = []
            for pvs in child.find("ValueSetDistribution").findall("ParameterValueSet"):
                sets.append({pa.get("parameterRef"): pa.get("value") for pa in pvs.findall("ParameterAssignment")})
            axes.append(sets)
        else:
            raise ValueError(f"{path}: unhandled distribution tag {child.tag}")
    return scen_file, axes


def cross_product(axes):
    """Full factorial over independent axes -> list of resolved param dicts,
    each the union of one element from every axis."""
    combos = [{}]
    for axis in axes:
        combos = [dict(base, **choice) for base in combos for choice in axis]
    return combos


def _num(v):
    """Coerce a distribution string value to float/int where it parses as
    one, leaving true strings (RoadNetwork paths, LightingConditions, catalog
    names) alone."""
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return v


def cell_uuid(scenario, params):
    """Unique per resolved parameter set -- v1's uuid (scenario+kph+twin) is
    not enough once one scenario carries multiple overlaps/lighting/second
    speeds at the same ego speed (#282: the v1 population had exactly one
    axis, ego speed, per scenario; the full catalogue does not)."""
    kph = int(params["Ego_speed_kph"])
    bits = [scenario.lower(), f"{kph}kph"]
    if "ImpactLocation" in params:
        bits.append(f"ov{int(float(params['ImpactLocation']))}")
    if "Target_init_speed_kph" in params and scenario in ("CCRm",):
        bits.append(f"t{int(float(params['Target_init_speed_kph']))}")
    if "Target_final_speed_kph" in params and scenario in ("CCFtap", "CMFtap", "CCCscp", "CMCscp"):
        # #381: the turning families sweep the ONCOMING speed (30/45/60) at
        # each ego speed; without it three cells share one uuid.
        bits.append(f"t{int(float(params['Target_final_speed_kph']))}")
    if "ImpactSide" in params:
        # #382: Vector runs each crossing cell from both sides; the protocol's
        # grid cell is the (ego, target) speed pair and the side is a test
        # condition averaged into it (ncap_grid.protocol_score).
        bits.append("far" if int(float(params["ImpactSide"])) > 0 else "near")
    if "LightingConditions" in params:
        bits.append(params["LightingConditions"].lower())
    return "ncap-" + "-".join(bits)


def set_param(text, name, value):
    pat = re.compile(r'(<ParameterDeclaration\s+name="%s"\s+parameterType="[a-z]+"\s+value=")([^"]*)(")'
                     % re.escape(name))
    new, n = pat.subn(lambda m: m.group(1) + str(value) + m.group(3), text, count=1)
    if n != 1:
        raise KeyError(f"parameter {name} not found")
    return new


def drop_maneuver(text, name):
    pat = re.compile(r'\n[ \t]*<Maneuver name="%s">.*?</Maneuver>' % re.escape(name), re.S)
    new, n = pat.subn("", text, count=1)
    if n != 1:
        raise KeyError(f"maneuver {name} not found")
    return new


def cap_and_extend(text, cap_s=SIM_CAP_S):
    # #381: CCFtap.xosc ships delay="3" where the straight-road files have "1";
    # whatever Vector wrote, the bench plays POST_COLLISION_S past contact.
    text, n = re.subn(r'(<Condition name="StopAfterCollision" delay=")[0-9.]+(")',
                      lambda m: m.group(1) + str(POST_COLLISION_S) + m.group(2), text, count=1)
    if n != 1:
        raise KeyError("StopAfterCollision condition not found")
    cap = ('<ConditionGroup><Condition name="ncap_bench_cap" delay="0" conditionEdge="none">'
           f'<ByValueCondition><SimulationTimeCondition value="{cap_s}" rule="greaterThan" />'
           '</ByValueCondition></Condition></ConditionGroup>')
    i = text.rindex("<StopTrigger>", 0, text.index("</Storyboard>"))
    return text[: i + len("<StopTrigger>")] + cap + text[i + len("<StopTrigger>"):]


def apply_nocrash(text, scenario, params):
    """Return the no-crash twin's parameter overrides (params is mutated with
    the crash-twin resolved values already applied to the writer; this
    returns extra {name: value} overrides plus an optional maneuver to drop),
    per the by-target-type rule (#278)."""
    rule, maneuver = NOCRASH_RULE[scenario]
    overrides = {}
    if rule == "cruise":
        overrides["Target_init_speed_kph"] = params["Ego_speed_kph"]
    elif rule == "no_brake":
        overrides["Target_final_speed_kph"] = params.get("Target_init_speed_kph", params["Ego_speed_kph"])
    elif rule in ("kerb", "nosync"):
        pass  # drop_maneuver only
    elif rule == "pavement":
        overrides["_Target_latOffset"] = PAVEMENT_OFFSET_M
    else:
        raise ValueError(rule)
    return overrides, maneuver


def write_twin(base_text, scenario, params, twin, out_path, bicycle_swap=False, extra_params=None):
    text = base_text
    if bicycle_swap:
        text = swap_vru_to_bicycle(text)
    resolved = {k: _num(v) for k, v in params.items()}
    if extra_params:
        resolved.update({k: _num(v) for k, v in extra_params.items()})
    for k, v in resolved.items():
        text = set_param(text, k, v)
    if twin == "nocrash":
        overrides, maneuver = apply_nocrash(text, scenario, resolved)
        for k, v in overrides.items():
            text = set_param(text, k, v)
            resolved[k] = v
        if maneuver:
            text = drop_maneuver(text, maneuver)
    text = cap_and_extend(text, SIM_CAP_TURNING_S if scenario in XODR_RENDER else SIM_CAP_S)
    text = re.sub(r'(<FileHeader[^>]*description=")([^"]*)(")',
                  lambda m: m.group(1) + f"ncap_bench v2 {scenario} {twin} twin; derived by "
                  f"ncap_bench_twins.py from Vector's StandardRange/{scenario}.xosc" + m.group(3),
                  text, count=1)
    out_path.write_text(text)
    return resolved


# #381 / #367 decision 2: only where Frenet actually fails. The turning (and
# later the crossing) families are "junction" cells: the renderer anchors
# Vector's X-Intersection frame rigidly onto a stock-town junction
# (``ncap_bench_render_frames.anchor_tf_factory``). Rendering them on the xodr
# itself was built and rejected by the #381 domain control -- CARLA's generated
# mesh is an untextured strip with no paint or scenery, and the same checkpoint
# that is 5/5 Green on Town04 never brakes on it (0/5, ~22 km/h impact).
# Every straight-road family stays on Town04.
XODR_RENDER = frozenset({"CCFtap", "CMFtap", "CCCscp", "CMCscp"})
ROAD_RE = re.compile(r'<LogicFile\s+filepath="([^"]+)"')


def road_file(base_path: Path):
    """Absolute path of the OpenDRIVE file the base scenario runs on. #381: the
    renderer picks its CARLA map from this -- Vector's own xodr for the
    junction families, Town04 for the straight-road ones (see
    ``ncap_bench_render_frames.map_key_for``)."""
    m = ROAD_RE.search(base_path.read_text())
    if not m:
        raise KeyError(f"{base_path}: no <LogicFile filepath=...>")
    return (base_path.parent / m.group(1)).resolve()


def entities(text):
    block = re.search(r"<Entities>(.*?)</Entities>", text, re.S).group(1)
    out = []
    for m in re.finditer(r'<ScenarioObject name="([^"]+)">\s*<CatalogReference\s+([^>]*)/>', block):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(2)))
        out.append((m.group(1), attrs["catalogName"], attrs["entryName"]))
    return out


def read_esmini_csv(path):
    lines = Path(path).read_text().splitlines()
    hi = [i for i, l in enumerate(lines) if l.startswith("Index")][0]
    h = [c.strip() for c in lines[hi].split(",")]
    rows = [[c.strip() for c in l.split(",")] for l in lines[hi + 1:] if l.strip()]
    t = np.array([float(r[1]) for r in rows])
    ents = {}
    k = 1
    while f"#{k} Entity_Name [-]" in h:
        name = rows[0][h.index(f"#{k} Entity_Name [-]")]
        col = lambda c: np.array([float(r[h.index(f"#{k} {c}")]) for r in rows])
        bbx = float(rows[0][h.index(f"#{k} bb_x [m]")])
        yaw = col("World_Heading_Angle [rad]")
        ci = h.index(f"#{k} collision_ids")
        ents[name] = dict(
            x=col("World_Position_X [m]") + bbx * np.cos(yaw),
            y=col("World_Position_Y [m]") + bbx * np.sin(yaw),
            yaw=yaw, speed=col("Current_Speed [m/s]"),
            length=float(rows[0][h.index(f"#{k} bb_length [m]")]),
            width=float(rows[0][h.index(f"#{k} bb_width [m]")]),
            height=float(rows[0][h.index(f"#{k} bb_height [m]")]),
            collision=np.array([r[ci] != "" for r in rows]),
        )
        k += 1
    return t, ents


def impact_time(t, ents):
    hits = np.flatnonzero(ents["Ego"]["collision"])
    return float(t[hits[0]]) if len(hits) else None


def braking_onset(t, ents, entries, thresh_frac=0.98):
    """First tick a non-Ego, non-scenery entity's speed drops below
    thresh_frac of its own first-second median speed -- only meaningful for
    CCRb/CMRb's braking target; None otherwise (or if it never brakes)."""
    for name, e in ents.items():
        if name == "Ego":
            continue
        v0 = float(np.median(e["speed"][: max(10, len(t) // 20)]))
        if v0 < 0.5:
            continue
        below = np.flatnonzero(e["speed"] < thresh_frac * v0)
        if len(below):
            return float(t[below[0]]), v0
    return None, None


def resolve_csv(cell, cells_path):
    p = Path(cell["csv"])
    if p.is_absolute():
        return p
    here = Path(cells_path).resolve().parent
    for cand in (here.parent / p, here / p.name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{cell['uuid']}: cannot resolve {p} next to {cells_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vector-root", required=True)
    ap.add_argument("--esmini", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", nargs="*", default=ORDER)
    ap.add_argument("--t-end", type=float, default=20.0)
    ap.add_argument("--dt", type=float, default=0.01)
    a = ap.parse_args()
    root = Path(a.vector_root)
    base_dir = root / "OpenSCENARIO/NCAP/CA-FC_2026"
    var_dir = base_dir / "Variations/StandardRange"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cells = []
    n_bad = 0
    for scenario in a.scenarios:
        scen_file, axes = parse_axes(var_dir / f"{scenario}.xosc")
        rebase = CYCLIST_REBASE.get(scenario)
        if rebase:
            # #282: Vector's own base file for this scenario is the
            # X-Intersection junction; re-based onto the straight road (see
            # CYCLIST_REBASE docstring). Ego_speed_kph/ImpactLocation axes
            # above are still read from Vector's StandardRange file, unchanged.
            base_path = (base_dir / rebase["straight_base"]).resolve()
            fixed = dict(VRU_trajectoryOrientation=rebase["orientation"],
                        VRU_finalSpeed_kph=rebase["final_speed_kph"],
                        VRU_initLatDist=rebase["init_lat_dist"],
                        VRU_accelerationDist=rebase["accel_dist"],
                        Ego_initTTC=rebase["ego_init_ttc"])
        else:
            base_path = (var_dir / scen_file).resolve()
            fixed = None
        base_text = base_path.read_text()
        param_sets = cross_product(axes)
        for params in param_sets:
            for twin in ("crash", "nocrash"):
                uuid = cell_uuid(scenario, params) + f"-{twin}"
                xosc = base_dir / f"ncapv2_{uuid}.xosc"
                resolved = write_twin(base_text, scenario, params, twin, xosc,
                                      bicycle_swap=bool(rebase), extra_params=fixed)
                csv, log = out / f"{uuid}.csv", out / f"{uuid}.log"
                cmd = [a.esmini, "--headless", "--osc", str(xosc), "--csv_logger", str(csv),
                       "--collision", "--fixed_timestep", str(a.dt), "--disable_stdout",
                       "--logfile_path", str(log), "--seed", "0"]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                if r.returncode != 0 or not csv.exists():
                    raise SystemExit(f"esmini failed for {uuid}: {r.stdout[-800:]} {r.stderr[-800:]}")
                t, ents = read_esmini_csv(csv)
                imp = impact_time(t, ents)
                ego = ents["Ego"]
                xosc_text = xosc.read_text()
                declared = dict(re.findall(
                    r'<ParameterDeclaration\s+name="([^"]+)"\s+parameterType="[a-z]+"\s+value="([^"]*)"', xosc_text))

                def resolved_ref(v):
                    return declared.get(v[1:], v) if isinstance(v, str) and v.startswith("$") else v
                ents_meta = [dict(name=n, catalog=resolved_ref(c), entry=resolved_ref(e),
                                  length=ents[n]["length"], width=ents[n]["width"], height=ents[n]["height"])
                             for n, c, e in entities(xosc_text) if n in ents]
                brake_t, brake_v0 = (braking_onset(t, ents, {}) if scenario in ("CCRb", "CMRb") and twin == "crash"
                                     else (None, None))
                cell = dict(uuid=uuid, scenario=scenario, target_kind=TARGET_KIND[scenario],
                            ego_kph=int(params["Ego_speed_kph"]), twin=twin,
                            impact_location=resolved.get("ImpactLocation"),
                            base=(rebase["straight_base"] if rebase else scen_file),
                            rebased_from_junction=bool(rebase),
                            xodr=str(road_file(base_path)),
                            render_map=("junction" if scenario in XODR_RENDER else "town"),
                            xosc=str(xosc), csv=str(csv.resolve()),
                            params={k: (float(v) if isinstance(v, (int, float)) else v) for k, v in resolved.items()},
                            t_end=float(t[-1]), impact_s=imp,
                            braking_onset_s=brake_t, braking_onset_v0_mps=brake_v0,
                            entities=ents_meta,
                            ego_speed_mps=float(np.median(ego["speed"][: max(10, len(t) // 10)])))
                cells.append(cell)
                ok = (imp is not None) if twin == "crash" else (imp is None)
                status = f"impact {imp:.2f} s" if imp is not None else "no impact"
                extra = f"  brake onset {brake_t:.2f} s (v0 {brake_v0:.1f} m/s)" if brake_t is not None else ""
                print(f"[{uuid}] {status}{extra}  {'OK' if ok else '!! FAIL'}", flush=True)
                n_bad += not ok
    (out / "cells.json").write_text(json.dumps(cells, indent=1))
    sha = hashlib.sha256(json.dumps(cells, sort_keys=True).encode()).hexdigest()
    n_pairs = len(cells) // 2  # crash + nocrash, always written in pairs above
    print(f"[twins] {len(cells)} cells ({n_pairs} pairs) -> {out / 'cells.json'}; "
          f"{n_bad} self-test failures; cells_sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
