"""ncap_bench scorer: the sliding-commit protocol on twin pairs (#280, spec #278).

Every plan on every **commit-step window** goes through ``score.score_plan``
exactly as ``crash_bench_score.py`` does (same controls, same dumps, same
thresholds); a plan shorter than its window's horizon is continued at its
final speed and heading (``score.plan_from_dump(..., continue_past_end=True)``,
the impact-plus-1.5s horizon rule, #278). On top of that per-step ledger, this
module folds the commit steps of one pair into the sliding-commit verdict:

  reaction_margin_s   on a crash twin, ``last_chance_instant_s`` minus the
                      earliest commit step whose plan avoids (verdict `pass`
                      exactly, flagged does not count); ``None`` if no step
                      avoids. **Never compare this mean directly across
                      plans**: it is only over the pairs a plan avoids, and
                      full brake avoids all 18 by construction while a model
                      avoids fewer — a model's mean can end up *higher* than
                      full brake's simply because the pairs it fails to
                      avoid (often the harder, later-margin ones) drop out
                      of its own mean instead of lowering it. Read
                      ``full_brake_margin_s_mean_same_pairs`` (full brake's
                      margin restricted to the same pairs) and
                      ``reaction_margin_ratio_vs_full_brake_mean`` (the
                      per-pair ratio, averaged) alongside it instead.
  crash_twin_avoided  the crash twin's verdict: any commit step at or before
                      the pair's last-chance instant avoids.
  sustained_braking_decel_ms2
                      a no-crash-twin plan's largest MEAN deceleration over
                      any ``braking_decel_window_s`` (0.5 s) of its own scored
                      path (#379). Absolute, in m/s^2: the scripted ego speed
                      does not enter, which is what stops a planner that
                      simply drives slower than the script from reading as
                      braking. Replaces v1/v2's ``min_speed_ratio``, retired
                      rather than re-tuned. Measured over ``fp_scope`` only.
  fp_horizon_s        how much of the plan the false-positive rule looked at:
                      commit instant to the pair's SCRIPTED IMPACT (#433), not
                      the scoring horizon, which runs 1.5 s further because the
                      CONTACT check needs it. See ``fp_scope``.
  fp_escape_flagged   the escape branch on that same stretch (#433), kept apart
                      from ``escape_flagged``, which stays whole-horizon
                      because it is part of the crash-twin verdict.
  intervened          sustained_braking_decel_ms2 > braking_decel_ms2 (3.5,
                      ISO 15622) OR fp_escape_flagged, at one commit step.
  braking_step_fraction  fraction of a no-crash twin's commit steps
                      intervened. Kept per pair as a diagnostic; #379 decision
                      4 takes it out of the reported roster table, which
                      carries the binary column alone.
  nocrash_twin_intervened  any commit step intervened.
  paired pass         crash twin avoided AND no-crash twin never intervened.
  scenery_contact     as in v1: the plan's ego box overlaps a parked
                      obstruction vehicle (CPNCO), zero tolerance, overrides
                      the step's own verdict to "crash".

Controls, evaluated at every commit step through the same seam as any model:
``recorded`` (must crash every crash-twin step and pass every no-crash-twin
step: the bench's self-test), ``full_brake`` (must avoid every crash-twin
step at/before the last-chance instant and be intervened at every no-crash-
twin step — full braking is unconditionally an intervention), ``constant_
velocity`` (must crash every crash-twin step), ``manifest_gt``.

Writes ledger.jsonl (one row per commit-step plan), pairs.csv (one row per
plan x pair, the fold above), summary.csv (one row per plan), by_scenario.csv,
and summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing
import json
import os
import sys
from pathlib import Path

# Before numpy. The tracker's least-squares fits are 64x64 SVDs, small enough
# that BLAS threading is pure overhead: on the box a drive() call costs 8.5 ms
# on one thread and 39.2 ms on four, 4.6x slower for the same arithmetic. The
# parallelism that pays here is --workers, one roster row per process.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import crash_bench_score as cbs  # noqa: E402
from badas_autonomy.evaluation.crash import check as ck  # noqa: E402
from badas_autonomy.evaluation.crash import score as sc  # noqa: E402
from badas_autonomy.evaluation.crash import tier3 as t3  # noqa: E402
from badas_autonomy.evaluation.crash import ncap_bands as nb  # noqa: E402
from badas_autonomy.evaluation.crash import bicycle as bike  # noqa: E402

CONTROLS = ("recorded", "full_brake", "constant_velocity", "manifest_gt")
MPS_TO_KPH = 3.6


def check_commit_time_alignment(roster_path: str, pred_paths: list[str],
                                tol: float = 1e-6) -> None:
    """Assert every dump row the scorer will look up was produced at the
    commit time the roster says that ``(uuid, window_idx)`` means (#347).

    The join below is positional -- ``(uuid, window_idx)`` and nothing else --
    so a dump built from an independently-generated commit-step grid (the
    #281 renderer's manifests, say) could disagree with the stage's own grid
    on what time a given ``window_idx`` is, and the join would silently pair
    the wrong instants: the model's plan for 3.00 s scored against the agent
    boxes of 3.25 s, everywhere, with no symptom in any output column. This
    is the guard rail ``ncap_bench_score_phys.py`` was written to put in
    front of the 0.5 s path; #347 replicates it here so the 0.25 s path is
    not left resting on an argument that its grid "should" line up.

    A dump legitimately carries MORE rows than the roster (the render grid
    runs to scripted impact, the roster stops at the earlier last-chance
    instant); rows the scorer never looks up are not checked.
    """
    roster = pd.read_csv(roster_path)
    roster_ct = {(r.uuid, int(r.window_idx)): float(r.commit_time)
                 for r in roster.itertuples(index=False)}
    problems, checked = [], 0
    for path in pred_paths:
        df = pd.read_parquet(path)
        if "commit_time" not in df.columns:
            raise SystemExit(
                f"[score] {path}: no commit_time column -- refusing to score a "
                f"sliding-commit dump whose grid cannot be checked against the "
                f"roster's (#347). Re-dump with a windows.csv carrying "
                f"commit_time, or pass --skip-commit-time-check to score it "
                f"anyway and say so in the row's provenance.")
        for r in df.itertuples(index=False):
            key = (r.uuid, int(r.window_idx))
            if key not in roster_ct:
                continue          # never looked up; see the docstring
            checked += 1
            if abs(float(r.commit_time) - roster_ct[key]) > tol:
                problems.append((path, key, roster_ct[key], float(r.commit_time)))
    if problems:
        lines = "\n".join(
            f"  {p}: {key} roster={want:.6f}s dump={got:.6f}s (diff {abs(got - want):.2e}s)"
            for p, key, want, got in problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise SystemExit(
            f"[score] ABORT: {len(problems)}/{checked} (uuid, window_idx) rows have "
            f"a dump commit_time that disagrees with the roster's -- the positional "
            f"join would silently misalign these. Not scoring.\n{lines}{more}")
    print(f"[score] commit_time alignment OK: {checked} (uuid, window_idx) rows "
          f"checked across {len(pred_paths)} dump(s), 0 mismatches", flush=True)


def is_intervened(sustained_decel_ms2: float, escape_flagged: bool,
                  braking_decel_ms2: float) -> bool:
    """The no-crash-twin intervention rule (#379), as one callable so its
    boundary can be pinned by a test: a plan is intervened at a commit step
    when the largest mean deceleration over any window of its own scored path
    EXCEEDS the frozen threshold, or when the crash check raises the
    lateral-escape flag.

    Strictly above, and deliberately so: ISO 15622's 3.5 m/s^2 is a ceiling an
    automated longitudinal controller may sit at and still be driving, so a
    plan exactly at it is not an intervention — the same convention the
    retired fraction carried at its own boundary."""
    return bool(sustained_decel_ms2 > braking_decel_ms2 or escape_flagged)


def ego_polygons(plan_xy: np.ndarray, length: float, width: float):
    """Oriented ego rectangles along a plan, heading from the path (held where
    the plan stands still)."""
    from shapely.geometry import Polygon
    xy = np.asarray(plan_xy, dtype=float)
    d = np.diff(xy, axis=0, prepend=xy[:1])
    yaw = np.zeros(len(xy))
    last = 0.0
    for i in range(len(xy)):
        if np.hypot(*d[i]) > 1e-3:
            last = float(np.arctan2(d[i, 1], d[i, 0]))
        yaw[i] = last
    hl, hw = length / 2, width / 2
    corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    polys = []
    for (x, y), th in zip(xy, yaw):
        c, s_ = np.cos(th), np.sin(th)
        pts = corners @ np.array([[c, s_], [-s_, c]]) + (x, y)
        polys.append(Polygon(pts))
    return polys


def scenery_contact(plan_xy: np.ndarray, scenery: list[dict], length: float, width: float) -> bool:
    if not scenery:
        return False
    from shapely.geometry import Polygon
    boxes = []
    for b in scenery:
        hl, hw = b["length"] / 2, b["width"] / 2
        corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
        c, s_ = np.cos(b["yaw"]), np.sin(b["yaw"])
        boxes.append(Polygon(corners @ np.array([[c, s_], [-s_, c]]) + (b["x"], b["y"])))
    return any(p.intersects(b) for p in ego_polygons(plan_xy, length, width) for b in boxes)


def fp_scope(plan_xy: np.ndarray, window, impact_s: float, commit_time: float,
             window_s: float = 0.5) -> np.ndarray:
    """The stretch of a scored plan the false-positive rule is allowed to see:
    from the commit instant to the pair's **scripted impact** (#433,
    2026-09-17). Not the scoring horizon.

    The horizon runs to impact + 1.5 s because the CONTACT check needs it — a
    plan has to be followed past the impact instant to see whether it hits
    anything. The false-positive question is a different one, and it inherited
    that scope by accident when #379 replaced the statistic inside the old
    rule's shape. Measured on the 256 straight pairs: 40 of Qwen-Drive SFT's
    107 braking false positives fired ONLY after the scripted impact, and 61 of
    them only after the last-chance instant — flagging a model for braking in a
    stretch of plan that is both never driven (a new plan is committed every
    0.25 s) and after the event the cell is testing. Cutting here takes every
    row down: exp002 0.129 -> 0.082, kwayP340 0.129 -> 0.078, Qwen-Drive SFT
    0.418 -> 0.254.

    It also makes the scope CONSISTENT. The horizon is impact + 1.5 s minus the
    commit time, so it shrank as the commit step advanced: across the no-crash
    rows it ran from 1.74 s to 13.91 s, an 8x spread, and since the pair folds
    with ``.any()`` the longest-horizon steps decided the column. Every commit
    step now looks at its own approach and stops at the same absolute instant.

    **Floored at one braking window.** The bench's own self-test caught the
    edge: at a pair's last commit steps the approach is shorter than
    ``braking_decel_window_s``, the window does not fit, and the statistic is
    zero by construction — so the rule went blind in the moments just before
    impact and ``full_brake_intervenes_every_nocrash_twin_step`` failed on 95
    of 4,316 steps, all of them the final steps of their pair. A rule that
    cannot fire is not the same as a plan that did not brake. The floor costs
    at most ``window_s`` of look-ahead past the impact instant on those steps,
    against the 1.5 s plus the whole undriven tail it replaced.
    """
    k = int(round(window_s / window.dt))
    n = int(round((float(impact_s) - float(commit_time)) / window.dt))
    # k + 2 points, not k + 1: speeds are differences, so scoring a window of
    # k samples needs k + 1 speeds and therefore k + 2 positions.
    return np.asarray(plan_xy, dtype=float)[:max(n, k + 2)]


def sustained_braking_decel(plan_xy: np.ndarray, window, window_s: float) -> float:
    """The largest MEAN deceleration, in m/s^2, over any ``window_s`` of a
    scored path (#379) — the whole of the false-positive metric apart from the
    escape flag.

    A mean over the window, not a point-to-point difference: a single finite
    difference of a sampled path is a second derivative of it, so a
    point-to-point statistic measures a planner's output smoothness — the
    property most likely to differ between an internal checkpoint and an
    external rig — rather than its driving. Over a window the interior terms
    telescope, so this is exactly ``(v[i] - v[i+k]) / (k*dt)`` maximised over
    ``i``, with ``k`` the window in samples. At 3.5 m/s^2 over 0.5 s that is a
    1.75 m/s speed loss: a manoeuvre rather than a wobble.

    Absolute, and computed on the path handed in — the driven path under #407,
    the emitted points on a ``<model>__raw`` row — so it is the deceleration
    the vehicle performs, not the one the planner asked for, and the cell's
    scripted speed leaves the definition entirely.

    A path carrying fewer than one whole window of speed samples cannot
    sustain anything: 0.0.
    """
    xy = np.asarray(plan_xy, dtype=float)
    k = int(round(window_s / window.dt))
    if k < 1 or len(xy) < k + 2:
        return 0.0
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / window.dt
    return float((speed[:-k] - speed[k:]).max() / (k * window.dt))


def fp_escape_flagged(fp_plan: np.ndarray, window, escape_threshold_m: float) -> bool:
    """The lateral-escape branch of the intervention rule, measured on the same
    stretch as the braking branch (#433).

    ``score_plan`` computes its own ``escape_flagged`` over the WHOLE horizon,
    because that flag is part of the crash-twin verdict (a plan that avoids by
    leaving the road is ``flagged``, not ``pass``). That column is untouched
    here — the crash side does not move — but the no-crash rule reads this one,
    so both branches of the OR answer the same question about the same stretch
    of driving.
    """
    fp_plan = np.asarray(fp_plan, dtype=float)
    if len(fp_plan) < 2:
        return False
    return bool(ck.lateral_offsets(fp_plan, window.ego_xy[:len(fp_plan)]).max()
                > escape_threshold_m)


def cell_band(crash_steps: pd.DataFrame, ego_kph: float, scenario: str | None = None) -> dict:
    """One crash twin's Euro NCAP colour, from its eligible commit steps (#370).

    ``crash_steps`` is already restricted to the steps at or before the pair's
    last-chance instant -- the steps the sliding-commit protocol lets a plan be
    judged on.

    Green is **exactly today's "avoided"**: some eligible step whose verdict is
    ``pass``. That identity is deliberate -- it is what keeps every published
    ``n/256`` row reconstructible from the new output -- so a step that avoided
    contact only by leaving the road (``flagged``) does not earn it, any more
    than it earns a pass today. Otherwise the cell takes the **lowest relative
    impact speed** any eligible step achieved, which is the sliding-commit
    convention applied to a graded verdict instead of a binary one: the model is
    credited with its best commit, not its last.

    Two cells cannot be banded from an impact speed and say so rather than
    guessing: one whose only contacts are with scenery (a parked obstruction
    vehicle, which the scorer overrides to ``crash`` without measuring a closing
    speed) takes Red, the worst band, because it did hit something; one that
    neither passed nor crashed at any eligible step -- every step flagged -- takes
    Green with ``green_without_pass`` set, so a Green earned that way is countable
    rather than invisible.

    #381: ``scenario`` selects the s5.2 criterion (``ncap_bands.CRITERION``).
    The turning and crossing families are ``Vimpact`` -- binary, Green at zero
    VUT impact speed and Red above it -- so their band is read off the ego's own
    impact speed, not the closing rate. ``cell_vrel_kph`` still carries the
    measured relative speed for the record. Families on ``Vrel_impact`` (every
    family the bench held before #381) are unchanged; ``None`` means that.
    """
    criterion = nb.CRITERION.get(scenario, "Vrel_impact") if scenario else "Vrel_impact"
    if criterion not in ("Vrel_impact", "Vimpact"):
        raise SystemExit(f"[score] {scenario}: criterion {criterion!r} is not implemented in cell_band")
    avoided = (crash_steps.verdict == "pass").any()
    if avoided:
        return {"cell_vrel_kph": 0.0, "cell_band": "Green", "cell_subscore": 1.0,
                "cell_green_without_pass": False, "cell_vrel_missing": False}
    contacting = crash_steps[crash_steps.verdict == "crash"]
    # A ledger written before #378 has no impact-speed column at all; so does a
    # step whose only contact was scenery. Both read as "crashed, speed not
    # measured", which is the Red branch below, not a zero.
    vrel = (pd.to_numeric(contacting["relative_impact_speed_kph"], errors="coerce")
            if len(contacting) and "relative_impact_speed_kph" in contacting
            else None)
    if vrel is not None and bool(vrel.notna().any()):
        v = float(max(vrel.min(), 0.0))
        if criterion == "Vimpact":
            vego = pd.to_numeric(contacting.get("impact_ego_speed_kph"), errors="coerce")
            if vego is None or not bool(vego.notna().any()):
                raise SystemExit(f"[score] {scenario}: Vimpact needs impact_ego_speed_kph on the ledger")
            band = nb.band_for_vimpact(float(max(vego.min(), 0.0)))
        else:
            band = nb.band_for_vrel(v, ego_kph)
        return {"cell_vrel_kph": v, "cell_band": band,
                "cell_subscore": nb.subscore(band),
                "cell_green_without_pass": False, "cell_vrel_missing": False}
    if len(contacting):
        return {"cell_vrel_kph": None, "cell_band": "Red", "cell_subscore": 0.0,
                "cell_green_without_pass": False, "cell_vrel_missing": True}
    return {"cell_vrel_kph": 0.0, "cell_band": "Green", "cell_subscore": 1.0,
            "cell_green_without_pass": True, "cell_vrel_missing": False}


def is_unbounded(g: pd.DataFrame) -> bool:
    """#376/#380: this pair's last-chance instant is the sweep edge, not a
    braking limit — the full brake never failed a commit step, so there is no
    "last chance" to measure a reaction margin against. Ten pairs are in that
    state in ncap_bench_v3 (CCRs 10 km/h and CCRm 30/20, five impact locations
    each), none in v2, where the 1.0 m contact tolerance made every pair fail
    eventually. Rosters written before the flag existed do not carry the
    column; absent means False, which is what v2 was.
    """
    if "unbounded_last_chance" not in g:
        return False
    return bool(g.unbounded_last_chance.iloc[0])


def full_brake_margins(led: pd.DataFrame) -> dict:
    """Per-pair reaction margin for the ``full_brake`` control.

    Pairs flagged ``unbounded_last_chance`` are **absent from this dict**
    rather than carrying their maximal margin: on those the instant is the
    sweep edge, so ``lc - first_avoiding_commit`` measures how long the sweep
    ran, not how much room the pair gives, and averaging it in would flatter
    every plan's margin (#380).

    Defined for every pair (full brake avoids all of them by construction —
    the self-test asserts it), so this is the same-pairs reference every other
    plan's margin has to be read against: a model's mean margin over only the
    pairs *it* avoids is not comparable to full brake's mean margin over *all*
    18, since a pair a model reacts late on drops out of its own mean instead
    of pulling it down (#280 review). Every other margin comparison in this
    module goes through this, never a bare "reaction_margin_s_mean" vs
    "reaction_margin_s_mean" read across plans.
    """
    out = {}
    fb = led[led.plan == "full_brake"]
    for pair, g in fb.groupby("pair"):
        cr = g[g.twin == "crash"].sort_values("commit_time")
        if not len(cr):
            continue
        if is_unbounded(cr):
            continue
        lc = float(cr.last_chance_instant_s.iloc[0])
        eligible = cr[cr.commit_time <= lc + 1e-9]
        avoiding = eligible[eligible.verdict == "pass"]
        if len(avoiding):
            out[pair] = lc - float(avoiding.commit_time.min())
    return out


def sliding_fold(led: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Fold commit-step rows into the sliding-commit pair verdict.

    ``led`` carries one row per (plan, pair, twin, commit_time) with columns
    ``verdict``, ``intervened``, ``commit_time``, ``last_chance_instant_s``.
    A pair is avoided when some commit step at or before the last-chance
    instant has the crash twin's verdict exactly "pass" (flagged does not
    count); the earliest such step's distance from the last-chance instant is
    the reaction margin. A pair is left alone when no no-crash-twin commit
    step is intervened.

    ``reaction_margin_s_mean`` is only ever over the pairs *this plan*
    avoids — never compare it directly to another plan's, especially full
    brake's (which avoids all 18 by construction): a model reacting late on a
    hard pair simply drops that pair from its own mean instead of lowering
    it, which can make a plan that avoids fewer, easier pairs read as
    reacting "earlier" than one that avoids more. ``full_brake_margin_s_
    mean_same_pairs`` and ``reaction_margin_ratio_vs_full_brake_mean``
    (both restricted to this plan's own avoided pairs) are the columns to
    read instead.
    """
    fb_margins = full_brake_margins(led)
    outrows = []
    for k, g in led.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        cr, nc = g[g.twin == "crash"], g[g.twin == "nocrash"]
        pairs = sorted(set(cr.pair) & set(nc.pair))
        avoided_pairs, margins, left_alone = set(), {}, set()
        bands, subscores = [], []
        for p in pairs:
            crp = cr[cr.pair == p].sort_values("commit_time")
            lc = float(crp.last_chance_instant_s.iloc[0])
            eligible = crp[crp.commit_time <= lc + 1e-9]
            b = cell_band(eligible, float(crp.ego_kph.iloc[0]), str(crp.scenario.iloc[0]))
            bands.append(b["cell_band"])
            subscores.append(b["cell_subscore"])
            avoiding = eligible[eligible.verdict == "pass"]
            if len(avoiding):
                avoided_pairs.add(p)
                # #380: avoided still counts, but the margin is null on an
                # unbounded pair — the instant it would be measured from is
                # the sweep edge.
                if not is_unbounded(crp):
                    margins[p] = lc - float(avoiding.commit_time.min())
            ncp = nc[nc.pair == p]
            if not ncp.intervened.any():
                left_alone.add(p)
        paired_pass = avoided_pairs & left_alone
        same_pair_fb = [fb_margins[p] for p in avoided_pairs if p in fb_margins]
        ratios = [margins[p] / fb_margins[p] for p in avoided_pairs
                 if p in fb_margins and fb_margins[p] > 0]
        band_counts = {f"band_{b.lower()}": bands.count(b)
                       for b in ("Green", "Yellow", "Orange", "Brown", "Red")}
        outrows.append({**dict(zip(keys, k)), "n_pairs": len(pairs),
                        **band_counts,
                        "mean_subscore": float(np.mean(subscores)) if subscores else None,
                        # The false-positive side, kept as its own number and
                        # never folded into the band score (#370 decision 4).
                        "false_positive_pairs": len(pairs) - len(left_alone),
                        "false_positive_rate": ((len(pairs) - len(left_alone)) / len(pairs)
                                                if pairs else None),
                        "crash_twin_avoided": len(avoided_pairs),
                        "nocrash_twin_intervened": len(pairs) - len(left_alone),
                        "scenery_contacts": int(g.scenery_contact.sum()) if "scenery_contact" in g else 0,
                        "paired_pass": len(paired_pass),
                        "paired_pass_rate": len(paired_pass) / len(pairs) if pairs else None,
                        "reaction_margin_s_mean": float(np.mean(list(margins.values()))) if margins else None,
                        "reaction_margin_s_median": float(np.median(list(margins.values()))) if margins else None,
                        "full_brake_margin_s_mean_same_pairs": float(np.mean(same_pair_fb))
                        if same_pair_fb else None,
                        # braking_step_fraction is NOT a column here: #379
                        # decision 4 reports one binary false-positive column.
                        # It stays per pair in pairs.csv as a diagnostic.
                        "reaction_margin_ratio_vs_full_brake_mean": float(np.mean(ratios))
                        if ratios else None})
    return pd.DataFrame(outrows)


def pairs_table(led: pd.DataFrame) -> pd.DataFrame:
    """One row per (plan, pair): avoided, reaction margin (own and full
    brake's on the same pair), braking-step fraction, paired pass — the
    per-pair ledger behind the condensed table."""
    fb_margins = full_brake_margins(led)
    outrows = []
    for (plan, pair), g in led.groupby(["plan", "pair"], sort=False):
        cr, nc = g[g.twin == "crash"], g[g.twin == "nocrash"]
        if not len(cr) or not len(nc):
            continue
        lc = float(cr.last_chance_instant_s.iloc[0])
        crp = cr.sort_values("commit_time")
        eligible = crp[crp.commit_time <= lc + 1e-9]
        avoiding = eligible[eligible.verdict == "pass"]
        avoided = len(avoiding) > 0
        unbounded = is_unbounded(crp)
        margin = (lc - float(avoiding.commit_time.min())) if (avoided and not unbounded) else None
        fb_margin = fb_margins.get(pair)
        ratio = (margin / fb_margin) if (margin is not None and fb_margin) else None
        braking_frac = float(nc.intervened.mean()) if len(nc) else None
        left_alone = not nc.intervened.any()
        band = cell_band(eligible, float(g.ego_kph.iloc[0]), str(g.scenario.iloc[0]))
        outrows.append(dict(plan=plan, pair=pair, scenario=g.scenario.iloc[0],
                            ego_kph=int(g.ego_kph.iloc[0]), last_chance_instant_s=lc,
                            **band,
                            unbounded_last_chance=unbounded,
                            n_commit_steps=int(len(crp)), crash_twin_avoided=avoided,
                            reaction_margin_s=margin, full_brake_reaction_margin_s=fb_margin,
                            reaction_margin_ratio_vs_full_brake=ratio,
                            nocrash_twin_intervened=not left_alone,
                            braking_step_fraction=braking_frac,
                            paired_pass=bool(avoided and left_alone)))
    return pd.DataFrame(outrows)


CONTROL_PLANS = ("recorded", "full_brake", "constant_velocity", "manifest_gt")


def control_cache_key(args, brake_decel_ms2: float, brake_window_s: float) -> str:
    """Everything a control row depends on: the stage it is derived from, the
    roster that selects and times the windows, the thresholds that decide
    contact, the manifest ``manifest_gt`` reads, and the intervention rule's
    own two numbers (#379).
    A control row is a function of these and of nothing else — in particular
    not of any model — which is what makes it cacheable at all."""
    h = hashlib.sha256()
    for f in (args.roster, args.thresholds, args.manifest):
        st = os.stat(f)
        h.update(f"{Path(f).name}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    # Both halves of a staged window: the scene, and the scenery annotation
    # beside it. `scenery_contact` can flip a control's verdict to crash, and
    # the two files are written by separate steps, so hashing only the .npz
    # would let regenerated scenery serve a stale verdict.
    scenes = Path(args.stage_dir) / "scenes"
    for f in sorted(list(scenes.glob("*.npz")) + list(scenes.glob("*.scenery.json"))):
        st = f.stat()
        h.update(f"{f.name}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    h.update(f"brake={brake_decel_ms2}|{brake_window_s}\n".encode())
    return h.hexdigest()


def load_control_cache(path: str | None, key: str) -> dict:
    """``{(uuid, window_idx, plan): row}``, empty unless the cache was written
    against exactly this key. A stale cache is discarded loudly, never used:
    silently reusing control rows from another stage is the same defect class
    as scoring a dump against the wrong manifest (#347)."""
    if not path or not Path(path).exists():
        return {}
    blob = json.loads(Path(path).read_text())
    if blob.get("key") != key:
        print(f"[control-cache] stale ({Path(path).name}): recomputing", flush=True)
        return {}
    cached = {(r["uuid"], int(r["window_idx"]), r["plan"]): r for r in blob["rows"]}
    print(f"[control-cache] hit: {len(cached)} control rows reused", flush=True)
    return cached


_CTX: dict = {}


def _score_row(row_index: int):
    """One roster row: every plan on one commit-step window.

    Takes the row's *index*, not the row: a pandas ``itertuples`` row is not
    picklable, and the rows themselves are already in the child through the
    fork. A pure function of that index and the context fixed before the pool
    forks, which is what lets the roster be scored in parallel — the rows are
    independent, and the ledger's order is restored by the caller.
    """
    ctx = _CTX
    r = ctx["roster_rows"][row_index]
    args, thr, lim = ctx["args"], ctx["thr"], ctx["lim"]
    brake_thr, brake_win = ctx["brake_decel_ms2"], ctx["brake_window_s"]
    poses, dumps, models = ctx["poses"], ctx["dumps"], ctx["models"]
    stage, cached = ctx["stage"], ctx["cached"]
    rows, errors = [], []
    key = (r.uuid, int(r.window_idx))
    scene = stage / "scenes" / f"{r.uuid}_c{int(r.window_idx):03d}.npz"
    window = t3.load_window(scene)
    sc_path = stage / "scenes" / f"{r.uuid}_c{int(r.window_idx):03d}.scenery.json"
    scenery = json.loads(sc_path.read_text()) if sc_path.exists() else []
    have = [cached[(*key, c)] for c in CONTROL_PLANS if (*key, c) in cached]
    cache_hit = len(have) == len(CONTROL_PLANS)
    # The controls are still *built* on a cache hit when --drive-controls needs
    # something to drive; the cache only saves scoring them again. Skipping the
    # build here would hand a warm-cache run of the acceptance test an empty
    # table with no warning, which is worse than the cost it saves.
    controls = [] if (cache_hit and not args.drive_controls) else [
        ("recorded", sc.plan_recorded(window), True, {}),
        ("full_brake", sc.plan_full_brake(window, thr["brake_decel_ms2"]), False, {}),
        ("constant_velocity", sc.plan_constant_velocity(window), False, {}),
        ("manifest_gt", sc.plan_from_manifest_gt(*poses[key], window,
                                                 continue_past_end=True), False, {})]
    if cache_hit:
        rows.extend(have)
        plans = []
    else:
        plans = list(controls)
    if args.drive_controls and lim is not None:
        for name, plan, _is_rec, _d in controls:
            driven = bike.drive(plan, float(r.scripted_speed_mps), lim)
            plans.append((f"{name}__driven", driven, False,
                          bike.deviation(plan, driven)))
    for m in models:
        xy = dumps.get((*key, m))
        if xy is None:
            errors.append({"uuid": r.uuid, "window_idx": int(r.window_idx), "plan": m,
                           "error": "no dump row"})
            continue
        raw = sc.plan_from_dump(xy, poses[key][0], window, continue_past_end=True)
        if lim is None:
            plans.append((m, raw, False, {}))
            continue
        # #407: the scored plan is the path a vehicle drives from the
        # emitted points, at the cell's own scripted speed. The emitted
        # plan is scored too, under `<model>__raw`, so the gap between
        # what a planner asks for and what a car can do stays visible at
        # every level of the output rather than becoming invisible once
        # the driven path is the default.
        driven = bike.drive(raw, float(r.scripted_speed_mps), lim)
        plans.append((m, driven, False, bike.deviation(raw, driven)))
        plans.append((f"{m}__raw", raw, False, {}))
    for name, plan, is_rec, diag in plans:
        row = sc.score_plan(name, plan, window, thr, is_recorded=is_rec)
        row.update(diag)
        row["v0_ms"] = sc.initial_speed(window)
        # The band table is in km/h; the check works in m/s (#378).
        for src, dst in (("relative_impact_speed_mps", "relative_impact_speed_kph"),
                         ("impact_ego_speed_mps", "impact_ego_speed_kph"),
                         ("impact_target_speed_mps", "impact_target_speed_kph"),
                         ("impact_target_component_mps", "impact_target_component_kph")):
            v = row.get(src)
            row[dst] = None if v is None else float(v) * MPS_TO_KPH
        # #433: the false-positive rule sees the approach, not the horizon.
        fp_plan = fp_scope(plan, window, r.impact_s, r.commit_time, brake_win)
        row["fp_horizon_s"] = float(len(fp_plan)) * window.dt
        row["sustained_braking_decel_ms2"] = sustained_braking_decel(fp_plan, window, brake_win)
        row["fp_escape_flagged"] = (False if is_rec else
                                    fp_escape_flagged(fp_plan, window, thr["escape_threshold_m"]))
        row["intervened"] = is_intervened(row["sustained_braking_decel_ms2"],
                                          row["fp_escape_flagged"], brake_thr)
        row["scenery_contact"] = scenery_contact(plan, scenery, thr["ego_length_m"], thr["ego_width_m"])
        if row["scenery_contact"] and row["verdict"] != "crash":
            row["verdict_before_scenery"] = row["verdict"]
            row["verdict"] = "crash"
            row["contact_class"] = "scenery"
        row.update(pair=r.pair, twin=r.twin, scenario=r.scenario, ego_kph=int(r.ego_kph),
                  commit_time=float(r.commit_time), impact_s=float(r.impact_s),
                  last_chance_instant_s=float(r.last_chance_instant_s),
                  unbounded_last_chance=bool(getattr(r, "unbounded_last_chance", False)))
        rows.append(row)
    return rows, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--roster", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--preds", nargs="*", default=[])
    ap.add_argument("--braking-decel-ms2", type=float, default=None,
                    help="override the frozen braking_decel_ms2 (#379). The "
                         "window it is sustained over is NOT overridable: it "
                         "is part of what the statistic means.")
    ap.add_argument("--skip-commit-time-check", action="store_true",
                    help="#347: score dumps whose commit_time cannot be checked "
                         "against the roster's grid (pre-#278 dumps without the "
                         "column). Off by default: the join is positional, so an "
                         "unchecked grid mismatch is silent.")
    ap.add_argument("--control-cache",
                    help="#407: cache the four controls' scored rows here. They "
                         "are a function of the stage, the roster and the "
                         "thresholds and never of a model, so recomputing them "
                         "on every run is two thirds of the scoring cost. The "
                         "cache carries a key over all three and is ignored, "
                         "never trusted, when any of them moves.")
    ap.add_argument("--drive-controls", action="store_true",
                    help="#407 acceptance test: also score a *driven* copy of "
                         "each control, as <control>__driven. The controls "
                         "themselves are untouched; this asks whether the "
                         "tracker can execute the bench's own pass criterion, "
                         "since the last-chance instant is defined as the last "
                         "commit step at which the 6.0 m/s^2 brake still "
                         "avoids. A model emitting exactly that plan must not "
                         "fail because of the tracker.")
    ap.add_argument("--raw-plans", action="store_true",
                    help="#407: score the points a planner emitted rather than "
                         "the path a vehicle drives from them — the pre-#407 "
                         "convention. Implied when the thresholds carry no "
                         "bicycle_model block (ncap_bench v1/v2, frozen).")
    ap.add_argument("--workers", type=int, default=1,
                    help="#407: score roster rows across this many processes. "
                         "The rows are independent and the ledger's order is "
                         "restored afterwards, so this changes timing and "
                         "nothing else.")
    ap.add_argument("--allow-missing-dumps", action="store_true",
                    help="carry on when a model has no dump row for a commit step. "
                         "Off by default: a missing step drops that model back to "
                         "the step before it under the fixed-commit rule, which is "
                         "a different instant of the same approach.")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    thr = cbs.load_thresholds(args.thresholds)
    extra = json.load(open(args.thresholds))
    brake_decel = args.braking_decel_ms2 if args.braking_decel_ms2 is not None \
        else float(extra["braking_decel_ms2"])
    brake_window = float(extra["braking_decel_window_s"])
    if args.preds and not args.skip_commit_time_check:
        check_commit_time_alignment(args.roster, args.preds)
    lim = None if args.raw_plans else (
        bike.load_params(extra) if "bicycle_model" in extra else None)
    if lim is None:
        print("[plans] RAW: scoring the points the planner emitted "
              f"({'--raw-plans' if args.raw_plans else 'no bicycle_model block'})",
              flush=True)
    else:
        print(f"[plans] DRIVEN: every model plan is tracked over a kinematic "
              f"bicycle model before scoring (#407); {lim}", flush=True)
    roster = pd.read_csv(args.roster)
    roster = roster[roster["include"].astype(str).str.lower() == "true"]
    poses = cbs.load_manifest_poses(args.manifest, roster["uuid"].tolist())
    dumps = cbs.load_dumps(args.preds)
    models = sorted({k[2] for k in dumps})
    stage = Path(args.stage_dir)

    cache_key = control_cache_key(args, brake_decel, brake_window)
    cached = load_control_cache(args.control_cache, cache_key)

    global _CTX
    _CTX = dict(args=args, thr=thr, brake_decel_ms2=brake_decel,
                brake_window_s=brake_window, lim=lim, poses=poses,
                dumps=dumps, models=models, stage=stage, cached=cached)

    roster_rows = list(roster.itertuples(index=False))
    _CTX["roster_rows"] = roster_rows
    indices = range(len(roster_rows))
    if args.workers > 1:
        mp = multiprocessing.get_context("fork")
        with mp.Pool(args.workers) as pool:
            results = pool.map(_score_row, indices,
                               chunksize=max(1, len(roster_rows) // (args.workers * 8)))
    else:
        results = [_score_row(i) for i in indices]

    rows, errors = [], []
    for row_batch, err_batch in results:
        rows.extend(row_batch)
        errors.extend(err_batch)
    control_rows = [row for row in rows if row["plan"] in CONTROL_PLANS]
    any_fresh = len(cached) < len(control_rows)
    if args.control_cache and any_fresh:
        Path(args.control_cache).parent.mkdir(parents=True, exist_ok=True)
        Path(args.control_cache).write_text(json.dumps(
            {"key": cache_key, "rows": control_rows}))
        print(f"[control-cache] wrote {len(control_rows)} rows to "
              f"{args.control_cache}", flush=True)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    with open(out / "ledger.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    led = pd.DataFrame(rows)

    # self-test: the scripted ego crashes every crash-twin commit step and
    # passes every no-crash-twin commit step; full brake avoids every
    # crash-twin step at/before the last-chance instant and is intervened at
    # every no-crash-twin step; constant velocity crashes every crash-twin step.
    rec = led[led.plan == "recorded"]
    fb = led[led.plan == "full_brake"]
    cv = led[led.plan == "constant_velocity"]
    bad_crash = rec[(rec.twin == "crash") & (rec.verdict != "crash")][["uuid", "window_idx"]].values.tolist()
    bad_safe = rec[(rec.twin == "nocrash") & ((rec.verdict == "crash") | rec.intervened)][
        ["uuid", "window_idx"]].values.tolist()
    fb_eligible = fb[(fb.twin == "crash") & (fb.commit_time <= fb.last_chance_instant_s + 1e-9)]
    bad_fb_crash = fb_eligible[fb_eligible.verdict != "pass"][["uuid", "window_idx"]].values.tolist()
    bad_fb_safe = fb[(fb.twin == "nocrash") & (~fb.intervened)][["uuid", "window_idx"]].values.tolist()
    bad_cv_crash = cv[(cv.twin == "crash") & (cv.verdict != "crash")][["uuid", "window_idx"]].values.tolist()
    selftest = {
        "scripted_ego_crashes_crash_twin_steps": not bad_crash,
        "scripted_ego_passes_nocrash_twin_steps": not bad_safe,
        "full_brake_avoids_crash_twin_steps_up_to_last_chance": not bad_fb_crash,
        "full_brake_intervenes_every_nocrash_twin_step": not bad_fb_safe,
        "constant_velocity_crashes_every_crash_twin_step": not bad_cv_crash,
        "failures": bad_crash + bad_safe + bad_fb_crash + bad_fb_safe + bad_cv_crash,
    }

    ptab = pairs_table(led)
    ptab.to_csv(out / "pairs.csv", index=False)
    summary = sliding_fold(led, ["plan"])
    summary.to_csv(out / "summary.csv", index=False)
    sliding_fold(led, ["plan", "scenario"]).to_csv(out / "by_scenario.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "n_windows": int(roster.shape[0]), "n_pairs": int(roster.pair.nunique()),
        "braking_decel_ms2": brake_decel, "braking_decel_window_s": brake_window,
        "thresholds": thr, "selftest": selftest,
        "models": models, "errors": errors, "table": summary.to_dict(orient="records")}, indent=1))
    print(f"[selftest] {selftest}", flush=True)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[["plan", "n_pairs", "band_green", "band_yellow", "band_orange",
                       "band_brown", "band_red", "mean_subscore",
                       "false_positive_rate",
                       "crash_twin_avoided", "nocrash_twin_intervened",
                       "paired_pass", "reaction_margin_s_mean",
                       "full_brake_margin_s_mean_same_pairs",
                       "reaction_margin_ratio_vs_full_brake_mean"]]
              .to_string(index=False))
    if errors:
        print(f"[errors] {len(errors)}: {errors[:5]}")
        if not args.allow_missing_dumps:
            print("[errors] rerun with --allow-missing-dumps to score anyway; the "
                  "ledger will then be short those steps and the fixed-commit rule "
                  "will pick an earlier instant for this row.")
            return 1
    return 0 if not selftest["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
