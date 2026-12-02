#!/usr/bin/env python3
"""Score plans on the pilot crash roster — controls and prediction dumps (#199).

Reads the windows frozen by ``crash_bench_stage.py``, builds the kinematic
controls, re-anchors any prediction dumps against the manifest, and runs every
registered metric (crash verdict, ADE, ...) on each (clip, plan) pair.

    python scripts/crash_bench_score.py \
        --stage-dir /mnt/data/badas/crashbench/v2_revalidated \
        --roster benchmarks/crash_pilot_v1/roster_pilot_v1.csv \
        --thresholds benchmarks/crash_pilot_v1/frozen_thresholds.json \
        --manifest /mnt/data/recon-mining/full_run_v1/manifest.parquet \
        --preds /path/preds.parquet [...] \
        --out-dir /path/out

Writes ``ledger.jsonl`` (one row per clip x plan), ``summary.csv`` and
``summary.json`` (per-plan table + the thresholds that produced it).

``--partner-model`` says what the recorded agents do after the labelled impact
(#207). ``replay`` is the #189 default and what the published rows used;
``freeze_contact`` holds the collision partner alone at its pre-impact pose, so
the ego is not credited for clearance the crash itself opened while uninvolved
traffic keeps replaying; ``freeze_all`` holds everything, which over-reaches.
``--cap-horizon-at-impact`` stops scoring a band after the impact instead. All
default off: the ledger's ``partner_model`` column says which produced the row.

``--verify-selftest <selftest.jsonl>`` checks the recorded and full-brake rows
against a frozen self-test run and exits non-zero on any disagreement — the
scorer must reproduce the gate before a model row means anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from badas_autonomy.evaluation.crash import check as ck      # noqa: E402
from badas_autonomy.evaluation.crash import score as sc      # noqa: E402
from badas_autonomy.evaluation.crash import selftest as st   # noqa: E402
from badas_autonomy.evaluation.crash import tier3 as t3      # noqa: E402

CONTROLS = ("recorded", "full_brake", "constant_velocity", "manifest_gt")


def load_thresholds(path: str | None) -> dict:
    thr = {"contact_tolerance_m": ck.CONTACT_TOLERANCE_M,
           "escape_threshold_m": ck.ESCAPE_THRESHOLD_M,
           "ego_length_m": ck.EGO_LENGTH_M, "ego_width_m": ck.EGO_WIDTH_M,
           "brake_decel_ms2": ck.FULL_BRAKE_DECEL_MS2}
    if path:
        thr.update({k: v for k, v in json.load(open(path)).items() if k in thr})
    return thr


def load_manifest_poses(manifest: str, uuids: list[str]) -> dict:
    import pyarrow.parquet as pq
    t = pq.read_table(manifest,
                      columns=["uuid", "window_idx", "present_pose_ego",
                               "future_pose_ego"],
                      filters=[("uuid", "in", sorted(set(uuids)))])
    poses = {}
    for i in range(t.num_rows):
        key = (t["uuid"][i].as_py(), int(t["window_idx"][i].as_py()))
        poses[key] = (np.array(t["present_pose_ego"][i].as_py(), dtype=np.float64),
                      np.array(t["future_pose_ego"][i].as_py(), dtype=np.float64))
    return poses


def load_dumps(paths: list[str]) -> dict:
    """{(uuid, window_idx, model): (64, 2) window-start xy}."""
    out = {}
    for p in paths:
        df = pd.read_parquet(p)
        for r in df.itertuples(index=False):
            key = (r.uuid, int(r.window_idx), str(r.model))
            if key in out:
                raise ValueError(f"duplicate dump row for {key} in {p}")
            out[key] = np.asarray(list(r.pred_xy), dtype=np.float64)
    return out


def verify_against_selftest(rows: list[dict], selftest_path: str,
                            atol: float = 1e-6) -> list[str]:
    ref = {}
    with open(selftest_path) as fh:
        for line in fh:
            r = json.loads(line)
            ref[(r["uuid"], int(r["window_idx"]))] = r
    problems = []
    for r in rows:
        key = (r["uuid"], r["window_idx"])
        s = ref.get(key)
        if s is None or s.get("status") == "error":
            problems.append(f"{key}: not in self-test")
            continue
        if r["plan"] == "recorded":
            pairs = [("crashed", s.get("gt_crashed")),
                     ("first_contact_s", s.get("first_contact_s")),
                     ("min_distance_m", s.get("min_distance_m")),
                     ("n_contacts", s.get("n_contacts"))]
        elif r["plan"] == "full_brake" and "full_brake" in s:
            fb = s["full_brake"]
            pairs = [(k, fb.get(k)) for k in
                     ("verdict", "crashed", "first_contact_s", "min_distance_m",
                      "lateral_escape_m", "escape_flagged")]
        else:
            continue
        for k, want in pairs:
            got = r.get(k)
            same = (got == want) if not isinstance(want, float) else (
                got is not None and abs(float(got) - want) <= atol)
            if not same:
                problems.append(f"{key} {r['plan']}.{k}: scorer={got!r} selftest={want!r}")
    return problems


def apply_partner_model(window, partner_model: str, hold_valid: bool,
                        cap_horizon: bool, impact_window_s: float,
                        errors: list[dict], impact_radius_m: float = 2.0,
                        contact_tolerance_m: float = ck.CONTACT_TOLERANCE_M
                        ) -> tuple[object, str]:
    """The window as the scorer should see it, per #207's partner models, and
    the tag naming **what was actually applied to this window**.

    The tag is returned rather than taken from the CLI flags because the
    transforms can decline. Both need the labelled impact time, which a window
    carries as ``event_t``, and ``freeze_contact`` additionally needs the gate
    to name a collision partner; a window missing either is scored untouched,
    because guessing where the collision was is worse than a replayed partner.
    A row that fell back must not be tagged as though it were frozen — a
    summary over "freeze_contact" would then be quietly averaging replay rows.
    """
    if partner_model == t3.PARTNER_REPLAY and not cap_horizon:
        return window, t3.PARTNER_REPLAY
    if window.event_t is None:
        errors.append({"uuid": window.uuid,
                       "error": "no event_t: partner model not applied"})
        return window, f"{t3.PARTNER_REPLAY} (fallback: no event_t)"
    applied = partner_model
    if partner_model in (t3.PARTNER_FREEZE_CONTACT, t3.PARTNER_FREEZE_ALL):
        ids = None
        if partner_model == t3.PARTNER_FREEZE_CONTACT:
            # the collision partner is whichever track the GT gate read as the
            # labelled crash, not the first box the recorded ego happens to
            # touch (#207: on 9c6794b1 those differ by 2.3 s and two tracks)
            gate = st.gt_self_test(window,
                                   radius_m=impact_radius_m,
                                   window_s=impact_window_s,
                                   contact_tolerance_m=contact_tolerance_m)
            if gate.zone_contact_track_id is None:
                errors.append({
                    "uuid": window.uuid,
                    "error": "gate identified no collision partner: "
                             f"freeze_contact not applied (status {gate.status})"})
                if not cap_horizon:
                    return window, (f"{t3.PARTNER_REPLAY} (fallback: "
                                    "no collision partner)")
                applied = f"{t3.PARTNER_REPLAY} (fallback: no collision partner)"
            else:
                ids = [gate.zone_contact_track_id]
        if ids is not None or partner_model == t3.PARTNER_FREEZE_ALL:
            # a window whose event sits outside its own grid cannot be frozen
            # or truncated; that is one bad roster row, not a reason to abort
            # the run, so it lands in errors like every other per-clip failure
            try:
                window = t3.freeze_agents_after(window, float(window.event_t),
                                                hold_valid=hold_valid,
                                                track_ids=ids)
            except ValueError as e:
                errors.append({"uuid": window.uuid,
                               "error": f"freeze declined: {e}"})
                applied = f"{t3.PARTNER_REPLAY} (fallback: freeze declined)"
            else:
                if hold_valid:
                    applied += "+hold"
    if cap_horizon:
        try:
            window = t3.truncate_window(
                window, float(window.event_t) + impact_window_s)
        except ValueError as e:
            errors.append({"uuid": window.uuid,
                           "error": f"horizon cap declined: {e}"})
        else:
            applied += "+cap"
    return window, applied



def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--roster", required=True,
                    help="roster CSV (uuid, window_idx[, include])")
    ap.add_argument("--all-rows", action="store_true",
                    help="score every roster row, not only include=True")
    ap.add_argument("--thresholds", default=None, help="frozen_thresholds.json")
    ap.add_argument("--manifest", default=None,
                    help="V3 manifest with present/future poses; needed for "
                         "--preds and the manifest_gt control")
    ap.add_argument("--preds", nargs="*", default=[],
                    help="prediction dump parquets (write_prediction_dump)")
    ap.add_argument("--controls", nargs="*", default=list(CONTROLS),
                    choices=CONTROLS)
    ap.add_argument("--verify-selftest", default=None,
                    help="selftest.jsonl to reproduce; non-zero exit on mismatch")
    ap.add_argument("--partner-model", default=t3.PARTNER_REPLAY,
                    choices=list(t3.PARTNER_MODELS),
                    help="what the recorded agents do after the labelled "
                         "impact (#207), least to most intervention: replay "
                         "them (#189 default, what the published rows used); "
                         "freeze_contact holds the collision partner alone; "
                         "freeze_all holds every agent, including traffic that "
                         "was never struck")
    ap.add_argument("--partner-hold-valid", action="store_true",
                    help="with a freeze partner model, keep the frozen box "
                         "alive to the end of the horizon (the wreck stays "
                         "put) instead of letting a dying track vanish")
    ap.add_argument("--cap-horizon-at-impact", action="store_true",
                    help="stop scoring at the labelled impact plus "
                         "impact_window_s, so no plan is judged against "
                         "post-collision geometry (#207)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if (args.preds or "manifest_gt" in args.controls) and not args.manifest:
        ap.error("--preds and the manifest_gt control need --manifest")

    thr = load_thresholds(args.thresholds)
    _extra = json.load(open(args.thresholds)) if args.thresholds else {}
    impact_window_s = float(_extra.get("impact_window_s", 1.5))
    impact_radius_m = float(_extra.get("impact_radius_m", st.IMPACT_RADIUS_M))
    roster = pd.read_csv(args.roster)
    if "include" in roster.columns and not args.all_rows:
        roster = roster[roster["include"].astype(str).str.lower() == "true"]
    roster = roster.reset_index(drop=True)

    poses = {}
    if args.manifest and (args.preds or "manifest_gt" in args.controls):
        poses = load_manifest_poses(args.manifest, roster["uuid"].tolist())
    dumps = load_dumps(args.preds)
    models = sorted({k[2] for k in dumps})

    partner_requested = args.partner_model + (
        "+hold" if args.partner_hold_valid
        and args.partner_model != t3.PARTNER_REPLAY else "")
    if args.cap_horizon_at_impact:
        partner_requested += "+cap"

    stage = Path(args.stage_dir)
    rows: list[dict] = []
    errors: list[dict] = []
    for r in roster.itertuples(index=False):
        key = (r.uuid, int(r.window_idx))
        scene = stage / "scenes" / f"{r.uuid}.npz"
        if not scene.exists():
            errors.append({"uuid": r.uuid, "error": "not staged"})
            continue
        window = t3.load_window(scene)
        window, partner_tag = apply_partner_model(
            window, args.partner_model, args.partner_hold_valid,
            args.cap_horizon_at_impact, impact_window_s, errors,
            impact_radius_m=impact_radius_m,
            contact_tolerance_m=thr["contact_tolerance_m"])
        plans: list[tuple[str, np.ndarray, bool]] = []
        if "recorded" in args.controls:
            plans.append(("recorded", sc.plan_recorded(window), True))
        if "full_brake" in args.controls:
            plans.append(("full_brake",
                          sc.plan_full_brake(window, thr["brake_decel_ms2"]), False))
        if "constant_velocity" in args.controls:
            plans.append(("constant_velocity", sc.plan_constant_velocity(window), False))
        if "manifest_gt" in args.controls:
            if key not in poses:
                errors.append({"uuid": r.uuid, "plan": "manifest_gt",
                               "error": "no manifest poses"})
            else:
                try:
                    plans.append(("manifest_gt",
                                  sc.plan_from_manifest_gt(*poses[key], window), False))
                except ValueError as e:
                    errors.append({"uuid": r.uuid, "plan": "manifest_gt", "error": str(e)})
        for m in models:
            xy = dumps.get((*key, m))
            if xy is None:
                errors.append({"uuid": r.uuid, "plan": m, "error": "no dump row"})
                continue
            if key not in poses:
                errors.append({"uuid": r.uuid, "plan": m, "error": "no manifest poses"})
                continue
            try:
                plans.append((m, sc.plan_from_dump(xy, poses[key][0], window), False))
            except ValueError as e:
                errors.append({"uuid": r.uuid, "plan": m, "error": str(e)})
        for name, plan, is_rec in plans:
            row = sc.score_plan(name, plan, window, thr, is_recorded=is_rec)
            row["v0_ms"] = sc.initial_speed(window)
            row["partner_model"] = partner_tag
            rows.append(row)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ledger.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    table = sc.summarise(rows)
    pd.DataFrame(table).to_csv(out / "summary.csv", index=False)
    json.dump({"n_clips": int(len(roster)), "plans": table, "thresholds": thr,
               "partner_model_requested": partner_requested,
               "partner_model_applied": sorted({r["partner_model"] for r in rows}),
               "roster": str(args.roster), "preds": list(args.preds),
               "errors": errors},
              open(out / "summary.json", "w"), indent=1)

    print(pd.DataFrame(table).to_string(index=False))
    if errors:
        # a missing plan is a broken bench row, never a quiet omission: the
        # table above is incomplete and the exit code has to say so
        print(f"[score] {len(errors)} plan(s) NOT scored — see summary.json errors:")
        for e in errors[:10]:
            print(f"    {e.get('uuid', '')[:8]} {e.get('plan', '')}: {e['error']}")
        if not args.verify_selftest:
            return 1

    if args.verify_selftest:
        problems = verify_against_selftest(rows, args.verify_selftest)
        if problems:
            print(f"[verify] {len(problems)} disagreement(s) with the self-test:")
            for p in problems[:20]:
                print("   ", p)
            return 1
        n = sum(1 for r in rows if r["plan"] in ("recorded", "full_brake"))
        print(f"[verify] {n} control rows reproduce {args.verify_selftest}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
