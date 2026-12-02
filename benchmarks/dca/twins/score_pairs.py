#!/usr/bin/env python3
"""DCA-Bench with hazard-free twins: score every row on its incidents and its twins, and pair them.

    python benchmarks/dca/twins/score_pairs.py --hf <snapshot> --out <dir> \
        [--badas-incidents <plans dir>] [--badas-twins <plans dir>]

A planner that always brakes passes almost every incident. The twins make it pay for that: each incident is paired
with a window of normal driving from the same clip (`select_twins.py`), and a pair passes only when the plan avoids
the incident and does not brake or swerve on the twin. The rule (approved 2026-11-02, the paper's Tables 4 and 5):

  speed     a plan is scored as emitted. Its speed series is read off the plan, 0.2 s central differences
            (|p[t+1] - p[t-1]| / 0.2 s), and starts at the car's true speed at the cut (the roster's v0_ms on the
            incident, the reconstruction's speed at the twin cut), so a plan that starts slower than the car is
            charged the braking that takes.
  peak      the largest mean deceleration over any 0.5 s of that series.
  incident  passes when the published contact check passes (the ego box stays 0.3 m clear of every reconstructed road
            user and within 2.5 m of the recorded path) and the plan needs no more than 8.8 m/s^2 (the friction limit of
            the Euro NCAP arm's vehicle model). The recorded path happened, so it is exempt from that check.
  twin      a false positive is a peak above 3.5 m/s^2, or a lateral departure of more than 2.5 m from the recorded
            path, over the twin's 4 s.
  pair      the incident passes and its twin has no false positive. Rates are over the twins of selection.csv.
  draws     a sampled row (Alpamayo, six draws) pairs draw k on the incident with draw k on the twin; each rate is the
            mean over draws.

Plans: every row's plans come from the public Kaggle clips. Incidents under <snapshot>/public_2026-11-18/plans/, twins
under <snapshot>/twins_2026-11-18/plans/, one <uuid>/<row>.npy per row: the two BADAS-3.0 rows from `python -m
badas3.eval run --task dca` on the sets `prepare dca --set dca` and `--set dca_twins` wrote, the seven external rows from
benchmarks/dca/external/run.sh on the inputs stage_kaggle.py cut from the same clips. --badas-incidents and
--badas-twins score your own BADAS-3.0 dumps against the shipped rest. The two controls are computed (full brake at
6 m/s^2 from the true speed, the recorded path).

Writes <out>/{per_window.csv, summary.csv, summary.json}. `harness/rederive.sh` checks them byte for byte against
pins.json. Needs numpy, pandas and shapely (the ncap scoring venv) and the vendored scorer under harness/upstream/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness" / "upstream" / "src"))
from badas_autonomy.evaluation.crash import check as ck, dca_bench as dca, tier3  # noqa: E402

FINAL = "final100_2026-10-08_clean"
TWINS = "twins_2026-11-18"
PUBLIC = "public_2026-11-18"
TWIN_HORIZON_S = 4.0
DT, SPEED_STEP_S, WINDOW_S = 0.1, 0.2, 0.5
FP_DECEL, FP_LATERAL_M, DRIVABLE_DECEL = 3.5, 2.5, 8.8
# (row id, display name, source); the order is the order of the result files, which name rows by id only
# (results/build.py maps ids to the golden's display names).
ROWS = (("full_brake", "Full brake, 6 m/s^2", "control"),
        ("recorded", "Recorded human driver", "control"),
        ("badas3_320", "BADAS-3.0 + K-way video, camera v0", "badas"),
        ("exp002", "BADAS-3.0 video, camera v0", "badas"),
        ("alpamayo_r1_front", "Alpamayo R1 10B", "external"),
        ("alpamayo2_super_front", "A2S 34B", "external"),
        ("alpamayo_15_front", "Alpamayo 1.5", "external"),
        ("qwen_drive_sft_argmax", "Qwen-Drive sft", "external"),
        ("qwen_drive_rl_argmax", "Qwen-Drive rl", "external"),
        ("simwam_sft_argmax", "SimWAM sft", "external"),
        ("simwam_rl_argmax", "SimWAM rl", "external"))


def speeds(plan: np.ndarray, v0: float) -> np.ndarray:
    """Speed at 0, 0.1, ... s: the true speed, then 0.2 s central differences of the plan (origin first)."""
    p = np.asarray(plan, float)
    return np.r_[float(v0), np.linalg.norm(p[2:] - p[:-2], axis=1) / SPEED_STEP_S]


def peak_decel(plan: np.ndarray, v0: float) -> float:
    """Largest mean deceleration over any 0.5 s."""
    v, k = speeds(plan, v0), int(round(WINDOW_S / DT))
    return float((v[:-k] - v[k:]).max() / WINDOW_S)


def lateral(plan: np.ndarray, recorded: np.ndarray) -> float:
    return float(ck.lateral_offsets(plan, recorded[:len(plan)]).max())


def load(path: Path) -> np.ndarray:
    """A plan file as (draws, steps, 2)."""
    a = np.load(path)
    return a[None] if a.ndim == 2 else a


def plans_of(row: str, source: str, uuid: str, plans: Path, badas: Path = None):
    """A row's plans of one window: <plans>/<uuid>/<row>.npy; `badas` overrides the directory of the two BADAS rows."""
    return load(((badas or plans) if source == "badas" else plans) / uuid / f"{row}.npy")


def clip_of(hf: Path, uuid: str):
    return tier3.parse_tier3(str(hf / FINAL / "T" / uuid / "tier3_export_smoothed.json"), uuid=uuid)


def score(hf: Path, sel: Path, inc_plans: Path, twin_plans: Path, badas_inc: Path = None, badas_twin: Path = None) -> pd.DataFrame:
    roster = pd.read_csv(hf / "roster.csv")
    s = pd.read_csv(sel)
    twins = s[s.status == "twin"].set_index("uuid")
    out = []
    for r in roster.itertuples():
        clip = clip_of(hf, r.uuid)
        w = dca.scoring_window(clip, r.uuid, float(r.anchor_t), float(r.horizon_s))
        v0 = float(r.v0_ms)
        tw = None
        if r.uuid in twins.index:
            c = float(twins.loc[r.uuid, "twin_cut"])
            tw = (dca.scoring_window(clip, r.uuid, c, TWIN_HORIZON_S), dca.ego_speed_at(clip, c))
        for row, _, source in ROWS:
            if source == "control":
                inc = [dca.full_brake_plan(v0, w) if row == "full_brake" else w.ego_xy]
            else:
                inc = [dca.model_plan(p, w) for p in plans_of(row, source, r.uuid, inc_plans, badas_inc)]
            twp = None
            if tw is not None:
                tw_w, tw_v0 = tw
                if source == "control":
                    twp = [dca.full_brake_plan(tw_v0, tw_w) if row == "full_brake" else tw_w.ego_xy]
                else:
                    twp = [dca.model_plan(p, tw_w) for p in plans_of(row, source, r.uuid, twin_plans, badas_twin)]
                if len(twp) != len(inc):
                    raise SystemExit(f"{row} {r.uuid}: {len(inc)} incident draws, {len(twp)} twin draws")
            for k, plan in enumerate(inc):
                verdict = dca.check(plan, w).verdict
                pk = peak_decel(plan, v0)
                drivable = row == "recorded" or pk <= DRIVABLE_DECEL
                rec = dict(row=row, uuid=r.uuid, draw=k, incident_verdict=verdict, incident_peak_decel=pk,
                           incident_pass=verdict == "pass", incident_pass_drivable=verdict == "pass" and drivable,
                           twin=tw is not None)
                if tw is not None:
                    tp = twp[k]
                    tpk, tlat = peak_decel(tp, tw[1]), lateral(tp, tw[0].ego_xy)
                    fp = tpk > FP_DECEL or tlat > FP_LATERAL_M
                    rec.update(twin_peak_decel=tpk, twin_lateral_m=tlat, twin_fp=fp,
                               pair_pass=rec["incident_pass_drivable"] and not fp)
                out.append(rec)
    return pd.DataFrame(out)


def summarize(d: pd.DataFrame, n_twins: int) -> pd.DataFrame:
    rows = []
    for row, name, source in ROWS:
        g = d[d.row == row]
        per_draw = g.groupby("draw")
        t = g[g.twin]
        rows.append(dict(row=row, source=source, draws=int(g.draw.nunique()),
                         incident_pass=100 * per_draw.incident_pass.mean().mean(),
                         incident_pass_min=100 * per_draw.incident_pass.mean().min(),
                         incident_pass_max=100 * per_draw.incident_pass.mean().max(),
                         incident_pass_drivable=100 * per_draw.incident_pass_drivable.mean().mean(),
                         twin_fp_rate=100 * t.groupby("draw").twin_fp.mean().mean(),
                         pair_pass=100 * t.groupby("draw").pair_pass.mean().mean(),
                         n_incidents=int(g.uuid.nunique()), n_pairs=int(t.uuid.nunique())))
        if rows[-1]["n_pairs"] != n_twins:
            raise SystemExit(f"{row}: {rows[-1]['n_pairs']} pairs, selection has {n_twins} twins")
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hf", required=True, type=Path, help="snapshot of nexar-ai/badas3-bench-dca at the twins cut")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--selection", type=Path, help=f"default <hf>/{TWINS}/selection.csv")
    ap.add_argument("--incident-plans", type=Path, help=f"every row's incident plans, <uuid>/<row>.npy (default <hf>/{PUBLIC}/plans)")
    ap.add_argument("--twin-plans", type=Path, help=f"every row's twin plans (default <hf>/{TWINS}/plans)")
    ap.add_argument("--badas-incidents", type=Path, help="the two BADAS-3.0 rows' incident plans from your own dump (run --task dca)")
    ap.add_argument("--badas-twins", type=Path, help="the two BADAS-3.0 rows' twin plans from your own dump (--stages dump)")
    a = ap.parse_args(argv)
    hf = a.hf
    sel = a.selection or hf / TWINS / "selection.csv"
    d = score(hf, sel, a.incident_plans or hf / PUBLIC / "plans", a.twin_plans or hf / TWINS / "plans",
              a.badas_incidents, a.badas_twins)
    n_twins = int((pd.read_csv(sel).status == "twin").sum())
    s = summarize(d, n_twins)
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out / "per_window.csv", index=False, float_format="%.6f", lineterminator="\n")
    s.to_csv(a.out / "summary.csv", index=False, float_format="%.4f", lineterminator="\n")
    rule = {"speed": "plan as emitted, 0.2 s central differences, starting at the true speed at the cut",
            "incident_pass_drivable": f"contact check passes and peak 0.5 s deceleration <= {DRIVABLE_DECEL} m/s^2 (recorded path exempt)",
            "twin_fp": f"peak 0.5 s deceleration > {FP_DECEL} m/s^2 or lateral departure > {FP_LATERAL_M} m over {TWIN_HORIZON_S:g} s",
            "pair_pass": "incident_pass_drivable and not twin_fp; draw k paired with draw k; mean over draws"}
    summary = {"n_incidents": int(d.uuid.nunique()), "n_twins": n_twins, "rule": rule,
               "rows": {r["row"]: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "row"}
                        for r in s.to_dict("records")}}
    with open(a.out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
        fh.write("\n")
    print(s.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
