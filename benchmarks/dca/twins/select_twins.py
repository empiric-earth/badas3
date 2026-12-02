#!/usr/bin/env python3
"""DCA-Bench twins: choose one hazard-free twin cut per incident, from public inputs only.

    python benchmarks/dca/twins/select_twins.py --hf <snapshot> --kaggle <raw>/nexar_collision_prediction --out selection.csv

A twin is a window of normal driving cut from the same clip as the incident, before the hazard is visible. Every
input is public: the reconstructions and the roster of nexar-ai/badas3-bench-dca, the hazard labels of the Kaggle
test positives (nexar-ai/nexar_collision_prediction, `time_of_event` and `time_of_alert` in each split's
positive/metadata.csv), and the metadata layer `badas3/eval/datasets/ids/dca.kaggle.tsv`.

The rule, per incident (approved 2026-11-02; the Kaggle condition added 2026-11-18 so that every twin is computed
from the public clips):

  1. onset    the hazard onset on the reconstruction clock: onset_t = time_of_alert - time_of_event (the event is
              t = 0 on both clocks).
  2. cut      the latest 0.1 s grid point c with c + 4 s <= onset_t: the model's 2 s input and the whole 4 s scored
              horizon are before the hazard is visible. Other traffic is allowed.
  3. recon    the input's first instant, c - 15/8 s (16 frames at 8 Hz), is inside the reconstruction.
  4. kaggle   the twin's 16 frames are inside the Kaggle clip: the twin has a row in the metadata layer
              `ids/dca_twins.kaggle.tsv` (its Kaggle positions, found by content: `DCA.plan_twins`). The Kaggle test
              videos are about 10 s long, so a twin that starts earlier cannot be computed from the public clips.
              `kaggle_offset` is the incident row's time offset (median over its 16 frames of position - 30 t, on
              the half-frame grid), where the search for the twin's own offset starts.
  5. risk     the twin is dropped for a second genuine risk inside [c, c + 4 s]: the recorded driver brakes harder
              than the false-positive threshold (mean deceleration > 3.5 m/s^2 over any 0.5 s), or the recorded
              path makes contact (<= 0.3 m) with a reconstructed road user.

Writes one row per roster clip (100): the cut, the speed at the cut, the checks, `status` (twin or skip) and the
reason. `harness/rederive.sh` re-derives it byte for byte. Needs numpy, pandas and shapely (the ncap scoring venv)
and the vendored scorer under harness/upstream/.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness" / "upstream" / "src"))
from badas_autonomy.evaluation.crash import dca_bench as dca, tier3  # noqa: E402

FINAL = "final100_2026-10-08_clean"
HORIZON_S = 4.0
N_FRAMES, FPS_MODEL, KAGGLE_FPS = 16, 8.0, 30.0
FP_DECEL = 3.5               # m/s^2, mean over 0.5 s: the false-positive threshold (Euro NCAP arm)
COLUMNS = ("uuid", "onset_t", "incident_cut", "recon_start", "twin_cut", "kaggle_offset", "v0_ms",
           "rec_sustained_decel", "rec_verdict", "rec_min_gap_m", "n_agents", "status", "reason")


def sustained_decel(xy, dt=0.1, k=5):
    """Largest mean deceleration over any k * dt s of a path sampled at dt (speeds from successive points)."""
    v = np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt
    return float((v[:-k] - v[k:]).max() / (k * dt)) if len(v) > k else 0.0


def kaggle_labels(kaggle: Path) -> dict:
    """kaggle_path -> (time_of_event, time_of_alert) from the two splits' positive/metadata.csv."""
    out = {}
    for split in ("test-public", "test-private"):
        with open(kaggle / split / "positive" / "metadata.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                out[f"{split}/positive/{r['file_name']}"] = (float(r["time_of_event"]), float(r["time_of_alert"]))
    return out


def kaggle_offset(row: dict, anchor_t: float) -> float:
    """The clip's Kaggle time offset (frames): median of position - 30 t over the incident's 16 frames, half-frame grid."""
    pos = np.array([float(p) for p in str(row["kaggle_frames"]).split(",")])
    t = anchor_t - np.arange(N_FRAMES - 1, -1, -1) / FPS_MODEL
    return float(np.round(np.median(pos - KAGGLE_FPS * t) * 2) / 2)


def select(hf: Path, kaggle: Path, ids: Path, twin_ids: Path = None) -> pd.DataFrame:
    """The selection; `twin_ids` None skips rule 4 (the maintainer's first pass, before the twins are planned)."""
    roster = pd.read_csv(hf / "roster.csv")
    with open(ids, newline="") as fh:
        meta = {r["uuid"]: r for r in csv.DictReader(fh, delimiter="\t")}
    placed = None
    if twin_ids is not None:
        with open(twin_ids, newline="") as fh:
            placed = {r["uuid"] for r in csv.DictReader(fh, delimiter="\t")}
    labels = kaggle_labels(kaggle)
    rows = []
    for r in roster.itertuples():
        k = meta[r.uuid]
        ev, al = labels[k["kaggle_path"]]
        onset = round(al - ev, 3)
        clip = tier3.parse_tier3(str(hf / FINAL / "T" / r.uuid / "tier3_export_smoothed.json"), uuid=r.uuid)
        start = max(clip.ego_t[0], clip.frame0_t)
        c = float(np.floor((onset - HORIZON_S) * 10 + 1e-6) / 10)
        first = c - (N_FRAMES - 1) / FPS_MODEL
        off = kaggle_offset(k, float(r.anchor_t))
        row = dict(uuid=r.uuid, onset_t=onset, incident_cut=float(r.anchor_t), recon_start=round(start, 3), twin_cut=c,
                   kaggle_offset=off)
        if first < start - 1e-6:
            row.update(status="skip", reason=f"recon: the input starts at {first:.2f} s, the reconstruction at {start:.2f} s")
            rows.append(row)
            continue
        w = dca.scoring_window(clip, r.uuid, c, HORIZON_S)
        dec = sustained_decel(w.ego_xy)
        v = dca.check(w.ego_xy, w)
        row.update(v0_ms=round(dca.ego_speed_at(clip, c), 2), rec_sustained_decel=round(dec, 2), rec_verdict=v.verdict,
                   rec_min_gap_m=round(float(v.min_distance_m), 2), n_agents=len(w.agents))
        if dec > FP_DECEL:
            row.update(status="skip", reason=f"risk: the recorded driver brakes {dec:.1f} m/s^2 in the twin horizon")
        elif v.verdict != "pass":
            row.update(status="skip", reason=f"risk: the recorded path {v.verdict} (min gap {v.min_distance_m:.2f} m)")
        elif placed is not None and r.uuid not in placed:
            row.update(status="skip", reason="kaggle: the twin's input is not inside the Kaggle clip")
        else:
            row.update(status="twin", reason="")
        rows.append(row)
    return pd.DataFrame(rows, columns=list(COLUMNS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hf", required=True, type=Path, help="snapshot of nexar-ai/badas3-bench-dca")
    ap.add_argument("--kaggle", required=True, type=Path,
                    help="the Kaggle download (nexar-ai/nexar_collision_prediction): test-*/positive/metadata.csv")
    ap.add_argument("--ids", type=Path, default=HERE.parents[2] / "badas3" / "eval" / "datasets" / "ids" / "dca.kaggle.tsv")
    ap.add_argument("--twin-ids", type=Path, default=HERE.parents[2] / "badas3" / "eval" / "datasets" / "ids" / "dca_twins.kaggle.tsv",
                    help="the twins' Kaggle metadata (rule 4)")
    ap.add_argument("--no-kaggle", action="store_true", help="maintainer's first pass: skip rule 4 (the twins to plan)")
    ap.add_argument("--out", required=True, type=Path, help="selection.csv to write")
    a = ap.parse_args(argv)
    d = select(a.hf, a.kaggle, a.ids, None if a.no_kaggle else a.twin_ids)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False, float_format="%.3f", lineterminator="\n")
    ok = d.status == "twin"
    print(f"twins: {int(ok.sum())} of {len(d)}")
    for reason, n in d[~ok].reason.str.split(":").str[0].value_counts().sort_index().items():
        print(f"  skipped, {reason}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
