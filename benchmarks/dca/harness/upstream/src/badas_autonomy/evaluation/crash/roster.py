"""Roster selection for the pilot crash bench (#192 step 1, spec #183 + #189).

One frozen window per clip. The pilot wants the impact 2-4 s after the anchor —
close enough that avoiding it is a real planning problem, far enough that a plan
exists — so a clip contributes the ``collision_front`` EVENT window whose
time-to-impact sits nearest the middle of that band.

Clips whose windows all fall outside the band are kept and marked
``in_spec=False``: the self-test runs on all 510 candidates (that pass rate is
what #189 gates the route on) while the pilot roster is frozen from the in-band
cohort only. An out-of-band clip's horizon is stretched to reach its impact,
because a 4 s horizon cannot see a collision 6 s out.

`anchor` and `ev_time` stay in clip seconds here. Translating them into a
payload's own `timestamp_sec` is `Tier3Clip.window_for`'s job, because the
corpus uses two time bases and only the payload can say which one it is in.
"""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

# Impact 2-4 s after the anchor (#189).
BAND = (2.0, 4.0)
TARGET_T_TO_IMPACT_S = 3.0
HORIZON_S = 4.0
# Slack past the impact when a late-impact clip needs a longer horizon.
HORIZON_SLACK_S = 0.5

# The pilot quarry (#189): front collisions whose window the per-window
# sub-labelling called EVENT. Both are defaults, not the definition of a
# candidate — #217 widened the sourcing and #228 mines the wider pools, where
# the GT-must-crash gate does the work `outcome == "EVENT"` was doing here.
EV_TYPES = ("collision_front",)
OUTCOME = "EVENT"

# Kept for callers that still name the single pilot event type.
EV_TYPE = EV_TYPES[0]

ROSTER_COLUMNS = (
    "uuid",
    "window_idx",
    "anchor",
    "ev_time",
    "t_to_impact",
    "horizon_s",
    "horizon_extended",
    "in_spec",
    "batch",
)


def build_roster(labels: pd.DataFrame,
                 *,
                 band: tuple[float, float] = BAND,
                 target_s: float = TARGET_T_TO_IMPACT_S,
                 horizon_s: float = HORIZON_S,
                 batches: pd.DataFrame | None = None,
                 ev_types: Sequence[str] = EV_TYPES,
                 outcome: str | None = OUTCOME) -> pd.DataFrame:
    """One row per candidate clip, from the outcome-label table.

    ``labels`` columns: uuid, window_idx, anchor, ev_type, ev_time, outcome.
    ``batches`` (optional) columns: batch, uuid — which S3 reconstruction batch
    holds each clip.

    ``ev_types`` selects the event types to draw from; ``outcome`` filters on
    the per-window sub-label, and ``None`` keeps every window of a candidate
    clip. Dropping the outcome filter is what #217 unlocked: 332 in-corpus
    ``collision_front`` clips with a tier3 export have no EVENT window at all,
    so the filter — not the label table, and not the geometry — was the limit.
    """
    df = labels[labels.ev_type.isin(tuple(ev_types))].copy()
    if outcome is not None:
        df = df[df.outcome == outcome].copy()
    df = df[df.ev_time.notna()]
    df["t_to_impact"] = df.ev_time - df.anchor
    # An anchor at or past the event leaves no future to plan into.
    df = df[df.t_to_impact > 0]

    lo, hi = band
    df["in_spec"] = (df.t_to_impact >= lo) & (df.t_to_impact <= hi)
    # nearest the target; ties go to the later impact (more room to plan)
    df["_rank"] = (df.t_to_impact - target_s).abs()
    df = df.sort_values(["uuid", "_rank", "t_to_impact"],
                        ascending=[True, True, False], kind="stable")
    df = df.groupby("uuid", as_index=False, sort=True).first()

    needs_more = df.t_to_impact + HORIZON_SLACK_S > horizon_s
    df["horizon_extended"] = needs_more
    df["horizon_s"] = horizon_s
    df.loc[needs_more, "horizon_s"] = df.loc[needs_more, "t_to_impact"] + HORIZON_SLACK_S

    if batches is not None and len(batches):
        df = df.merge(batches[["batch", "uuid"]].drop_duplicates("uuid"),
                      on="uuid", how="left")
        df["batch"] = df["batch"].astype(object).where(df["batch"].notna(), None)
    else:
        df["batch"] = None

    return (df[list(ROSTER_COLUMNS)]
            .sort_values("uuid", kind="stable")
            .reset_index(drop=True))
