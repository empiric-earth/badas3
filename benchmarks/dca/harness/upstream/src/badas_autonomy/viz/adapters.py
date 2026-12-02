"""Adapters: plumb repo artifacts into the canonical render core.

The core (`badas_autonomy.viz.canonical`) is pure; everything that knows
about manifests, pose conventions, prediction dumps, or video files lives
here. Adapters may multiply; the video they produce cannot.

Pose conventions handled here:
- Manifest ``present_pose_ego``/``future_pose_ego`` are (20,7)/(64,7)
  ``[x, y, z, qx, qy, qz, qw]`` in the window-start frame (present[0] =
  identity, x forward, y left, z up; see #49 patch).
- The render anchor is the *last present* pose (t=0). Adapters re-anchor and
  convert to the core's (forward, right) columns — right = -y.
- Prediction dumps use the same window-start frame as the manifest, so a
  saved eval file and the manifest row re-anchor identically.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

from badas_autonomy.viz.canonical import (
    BoxLayer,
    ContextGeometry,
    ImpactZoneMark,
    RenderMeta,
    TrajectoryLayer,
    VerdictRow,
)

PAST_LEN, FUTURE_LEN, HZ = 20, 64, 10.0
PAST_TIMES = (np.arange(PAST_LEN) - (PAST_LEN - 1)) / HZ      # -1.9 … 0.0
FUTURE_TIMES = np.arange(1, FUTURE_LEN + 1) / HZ              # 0.1 … 6.4


def _quat_to_yaw(q: np.ndarray) -> float:
    qx, qy, qz, qw = q
    return float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))


def _forward_right(xy: np.ndarray, anchor_xy: np.ndarray, yaw: float) -> np.ndarray:
    """Window-frame (x fwd, y left) points -> anchor-frame (forward, right)."""
    c, s = np.cos(-yaw), np.sin(-yaw)
    agent = (np.asarray(xy, dtype=np.float64) - anchor_xy) @ np.array([[c, -s], [s, c]]).T
    return np.stack([agent[:, 0], -agent[:, 1]], axis=1)


def freeze_after_reversal(xy: np.ndarray) -> np.ndarray:
    """Hold a predicted plan at its own last forward-moving point.

    The ``Es`` unicycle integration (``core/data/integration.py``) never
    clamps speed at zero, so a mode that decodes continued deceleration past
    a full stop runs its velocity negative and folds the xy path back on
    itself — the ego/prediction visibly reverses (#216, unfixed at the
    integration level). Freezing render-side keeps every video physical
    without touching the trajectory anything is scored on."""
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 3:
        return xy
    steps = np.diff(xy, axis=0)
    speeds = np.linalg.norm(steps, axis=1)
    out = xy.copy()
    ref_dir = None
    for i, sp in enumerate(speeds):
        if sp < 1e-3:
            continue
        d = steps[i] / sp
        if ref_dir is not None and np.dot(ref_dir, d) < 0.0:
            out[i + 1:] = out[i]
            break
        ref_dir = d
    return out


def to_anchor_frame(present: np.ndarray, future: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-anchor 7-dof pose arrays at the last present pose and return
    (past_fr, future_fr) as (N,2) forward/right arrays for the core."""
    present = np.asarray(present, dtype=np.float64)
    future = np.asarray(future, dtype=np.float64)
    anchor_xy = present[-1, :2]
    yaw = _quat_to_yaw(present[-1, 3:7])
    return (
        _forward_right(present[:, :2], anchor_xy, yaw),
        _forward_right(future[:, :2], anchor_xy, yaw),
    )


# Absolute ceiling on a re-anchored prediction's first 10 Hz step — ~4 m
# even at highway speed, so 8 m only catches gross frame errors. The sharp
# test lives in _assert_window_start_framed, which is speed-scaled and
# catches double-anchoring down to crawling speed.
_MAX_FIRST_STEP_M = 8.0


def _assert_window_start_framed(xy_ws: np.ndarray, present: np.ndarray,
                                model: str, uuid: str, window_idx: int) -> None:
    """Reject a dump whose raw points sit at the wrong frame's origin.

    In the window-start frame a correct prediction's first point lands one
    10 Hz step from the t0 pose (``present[-1]``); an anchor-framed dump (the
    #94 viz bug) lands one step from the window-start origin instead. The
    step budget is scaled from the ego's own last present step, so slow
    turning windows — where an absolute bound is blind but the rendered
    error is still metres — are caught too.
    """
    pres = np.asarray(present, dtype=np.float64)
    step = float(np.linalg.norm(pres[-1, :2] - pres[-2, :2]))
    budget = 3.0 * step + 1.0
    d_correct = float(np.linalg.norm(xy_ws[0] - pres[-1, :2]))
    d_anchor_origin = float(np.linalg.norm(xy_ws[0] - pres[0, :2]))
    if d_correct > budget and d_anchor_origin <= budget:
        raise ValueError(
            f"prediction {model!r} for ({uuid!r}, {window_idx}) starts "
            f"{d_correct:.1f} m from the t0 pose but {d_anchor_origin:.1f} m "
            "from the window-start origin — the dump is anchor-framed "
            "instead of window-start-framed (double re-anchoring, the #94 "
            "viz bug). Write dumps with adapters.write_prediction_dump, "
            "which converts correctly."
        )


def prediction_to_window_start(xy_anchor: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Anchor-frame model output -> the window-start frame the dump contract wants.

    ``to_xy`` (and everything else in the eval stack) emits trajectories in
    the ANCHOR frame — (x forward, y left) with the origin at the t0 pose —
    while prediction dumps store the manifest's window-start frame so the
    renderer can re-anchor predictions and GT identically. Composing with
    ``present[-1]`` (the t0 pose in the window-start frame) is that inverse.
    Skipping this and dumping anchor-frame xy displaces every rendered
    prediction by the ego's 2 s of travel (the #94 viz bug).
    """
    xy = np.asarray(xy_anchor, dtype=np.float64)
    pres = np.asarray(present, dtype=np.float64)
    yaw = _quat_to_yaw(pres[-1, 3:7])
    c, s = np.cos(yaw), np.sin(yaw)
    return pres[-1, :2] + xy @ np.array([[c, -s], [s, c]]).T


def write_prediction_dump(path: str | Path, rows: Sequence[dict],
                          manifest_path: str | Path) -> Path:
    """Write an eval dump the render can consume, from anchor-frame outputs.

    The one supported way to produce a predictions parquet. Each row:
    ``uuid``, ``window_idx``, ``model``, ``xy_anchor`` ((64, 2) anchor-frame,
    straight from ``to_xy``), optional ``goal_conditioned``, optional
    ``commit_time`` (seconds; the sliding-commit protocol's #278 extra key —
    when any row carries it the output gains a ``commit_time`` column,
    otherwise the schema is unchanged). The window-start conversion happens
    here, against the same manifest the renderer will re-anchor with, so the
    two transforms cancel by construction.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    # filter to the dumped uuids — the NVIDIA manifest is 2.87M rows and an
    # unfiltered pose dict costs ~10 GB for a 50-window dump
    wanted = sorted({r["uuid"] for r in rows})
    t = pq.read_table(manifest_path,
                      columns=["uuid", "window_idx", "present_pose_ego"],
                      filters=[("uuid", "in", wanted)])
    present: dict = {}
    for i in range(t.num_rows):
        key = (t["uuid"][i].as_py(), int(t["window_idx"][i].as_py()))
        if key in present:
            raise ValueError(f"manifest has duplicate rows for window {key}")
        present[key] = np.array(t["present_pose_ego"][i].as_py(),
                                dtype=np.float64)
    out = []
    for row in rows:
        key = (row["uuid"], int(row["window_idx"]))
        if key not in present:
            raise KeyError(f"window {key} not in {manifest_path}")
        xy = np.asarray(row["xy_anchor"], dtype=np.float64)
        if xy.shape != (FUTURE_LEN, 2):
            # multi-hypothesis dumps go in as distinct model names, one
            # (64, 2) trajectory each — never a 3-D array
            raise ValueError(
                f"xy_anchor for {key} has shape {xy.shape}; "
                f"expected ({FUTURE_LEN}, 2)")
        out_row = {
            "uuid": row["uuid"], "window_idx": int(row["window_idx"]),
            "model": str(row["model"]),
            "goal_conditioned": bool(row.get("goal_conditioned", False)),
            "pred_xy": prediction_to_window_start(xy, present[key]).tolist(),
        }
        if "commit_time" in row:
            out_row["commit_time"] = float(row["commit_time"])
        out.append(out_row)
    path = Path(path)
    pd.DataFrame(out).to_parquet(path)
    return path


def window_layers_from_manifest(
    manifest_path: str | Path, uuid: str, window_idx: int
) -> tuple[list[TrajectoryLayer], RenderMeta, np.ndarray]:
    """Past + GT layers for one manifest window, plus the raw (20, 7) present
    poses (callers re-anchoring predictions need them; saves a second read)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(
        manifest_path,
        columns=["uuid", "window_idx", "present_pose_ego", "future_pose_ego"],
        filters=[("uuid", "=", uuid), ("window_idx", "=", window_idx)],
    )
    if table.num_rows == 0:
        raise KeyError(f"window ({uuid!r}, {window_idx}) not in {manifest_path}")
    if table.num_rows > 1:
        raise ValueError(f"window ({uuid!r}, {window_idx}) matched {table.num_rows} rows")
    row = table.to_pylist()[0]
    present = np.array(row["present_pose_ego"], dtype=np.float64).reshape(PAST_LEN, 7)
    future = np.array(row["future_pose_ego"], dtype=np.float64).reshape(FUTURE_LEN, 7)
    past_fr, future_fr = to_anchor_frame(present, future)
    layers = [
        TrajectoryLayer("past", "past", past_fr, PAST_TIMES),
        TrajectoryLayer("future", "gt", future_fr, FUTURE_TIMES),
    ]
    return layers, RenderMeta(clip_id=uuid, window_idx=window_idx), present


def prediction_layers(
    predictions_path: str | Path,
    uuid: str,
    window_idx: int,
    present: np.ndarray | None = None,
) -> list[TrajectoryLayer]:
    """Prediction layers from an eval dump.

    Expected parquet columns: ``uuid``, ``window_idx``, ``model`` and
    ``pred_xy`` — a (64, 2) list of window-start-frame x/y per row. One row
    per (window, model); multi-hypothesis dumps use distinct model names
    (e.g. ``champ/k0``). Optional bool column ``goal_conditioned`` marks rows
    whose model was handed the goal/endpoint (they earn the terminal ring in
    the render; default False). ``present`` (the manifest's (20,7) poses)
    supplies the re-anchoring; without it predictions are assumed already
    anchor-framed (forward/right).
    """
    import pandas as pd

    df = pd.read_parquet(predictions_path)
    required = {"uuid", "window_idx", "model", "pred_xy"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"predictions file missing columns: {sorted(missing)}")
    rows = df[(df["uuid"] == uuid) & (df["window_idx"] == window_idx)]
    if len(rows) == 0:
        # A wrong predictions file must not silently degrade to a GT-only
        # video (the #47/#49 corrupt-conditioning lesson).
        raise KeyError(f"no predictions for ({uuid!r}, {window_idx}) in {predictions_path}")
    layers: list[TrajectoryLayer] = []
    for _, row in rows.iterrows():
        xy = np.array(list(row["pred_xy"]), dtype=np.float64).reshape(-1, 2)
        if len(xy) == 0:
            raise ValueError(
                f"empty pred_xy for {row['model']!r} ({uuid!r}, {window_idx})")
        if present is not None:
            pres = np.asarray(present, dtype=np.float64)
            _assert_window_start_framed(xy, pres, str(row["model"]),
                                        uuid, window_idx)
            xy = _forward_right(xy, pres[-1, :2], _quat_to_yaw(pres[-1, 3:7]))
        first_step = float(np.linalg.norm(xy[0]))
        if first_step > _MAX_FIRST_STEP_M:
            raise ValueError(
                f"prediction {row['model']!r} for ({uuid!r}, {window_idx}) "
                f"starts {first_step:.1f} m from the anchor — the dump's "
                "frame convention is wrong (anchor-framed dump re-anchored "
                "again, or a window-start dump rendered without `present`). "
                "Write dumps with adapters.write_prediction_dump and pass "
                "the manifest's present poses when rendering."
            )
        xy = freeze_after_reversal(xy)
        times = np.arange(1, len(xy) + 1) / HZ
        layers.append(TrajectoryLayer(
            str(row["model"]), "prediction", xy, times,
            goal_conditioned=bool(row.get("goal_conditioned", False)),
        ))
    return layers


# ------------------------------------------------------- crash windows -----
# Adapters for the crash bench's staged windows (#193; bench in
# `badas_autonomy.evaluation.crash`). The window frame is x forward / y left
# with the origin at the window anchor — the render's anchor frame with the
# lateral axis negated. All rectangles are built with `evaluation.crash
# .check.rect`, the same call the verdict scored, so the picture and the
# verdict come from one geometry by construction. Imports are local: shapely
# is the crash extra, not a viz dependency.


def _window_to_render_frame(xy: np.ndarray) -> np.ndarray:
    """Window-frame points (x forward, y left) -> render (forward, right)."""
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack([xy[..., 0], -xy[..., 1]], axis=-1)


def _rect_corners(cx, cy, yaw, length, width) -> np.ndarray:
    from badas_autonomy.evaluation.crash import check as ck

    return np.asarray(ck.rect(cx, cy, yaw, length, width).exterior.coords,
                      dtype=np.float64)[:4]


def _plan_footprints(plan_xy: np.ndarray, ego_length: float,
                     ego_width: float) -> np.ndarray:
    """(T, 4, 2) window-frame ego rectangles along a plan, heading from the
    same finite-difference rule the check scores with."""
    from badas_autonomy.evaluation.crash import check as ck

    yaw = ck.plan_yaw(plan_xy)
    return np.stack([_rect_corners(x, y, yw, ego_length, ego_width)
                     for (x, y), yw in zip(np.asarray(plan_xy, float), yaw)])


def crash_window_layers(
    window, plans: dict[str, np.ndarray] | None = None,
) -> tuple[list[TrajectoryLayer], list[BoxLayer], RenderMeta]:
    """Layers + agent boxes for one staged ``CrashWindow``.

    The recorded trajectory renders as GT; ``plans`` maps a model name to a
    (T, 2) window-frame plan on the window's own grid. Every trajectory
    carries its ego footprint, every agent track becomes a ``BoxLayer`` with
    the track's own validity mask.
    """
    from badas_autonomy.evaluation.crash import check as ck

    n = len(window.t)
    layers = [TrajectoryLayer(
        "recorded", "gt", _window_to_render_frame(window.ego_xy), window.t,
        footprint_corners=_window_to_render_frame(
            _plan_footprints(window.ego_xy, ck.EGO_LENGTH_M, ck.EGO_WIDTH_M)),
    )]
    for name, plan_xy in (plans or {}).items():
        plan_xy = np.asarray(plan_xy, dtype=np.float64)
        if plan_xy.shape != (n, 2):
            raise ValueError(
                f"plan {name!r} has shape {plan_xy.shape}; the crash window's "
                f"grid needs ({n}, 2) — resample the plan the way the check "
                "scored it")
        plan_xy = freeze_after_reversal(plan_xy)
        layers.append(TrajectoryLayer(
            name, "prediction", _window_to_render_frame(plan_xy), window.t,
            footprint_corners=_window_to_render_frame(
                _plan_footprints(plan_xy, ck.EGO_LENGTH_M, ck.EGO_WIDTH_M)),
        ))
    boxes = [BoxLayer(
        name=f"{a.class_label} {a.track_id}",
        corners=_window_to_render_frame(np.stack([
            _rect_corners(x, y, yw, a.length, a.width)
            for (x, y), yw in zip(a.xy, a.yaw)])),
        times=window.t,
        valid=a.valid,
    ) for a in window.agents]
    meta = RenderMeta(clip_id=window.uuid, window_idx=window.window_idx)
    return layers, boxes, meta


def manifest_past_layer(present: np.ndarray) -> TrajectoryLayer:
    """The model's own input track (#203): the manifest's (20, 7) present poses
    the model was conditioned on, in the anchor frame. Preferred over the
    reconstruction's past whenever a manifest is at hand — on a clip with
    broken manifest poses the two disagree, and the video must show what the
    model actually consumed."""
    present = np.asarray(present, dtype=np.float64).reshape(PAST_LEN, 7)
    past_fr, _ = to_anchor_frame(present, present[-1:])
    return TrajectoryLayer("model's past poses", "past", past_fr, PAST_TIMES)


def crash_past_layer(window, clip, seconds: float = 2.0,
                     hz: float = HZ) -> TrajectoryLayer | None:
    """The recorded ego's last ``seconds`` before the anchor as the canonical
    blue *past* layer (#203), read from the tier3 export the window was cut
    from — the staged window itself starts at the anchor. A stand-in for the
    model's input when no manifest is given (see :func:`manifest_past_layer`);
    named so the legend says where it came from. None when the export does not
    reach back that far (a truncated layer would misstate how much lead-in
    there was)."""
    t_rel = -np.arange(int(round(seconds * hz)), -1, -1) / hz       # -2.0 … 0.0
    tier3_t = window.anchor_t + t_rel
    if tier3_t[0] < clip.ego_t[0] - 1e-6:
        return None
    enu = np.stack([np.interp(tier3_t, clip.ego_t, clip.ego_xy[:, 0]),
                    np.interp(tier3_t, clip.ego_t, clip.ego_xy[:, 1])], axis=1)
    return TrajectoryLayer("reconstruction past", "past",
                           _window_to_render_frame(window.to_window_frame(enu)),
                           t_rel)


def crash_zone_mark(window, radius_m: float | None = None,
                    window_s: float | None = None) -> ImpactZoneMark | None:
    """The labelled impact zone as a BEV mark — the recorded ego footprint at
    the event grown by the contact radius, exactly the self-test's zone. None
    when the window carries no event (nothing labelled to mark) or the event
    falls outside the horizon (no honest pose to mark it at)."""
    from badas_autonomy.evaluation.crash import selftest as st

    if window.event_t is None:
        return None
    kwargs = {}
    if radius_m is not None:
        kwargs["radius_m"] = radius_m
    if window_s is not None:
        kwargs["window_s"] = window_s
    zone = st.impact_zone(window, **kwargs)
    if not zone.in_horizon:
        # the event falls outside the window: the interpolated pose is clamped
        # to the horizon end, and drawing that as "where the crash happened"
        # would present a wrong location confidently
        return None
    poly = np.asarray(zone.ego_box.buffer(zone.radius_m).exterior.coords,
                      dtype=np.float64)
    return ImpactZoneMark(polygon=_window_to_render_frame(poly),
                          t_s=zone.t_s, window_s=zone.window_s)


def crash_verdict_rows(
    window, plans: dict[str, np.ndarray] | None = None,
    contact_tolerance_m: float | None = None,
) -> list[VerdictRow]:
    """Score the recorded trajectory (and any plans) with the a'-lite check
    and return the verdict card's rows — the same ``check_plan`` call the
    bench ledgers, so the card can never disagree with the JSONL."""
    from badas_autonomy.evaluation.crash import check as ck

    kwargs = {}
    if contact_tolerance_m is not None:
        kwargs["contact_tolerance_m"] = contact_tolerance_m

    def row(name: str, verdict) -> VerdictRow:
        min_d = verdict.min_distance_m
        return VerdictRow(
            name=name, verdict=verdict.verdict,
            first_contact_s=verdict.first_contact_s,
            min_distance_m=None if np.isinf(min_d) else float(min_d))

    # the recorded path cannot depart from itself, so no recorded_xy for GT
    rows = [row("recorded", ck.check_plan(window.ego_xy, window.agents,
                                          dt=window.dt, **kwargs))]
    for name, plan_xy in (plans or {}).items():
        rows.append(row(name, ck.check_plan(
            np.asarray(plan_xy, dtype=np.float64), window.agents,
            recorded_xy=window.ego_xy, dt=window.dt, **kwargs)))
    return rows


def frames_from_video(
    video_path: str | Path,
    anchor_s: float,
    t_start: float = float(PAST_TIMES[0]),
    t_end: float = float(FUTURE_TIMES[-1]),
    hz: float = HZ,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t_rel_anchor, BGR frame) from a source video at the canonical
    rate. ``anchor_s`` is where t=0 (the prediction anchor) sits in the video.

    Decodes sequentially and picks frames by index (nearest source frame to
    each requested time) — per-frame ``CAP_PROP_POS_MSEC`` seeking returns
    frames systematically one behind the requested time, which would put the
    camera ~100 ms behind the trajectory timeline in every video.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            raise ValueError(f"video reports no fps: {video_path}")
        ts = np.arange(t_start, t_end + 1e-6, 1.0 / hz)
        wanted = {}
        for t in ts:
            idx = int(round((anchor_s + t) * fps))
            if idx >= 0:
                wanted.setdefault(idx, []).append(float(t))
        if not wanted:
            return
        last = max(wanted)
        first = min(wanted)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for idx in range(first, last + 1):
            ok, frame = cap.read()
            if not ok:
                break
            for t in wanted.get(idx, ()):
                yield t, frame
    finally:
        cap.release()


# ------------------------------------------------------- navsim (#129) -----
#
# A thin per-source adapter, which is what ADR-0001 asks for: the renderer is
# never re-written, only fed. Everything below turns the navtest artefacts —
# a clip, the ego side-car and the per-mode export — into layers.
#
# THE FRAME CONVERSION IS THE WHOLE JOB, and it is the one the map got wrong
# once already. Our model and our pose chain both speak **x forward, y LEFT**.
# The canonical render speaks **(forward, right)**. So every layer here flips y,
# and that flip belongs HERE rather than in `navsim_adapter.py`, which feeds the
# scorer and must NOT flip (#118 proved NavSim is y-left too). Same numbers, two
# consumers, opposite conventions — which is exactly how the map came to believe
# the scorer needed a flip. Read `_forward_right` above: this does its job for
# points already anchored at t0, so there is no rotation left to apply.

# NavSim scores 4.0 s and only 4.0 s: the scorer's `proposal_sampling` is
# num_poses 40 at interval_length 0.1 (default_scoring_parameters.yaml), and every
# published agent submits the same horizon at 0.5 s spacing. We emit 6.4 s, so the
# LAST 2.4 S OF EVERY TRAJECTORY WE SUBMIT IS DISCARDED by `transform_trajectory`.
#
# Drawing the full 6.4 s therefore invites a reader to blame a segment that never
# entered the score — which is a mistake this ticket actually made, twice, when
# captioning stills: a departure visible at the top of a plot turned out to lie
# beyond 4.0 s while the real violation happened at 2.9 s. So layers are truncated
# to the scored window by default. Pass a larger horizon deliberately if the
# question is "what does the model emit" rather than "what was scored".
NAVSIM_SCORED_HORIZON_S = 4.0

NAVSIM_CLIP_FPS = 8.0
NAVSIM_CLIP_SPAN_S = 2.0
NAVSIM_CLIP_ENDS_AT_S = -0.125     # strictly history; t0 itself is never shown


def navsim_clip_frame_times(n_frames: int = 16) -> np.ndarray:
    """Seconds relative to t0 for each clip frame (split_policy.yaml, `clip`)."""
    return -NAVSIM_CLIP_SPAN_S + np.arange(n_frames) / NAVSIM_CLIP_FPS


def navsim_layers(
    past_pose_ego: np.ndarray,
    modes_xy: np.ndarray,
    labels: Sequence[str],
    interval_s: float = 0.1,
    horizon_s: float = NAVSIM_SCORED_HORIZON_S,
) -> list[TrajectoryLayer]:
    """Layers for one navtest scene: the ego history plus one layer per mode.

    ``past_pose_ego`` is the side-car's (20, 7) agent-frame chain ending at t0
    (`scripts/navsim_egostate.py`); only its xy is drawn. ``modes_xy`` is
    (M, 64, 2) in our agent frame, straight out of the export. ``labels`` names
    each mode — put its PDMS in the name and the render carries the score.

    No `gt` layer. PDM scoring has no reference path: a trajectory is scored
    against the map and the tracked objects, not against a recorded future, so
    drawing one would imply a target the number does not measure.
    """
    past_xy = np.asarray(past_pose_ego, dtype=np.float64)[:, :2]
    n_past = past_xy.shape[0]
    layers = [
        TrajectoryLayer(
            name="ego history",
            role="past",
            xy=np.stack([past_xy[:, 0], -past_xy[:, 1]], axis=1),
            times=(np.arange(n_past) - (n_past - 1)) * interval_s,
        )
    ]
    modes_xy = np.asarray(modes_xy, dtype=np.float64)
    if modes_xy.ndim != 3 or modes_xy.shape[2] != 2:
        raise ValueError(f"modes_xy must be (M, T, 2), got {modes_xy.shape}")
    if len(labels) != modes_xy.shape[0]:
        raise ValueError(f"{len(labels)} labels for {modes_xy.shape[0]} modes")
    t = (np.arange(modes_xy.shape[1]) + 1.0) * interval_s
    keep = t <= horizon_s + 1e-9
    t, modes_xy = t[keep], modes_xy[:, keep]
    for label, xy in zip(labels, modes_xy):
        layers.append(
            TrajectoryLayer(
                name=label,
                role="prediction",
                xy=np.stack([xy[:, 0], -xy[:, 1]], axis=1),
                times=t,
                # Every quotable NavSim row is uncond (#117), so no terminal
                # ring: nothing here was handed its endpoint.
                goal_conditioned=False,
            )
        )
    return layers


def navsim_human_layer(poses: np.ndarray, interval_s: float = 0.5,
                       horizon_s: float = NAVSIM_SCORED_HORIZON_S) -> TrajectoryLayer:
    """NavSim's privileged human path as a `gt` layer — CONTEXT, not the target.

    `poses` is (N, 3) [x, y, heading] from `navsim_score.py dump-human`, already
    in the rear-axle frame at t0 and already x forward / y LEFT, so only the
    render's y flip is applied.

    Labelled and coloured as `gt` because that is what the renderer's role
    vocabulary has for "what actually happened", but read the name literally: PDM
    scoring never compares a trajectory against this path. It is here to answer
    "where did the road actually go", which the 256x256 camera often cannot, and
    a reader must not take proximity to it as the thing being scored.
    """
    poses = np.asarray(poses, dtype=np.float64)
    times = (np.arange(len(poses)) + 1.0) * interval_s
    keep = times <= horizon_s + 1e-9
    poses, times = poses[keep], times[keep]
    xy = poses[:, :2]
    return TrajectoryLayer(
        name="human (context, not scored against)",
        role="gt",
        xy=np.stack([xy[:, 0], -xy[:, 1]], axis=1),
        times=times,
    )


def navsim_context(npz, token: str) -> ContextGeometry:
    """One token's map underlay from `navsim_score.py dump-drivable`.

    The polygons come out of the metric cache, so they are the same geometry
    `PDMScorer` queried for DAC. Same y flip as everything else here.
    """
    def rings(tag: str) -> list[np.ndarray]:
        key, off_key = f"{token}/{tag}/xy", f"{token}/{tag}/offsets"
        if key not in npz:
            return []
        xy, offs = npz[key], npz[off_key]
        flipped = np.stack([xy[:, 0], -xy[:, 1]], axis=1)
        return [flipped[a:b] for a, b in zip(offs[:-1], offs[1:]) if b - a >= 3]

    return ContextGeometry(drivable=rings("drivable"), route=rings("route"))


# ------------------------------------------------- counterfactual render ---
# Adapters for the counterfactual bench's per-model canonical render (#245,
# spec #243). One file per (clip, label), label being one of the 8 models or
# "recorded": left panel is the Simulation Lab's DGGT counterfactual render
# of that label's path with BADAS's own per-frame risk on it, right panel is
# the canonical BEV.
#
# Frame-time and frame-risk mapping is fixed by the bench's own render
# convention (#218 handover): the render covers ``pre_anchor_s`` seconds
# before the anchor through ``post_anchor_s`` after it, so render clock
# ``render_t = t_rel_anchor + pre_anchor_s``. ``pre_anchor_s`` is USUALLY
# ``RealWrapperConfig.trim_pre_anchor_s`` (2.0 s, giving the "frame 16 is the
# anchor" figure the #218 handover states for the 8 fps default) but is NOT a
# constant: ``real_reconstruct`` clamps the pre-anchor trim to the clip's own
# start (``video_trim_start = max(0, video_anchor_s - trim_pre_anchor_s)``),
# so a clip whose crash anchor sits under 2 s into its source video gets a
# shorter pre-anchor render and the runner does not exclude it. Every caller
# here MUST derive ``pre_anchor_s`` from that clip's own reconstruct record
# (``anchor_frame_index / recon_fps`` — exactly the value
# ``scripts/counterfactual_render.py`` already computes for the
# reconstruction-past layer) rather than assume 2.0 (#245 review).
POST_ANCHOR_S = 4.5   # not clamped by real_reconstruct — safe as a constant

# canonical.py's fonts, cards and margins are fixed PIXEL sizes (e.g. 24px
# banner text, 16px MARGIN) designed for a camera panel this tall — every
# other adapter's source video already is (see the reference crash-bench
# files, e.g. 08_MODEL_PASS_*_w268.mp4 at 2000x720). The DGGT render is only
# 280 px tall; composing it unresized makes every card and font in
# canonical.py oversized relative to the panel, which is what made the first
# Downloads pass at #245 unreadable — the zoom fix was not the (whole) bug.
CAMERA_HEIGHT_PX = 720


def counterfactual_camera_frames(
    render_video_path: str | Path,
    pre_anchor_s: float,
    post_anchor_s: float = POST_ANCHOR_S,
    hz: float = HZ,
    camera_height_px: int = CAMERA_HEIGHT_PX,
) -> Iterator[tuple[float, np.ndarray]]:
    """The DGGT render's frames at the canonical rate and the canonical
    camera-panel height — :func:`frames_from_video` pinned to THIS CLIP's own
    render coverage (see the module docstring above for why ``pre_anchor_s``
    cannot default), then each frame upscaled to ``camera_height_px`` tall
    (aspect ratio preserved, ``cv2.INTER_CUBIC``) since the DGGT render's own
    280 px is far below what canonical.py's fixed-pixel layout assumes (see
    :data:`CAMERA_HEIGHT_PX`). Never letterboxed — the frame's own aspect
    ratio sets its width, so the composed video's total width varies by
    render source (this is fine: canonical.py sizes the whole canvas off the
    camera frame it is handed, not the other way around)."""
    for t, frame in frames_from_video(render_video_path, anchor_s=pre_anchor_s,
                                      t_start=-pre_anchor_s, t_end=post_anchor_s,
                                      hz=hz):
        h, w = frame.shape[:2]
        if h == camera_height_px:
            yield t, frame
            continue
        new_w = max(1, int(round(w * camera_height_px / h)))
        yield t, cv2.resize(frame, (new_w, camera_height_px),
                            interpolation=cv2.INTER_CUBIC)


def risk_text_at(trace_t: np.ndarray, trace_p: np.ndarray, t_rel_anchor: float,
                 pre_anchor_s: float, match_tolerance_s: float = 1.0 / 16.0) -> str:
    """The camera-panel overlay text for one canonical frame: the render's own
    BADAS risk nearest ``t_rel_anchor``, read off a score-stage trace's own
    ``t``/``p`` arrays (``RiskTrace.t``/``RiskTrace.p`` — plain arrays here so
    this needs no import from ``evaluation.counterfactual``). ``trace.t`` is
    already in the render's own clock (seconds from the render's frame 0, not
    from the anchor), so the lookup is a nearest match against
    ``t_rel_anchor + pre_anchor_s`` (see the module docstring for why
    ``pre_anchor_s`` cannot default to a constant).

    The trace does not cover every render frame — BADAS's own warm-up skips
    the earliest ones — so a query that lands in that gap has no honest
    answer; ``match_tolerance_s`` (half a render frame at 8 fps by default)
    bounds how far the nearest match may be before this reports the
    placeholder instead of a stale-looking number from a different frame."""
    trace_t = np.asarray(trace_t, dtype=np.float64)
    trace_p = np.asarray(trace_p, dtype=np.float64)
    if len(trace_t) == 0:
        return "BADAS risk n/a"
    render_t = t_rel_anchor + pre_anchor_s
    idx = int(np.argmin(np.abs(trace_t - render_t)))
    if abs(trace_t[idx] - render_t) > match_tolerance_s:
        return "BADAS risk --"
    return f"BADAS risk {trace_p[idx]:.2f}"


def reconstruction_past_layer(
    ego_path_xz: np.ndarray, recon_fps: float, anchor_frame_index: float,
    scale_units_per_m: float | None, fit_R: np.ndarray | None,
    fit_t: np.ndarray | None, seconds: float = 2.0,
) -> TrajectoryLayer | None:
    """The reconstruction's OWN recorded ego path before the anchor, brought
    back into the metric anchor frame by inverting the same Sim(3) fit the
    render used (``scale_units_per_m``, ``fit_R``, ``fit_t`` — the fields
    :func:`evaluation.counterfactual.injected_path.build_injected_path`
    exposes on its ``InjectedPath``, so this is the SAME fit, not a refit).
    Drawn as its OWN past layer (#245, user story 17): a scale or fit error
    then shows as two blue lines that do not overlay, rather than a corrected
    line that hides the error. ``None`` when the clip has no usable fit (the
    render itself would then also be unusable) or the reconstruction does not
    reach back ``seconds`` before the anchor.

    ``apply_sim3(s, R, t, metric_xy) = s * (R @ metric_xy.T).T + t = scene_xy``
    (``mining.audit_scoring.apply_sim3``); inverting for row vectors:
    ``metric_xy = (scene_xy - t) @ R / s`` (R is orthogonal, so ``R.T`` applied
    on the right of a row vector is ``@ R``).
    """
    if scale_units_per_m is None or fit_R is None or fit_t is None:
        return None
    ego_path_xz = np.asarray(ego_path_xz, dtype=np.float64)
    first = max(0, int(np.ceil(anchor_frame_index - seconds * recon_fps)))
    last = int(np.floor(anchor_frame_index))
    if last < first or last >= len(ego_path_xz):
        return None
    idxs = np.arange(first, min(last, len(ego_path_xz) - 1) + 1)
    scene_xy = ego_path_xz[idxs]
    metric_xy = (scene_xy - np.asarray(fit_t, dtype=np.float64)) @ np.asarray(
        fit_R, dtype=np.float64) / scale_units_per_m
    t_rel = (idxs - anchor_frame_index) / recon_fps
    # named distinctly from crash_past_layer's "reconstruction past" (a tier3
    # export re-read, unrelated to this fit) so the two are never confused;
    # drawn dashed (canonical.TrajectoryLayer.style, #245 review) since
    # ADR-0001 keeps it COLOR_PAST same as the recorded-past layer -- the
    # dash is the only thing that still tells the two apart on screen.
    return TrajectoryLayer("reconstruction past (DGGT, scaled)", "past",
                           _window_to_render_frame(metric_xy), t_rel,
                           style="dashed")


def counterfactual_window_layers(
    window, present: np.ndarray, label: str, driven_xy_m: np.ndarray | None,
    ego_path_xz: np.ndarray | None = None, recon_fps: float | None = None,
    anchor_frame_index: float | None = None,
    scale_units_per_m: float | None = None, fit_R: np.ndarray | None = None,
    fit_t: np.ndarray | None = None,
) -> tuple[list[TrajectoryLayer], list["BoxLayer"], RenderMeta]:
    """Layers + agent boxes for one (clip, label) per-model render (#245).

    Built entirely from :func:`crash_window_layers` plus two past layers, so
    ``label == "recorded"`` runs the exact same code with no special case:
    pass ``driven_xy_m=None`` and the model-plan layer is simply absent (the
    window's own recorded GT layer, already drawn, IS the future being
    judged). For any other label, ``driven_xy_m`` is that model's driven path
    on the window's own grid (``InjectedPath.driven_xy_m``, trimmed to the
    window length) and becomes ``crash_window_layers``' one prediction layer
    — never more than one, by construction, since ``plans`` here has at most
    one entry.

    ``present`` supplies the recorded-past layer (:func:`manifest_past_layer`
    — the manifest's actual recorded poses before the anchor, the crash
    bench's own "recorded past"). The reconstruction-past layer
    (:func:`reconstruction_past_layer`) is added only when its scale-fit
    inputs are given and usable; layer order is recorded past, reconstruction
    past, then whatever :func:`crash_window_layers` returns (recorded GT +
    agent boxes + at most one model future).
    """
    plans = {}
    if label != "recorded" and driven_xy_m is not None:
        n = len(window.t)
        driven = np.asarray(driven_xy_m, dtype=np.float64)[:n]
        if len(driven) < n:
            raise ValueError(
                f"driven_xy_m for {label!r} has {len(driven)} rows; the "
                f"window's grid needs {n}")
        plans = {label: driven}
    layers, boxes, meta = crash_window_layers(window, plans)
    layers.insert(0, manifest_past_layer(present))
    if ego_path_xz is not None and recon_fps is not None and anchor_frame_index is not None:
        recon_past = reconstruction_past_layer(
            ego_path_xz, recon_fps, anchor_frame_index,
            scale_units_per_m, fit_R, fit_t)
        if recon_past is not None:
            layers.insert(1, recon_past)
    return layers, boxes, meta


# Margin around the ego layers' own points within which an agent box still
# counts toward the BEV's zoom (#245 review, Lorenzo's eyeball feedback: a
# single agent 40 m forward / -20 m lateral of the ego was forcing the BEV
# out to +/-40 m while the ego paths — the thing being compared — sat in a
# few pixels). ~2 car widths beyond the ego's own path: wide enough to keep a
# genuinely adjacent agent in frame, tight enough that a car one lane further
# out no longer sets the zoom.
AGENT_BOX_ZOOM_MARGIN_M = 8.0


def boxes_near_paths(
    boxes: list["BoxLayer"], layers: list[TrajectoryLayer],
    margin_m: float = AGENT_BOX_ZOOM_MARGIN_M,
) -> list["BoxLayer"]:
    """The agent boxes that ever come within ``margin_m`` of any of
    ``layers``' own points — what the BEV frame should be fitted to. Mirrors
    :func:`badas_autonomy.viz.render_crash.boxes_near_zone`'s near-culling,
    against every ego layer's points instead of one impact zone (there is no
    zone here — the counterfactual render has no crash-check verdict). Far
    boxes still draw; they just no longer set the zoom."""
    pts = np.concatenate(
        [l.xy[np.isfinite(l.xy).all(axis=1)] for l in layers if len(l.xy)],
        axis=0) if layers else np.zeros((0, 2))
    if len(pts) == 0:
        return list(boxes)
    near = []
    for b in boxes:
        c = b.corners[b.valid].reshape(-1, 2)
        c = c[np.isfinite(c).all(axis=1)]
        if len(c) == 0:
            continue
        d = np.linalg.norm(c[:, None, :] - pts[None, :, :], axis=-1)
        if float(d.min()) <= margin_m:
            near.append(b)
    return near


def counterfactual_fit_targets(
    layers: list[TrajectoryLayer], boxes: list["BoxLayer"],
    margin_m: float = AGENT_BOX_ZOOM_MARGIN_M,
) -> tuple[list[TrajectoryLayer], list["BoxLayer"]]:
    """What :func:`canonical.render_canonical`'s ``fit_layers``/``fit_boxes``
    should be for a :func:`counterfactual_window_layers` result (#245 review).

    ``fit_layers`` is every layer :func:`counterfactual_window_layers`
    returns unchanged — recorded past, reconstruction past, recorded future,
    and (when present) this label's own future, i.e. every ego layer there
    is. No further clipping is needed: the past layers already stop 2 s
    before the anchor and the future layers already stop at the crash
    bench's own scored horizon (``CrashWindow.t``'s own last entry —
    ``evaluation.crash.tier3.HORIZON_S``, not redefined here), so nothing
    beyond what the render is judged on can ever set the zoom.

    ``fit_boxes`` drops agent boxes that never come within
    :data:`AGENT_BOX_ZOOM_MARGIN_M` of an ego layer (:func:`boxes_near_paths`)
    — the fix for a single far parked car forcing the whole BEV out. Far
    boxes are still passed through to the caller's ``boxes`` and still draw;
    only the FIT ignores them.
    """
    return layers, boxes_near_paths(boxes, layers, margin_m)
