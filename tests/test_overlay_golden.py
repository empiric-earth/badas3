"""Overlay golden frames: `render_frame` at the worker's output size must stay byte-identical.

Every state in `_states()` is rendered at the default `OverlayStyle` (panel_h=1080 -> 1920x1080) and compared with a
committed PNG under `tests/data/overlay_golden/`. There is no tolerance: a change that needs one is a look change and
goes to the overlay owner. The gate also pins `OverlaySession.futures_world`, `pose_at` / `trail_until` and
`fit_geometry`, because the states are built from them.

Every state has its own synthetic camera picture, risk history and speed history (seeded by its place in
`STATE_NAMES`), so a cache keyed on part of the input shows another state's picture or strip. Each state is rendered
twice; the two renders must be different arrays that share no memory (a shared output buffer fails), and the
comparison uses copies.

Two production state shapes are covered (a field that one sets and the other does not takes a different branch):
  worker    - `badas3/overlay/offline.py:73-74` (`iter_states`): risk_history, risk_history_t, speed_history,
              timeline_end and progress are set.
  streaming - `badas3/overlay/streaming.py:68-69`: only risk_history (or None), progress=1.0, no times,
              no speed history, no timeline_end.
The builders copy those field lists by hand (`iter_states` needs a video); keep them in step with those lines.

Branches with a state of their own: a risk exactly on the caution and the danger edge (`all_band_*_edge`), a worker
clip whose first window is still filling (`all_filling_worker`), a display time between two anchors over a
session whose futures change from anchor to anchor (`all_between_anchors`), alternates whose dashed line ends inside
the card (`all_alt_ends_inside`), the MEASURED callout (`all_measured_left` / `_right`, t=2.5 s, the first seconds
after ready: the measured tail is clear of the ego marker only then) and the `alt_prob_floor` skip (`all_alt_floor`).
`scripts/overlay_golden_mutations.py` lists the source mutations each state must turn red and re-runs them.

Goldens are compared only under the layout and font stack they were made with (see `manifest.json`): RAQM layout,
FreeType major.minor, HarfBuzz major, machine type (`platform.machine()`) and OpenCV version equal. Elsewhere the
frame tests skip with the reason, and fail when the `CI` environment variable is set, so CI never loses the gate
silently. Machine type and OpenCV are keyed because the camera `INTER_AREA` resize differs on arm64. Regenerate on
x86_64 Linux, CI's machine type, or CI fails naming the machine.

Regenerate (a look change only), with every frame selected (no -k, no node ids):
    BADAS3_REGEN_GOLDEN=1 python -m pytest tests/test_overlay_golden.py
Only "1" or "true" regenerates; the variable is refused under CI. Regenerating from a speed-up change is a red flag:
those must leave the frames identical. Regeneration ignores a font-stack drift (it records the new stack) but is
refused when RAQM is off.

The lockup is the text wordmark in every state but `all_png_lockup`, which draws it from an image file: a synthetic
RGBA stand-in under `tests/data/overlay_lockup/` (the brand PNG is not in the public export) that is scaled down.

Not covered: the guards
no state hits (`Text.commit` empty ops and anchor "m", `dashed_polyline` / `faded_polyline` / `_alpha_paste` early
returns, `OverlayStyle.__post_init__` error, `dial` last step), the `speed_strip` `linspace` x axis (no caller passes
speeds without times), `polyline` and `dashed_polyline` with alpha < 1 (every caller passes 1.0), the zero-length
segment arm of `dashed_polyline`, `leader` and `render_bev` (`render_frame` never calls them), and the worker's hazard
pause card (`HazardCard.draw_hazard_freeze`).
"""
import json
import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import PIL
from PIL import Image
import pytest
from PIL import features

from badas3.overlay import OverlayState, OverlayStyle, fit_geometry, render_frame
from badas3.overlay import draw
from badas3.overlay.offline import blended_futures
from test_overlay import synthetic_session

GOLDEN_DIR = Path(__file__).parent / "data" / "overlay_golden"
MANIFEST = GOLDEN_DIR / "manifest.json"
SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
ALT_FLOOR_PROBS = np.array([0.90, 0.05, 0.03, 0.01, 0.005, 0.005])  # two alternates above the 0.02 floor, three below
T_FRAME = 7.5          # display time of the states, seconds
STATE_NAMES = [
    "all_filling", "all_low", "all_caution", "all_high_provisional", "all_stopped", "all_right_turn",
    "all_measured_left", "all_measured_right", "all_alt_floor", "all_band_caution_edge", "all_band_danger_edge",
    "all_filling_worker", "all_between_anchors", "all_alt_ends_inside",
    "risk_ready", "risk_filling", "speed_ready", "speed_filling", "speed_streaming", "trajectory_ready",
    "trajectory_filling", "ego_pose_ready", "ego_pose_filling",
    "all_png_lockup"]   # appended last: the seeds are positional, so the states above keep their frames
PNG_LOCKUP_STATES = {"all_png_lockup"}      # these render the lockup from an image file, the rest the text wordmark
LOCKUP_DIR = Path(__file__).parent / "data" / "overlay_lockup"
STAND_IN_LOCKUP = LOCKUP_DIR / "stand_in_lockup.png"
STAND_IN_SIZE = (1440, 96)                  # (w, h); the lockup is drawn 232 px wide, so it is scaled down by 6.2
T_MEASURED = 2.5       # the measured tail is clear of the ego marker only this early (t ~1.9-3.5 s)


def _stand_in_lockup():
    """A synthetic RGBA image in place of the brand lockup (which is not in the public export): hard 0 / 255 alpha stripes of
    odd period, a half-transparent band and a transparent margin, so a change of the resample filter moves many pixels."""
    w, h = STAND_IN_SIZE
    x = np.arange(w)[None, :].repeat(h, 0)
    y = np.arange(h)[:, None].repeat(w, 1)
    alpha = np.where((x // 7) % 2 == 0, 255, 0)
    alpha = np.where((y > 40) & (y < 56), 128, alpha)
    alpha = np.where((x < 40) | (x >= w - 40) | (y < 8) | (y >= h - 8), 0, alpha)
    grey = np.where((y > 60) & (y < 80), 170, 255)
    rgba = np.stack([grey, grey, grey, alpha], axis=2).astype(np.uint8)
    return rgba


def _stack():
    """The render environment that decides the pixels (recorded in the manifest)."""
    return {
        "python": sys.version.split()[0], "pillow": PIL.__version__,
        "freetype": features.version("freetype2"), "harfbuzz": features.version("harfbuzz"),
        "raqm": bool(features.check("raqm")), "fribidi": features.version("fribidi"),
        "opencv": cv2.__version__, "numpy": np.__version__, "machine": platform.machine(),
    }


def _major(v, n):
    return ".".join((v or "").split(".")[:n])


def _camera(seed=0):
    """Deterministic 1280x720 BGR gradient with a few hard edges (never random), shifted and channel-permuted per seed
    so no two states show the same picture."""
    y, x = np.mgrid[0:720, 0:1280]
    cam = np.stack([(x * 255 // 1279), (y * 255 // 719), ((x + y) * 255 // 1999)], -1).astype(np.uint8)
    cam[300:420, 400:880] = (30, 30, 30)
    cam[::90] = 255
    cam = np.roll(cam, (seed * 53 % 720, seed * 211 % 1280), axis=(0, 1))
    return np.ascontiguousarray(cam[..., [(seed + c) % 3 for c in range(3)]])


def _history(s, seed):
    """A risk history of the session's length, its own per seed."""
    return np.clip(0.5 + 0.5 * np.sin(s.anchor_t / 3 + 0.9 * seed), 0, 1).astype(np.float32)


def _speeds(s, seed):
    """A speed history of the session's length with some slope, its own per seed."""
    return (s.speed_mps * (0.75 + 0.25 * np.cos(s.anchor_t / 2 + 0.7 * seed))).astype(np.float32)


def _session(**kw):
    return synthetic_session(seconds=20.0, fps=30.0, kappa=kw.get("kappa", 0.02), v=10.0, yaw_rate=kw.get("yaw_rate", 0.2))


def _varying_session():
    """A session whose futures and probabilities differ from one anchor to the next (the stock one repeats a single
    future), so a display time between two anchors shows a blend that is not the anchor's own futures."""
    s = _session()
    n = len(s.anchor_t)
    s.trajectory_controls = s.trajectory_controls.copy()
    s.trajectory_controls[..., 1] += (0.03 * np.sin(np.arange(n) * 1.3))[:, None, None]
    s.trajectory_logits = s.trajectory_logits.copy()
    s.trajectory_logits[:, 1] = 2.0 + 2.0 * np.sin(np.arange(n) * 0.9)
    return s


def _worker_state(s, fut, pr, t, seed, ready=True, risk=None, history=None, blend=False, **over):
    """`offline.iter_states` fields (offline.py:73-82). `blend` evaluates the futures like `blend=True` there."""
    t_end = (s.n_frames - 1) / s.fps
    st = OverlayState(t=t, camera_bgr=_camera(seed), ready=ready, risk_history=_history(s, seed) if history is None else history,
                      risk_history_t=s.anchor_t, speed_history=_speeds(s, seed),
                      timeline_end=t_end, progress=min(t / t_end, 1.0), label=None)
    if ready:
        k = max(int(np.searchsorted(s.anchor_t, t, side="right")) - 1, 0)
        st.position, st.heading, st.speed_mps = s.pose_at(t)
        st.trail = s.trail_until(t)
        st.futures, st.probs = blended_futures(s, fut, pr, t) if blend else (fut[k], pr[k])
        st.risk = s.risk_at(t) if risk is None else risk
    for key, val in over.items():
        setattr(st, key, val)
    return st


def _streaming_state(s, fut, pr, t, seed, ready=True, history=None, risk=None, **over):
    """`streaming.py:68-69` fields: risk_history only, progress 1.0, no times / speed history / timeline_end."""
    st = OverlayState(t=t, camera_bgr=_camera(seed), ready=ready, risk_history=history, progress=1.0, label="LIVE")
    if ready:
        k = max(int(np.searchsorted(s.anchor_t, t, side="right")) - 1, 0)
        st.position, st.heading, st.speed_mps = s.pose_at(t)
        st.trail = s.trail_until(t)
        st.futures, st.probs = fut[k], pr[k]
        st.risk = s.risk_at(t) if risk is None else risk
    for key, val in over.items():
        setattr(st, key, val)
    return st


def _states():
    """name -> (OverlayStyle kwargs, state builder shape 'W'|'S', state, geometry). Every state has its own camera
    picture, risk history and speed history (seed = its place in STATE_NAMES)."""
    s = _session()
    fut, pr = s.futures_world()
    geo = fit_geometry(s, OverlayStyle(), fut, pr)
    sr = _session(kappa=-0.02, yaw_rate=-0.2)
    fut_r, pr_r = sr.futures_world()
    geo_r = fit_geometry(sr, OverlayStyle(), fut_r, pr_r)
    sv = _varying_session()
    fut_v, pr_v = sv.futures_world()
    geo_v = fit_geometry(sv, OverlayStyle(), fut_v, pr_v)
    t = T_FRAME
    seed = {n: i + 1 for i, n in enumerate(STATE_NAMES)}
    style = OverlayStyle()
    # a stopped ego: trail and futures collapsed on the ego, speed 0
    stop = _worker_state(s, fut, pr, t, seed["all_stopped"], risk=0.3)
    stop.speed_mps = 0.0
    stop.trail = np.tile(stop.position, (40, 1))
    stop.futures = np.tile(stop.position, (6, 64, 1)).astype(float)
    # streaming trail with a provisional tail and a high-risk history
    hi = _streaming_state(s, fut, pr, t, seed["all_high_provisional"],
                          history=np.clip(_history(s, seed["all_high_provisional"]) + 0.4, 0, 1).astype(float), risk=0.9)
    hi.trail_provisional_from = len(hi.trail) // 2
    # risk exactly on a band edge, now and in the history (float64: 0.5 / 0.8 are the thresholds bit for bit)
    # in plateaus: the timeline strip interpolates between samples, so only a flat stretch lands exactly on the edge
    levels = np.array([0.2, style.caution, style.danger, 0.65, style.caution, 0.95])
    edge = np.repeat(levels, -(-len(s.anchor_t) // len(levels)))[:len(s.anchor_t)]
    # alternates that end inside the card: the dashed line stops short of the card edge, its last dash cut short
    short = _worker_state(s, fut, pr, t, seed["all_alt_ends_inside"], risk=0.2)
    short.futures = np.asarray(short.futures, float).copy()
    for k in range(1, len(short.futures)):
        short.futures[k] = short.position + (short.futures[k] - short.position) * (0.11 + 0.012 * k)
    R = {"risk_ready": ("risk", "W"), "risk_filling": ("risk", "S"), "speed_ready": ("speed", "W"),
         "speed_filling": ("speed", "W"), "speed_streaming": ("speed", "S"), "trajectory_ready": ("trajectory", "W"),
         "trajectory_filling": ("trajectory", "W"), "ego_pose_ready": ("ego_pose", "W"),
         "ego_pose_filling": ("ego_pose", "W")}
    mid_t = float(sv.anchor_t[60] + 0.3 * (sv.anchor_t[61] - sv.anchor_t[60]))   # 30 % of the way between two anchors
    out = {
        "all_filling": ({}, "S", _streaming_state(s, fut, pr, 1.0, seed["all_filling"], ready=False), geo),
        "all_low": ({}, "W", _worker_state(s, fut, pr, t, seed["all_low"], risk=0.2), geo),
        "all_caution": ({}, "W", _worker_state(s, fut, pr, t, seed["all_caution"], risk=0.6), geo),
        "all_high_provisional": ({}, "S", hi, geo),
        "all_stopped": ({}, "W", stop, geo),
        "all_right_turn": ({}, "W", _worker_state(sr, fut_r, pr_r, t, seed["all_right_turn"], risk=0.2), geo_r),
        # the first seconds after ready on every worker clip: the MEASURED callout (draw.py:675-676), both dx arms
        "all_measured_left": ({}, "W", _worker_state(s, fut, pr, T_MEASURED, seed["all_measured_left"], risk=0.2), geo),
        "all_measured_right": ({}, "W", _worker_state(sr, fut_r, pr_r, T_MEASURED, seed["all_measured_right"], risk=0.2), geo_r),
        # a confident selector: alternates under `alt_prob_floor` are skipped (draw.py:660)
        "all_alt_floor": ({}, "W", _worker_state(s, fut, pr, t, seed["all_alt_floor"], risk=0.2, probs=ALT_FLOOR_PROBS), geo),
        # risk == caution and == danger: the band edges belong to the higher band (`<` at the thresholds)
        "all_band_caution_edge": ({}, "W", _worker_state(s, fut, pr, t, seed["all_band_caution_edge"], risk=style.caution,
                                                        history=edge.astype(float)), geo),
        "all_band_danger_edge": ({}, "W", _worker_state(s, fut, pr, t, seed["all_band_danger_edge"], risk=style.danger,
                                                       history=edge[::-1].astype(float)), geo),
        # a worker clip whose first window is not complete yet: history, times and speeds are set, `ready` is not
        "all_filling_worker": ({}, "W", _worker_state(s, fut, pr, 1.0, seed["all_filling_worker"], ready=False), geo),
        # a display time between two anchors: futures, probabilities, pose and risk are interpolated
        "all_between_anchors": ({}, "W", _worker_state(sv, fut_v, pr_v, mid_t, seed["all_between_anchors"], blend=True), geo_v),
        "all_alt_ends_inside": ({}, "W", short, geo),
        # the lockup drawn from an image file (draw.py `_lockup`, PNG branch), scaled down with the resample filter
        "all_png_lockup": ({}, "W", _worker_state(s, fut, pr, t, seed["all_png_lockup"], risk=0.2), geo),
    }
    for name, (focus, shape) in R.items():
        ready = not name.endswith("filling")
        if name == "speed_streaming":
            st = _streaming_state(s, fut, pr, t, seed[name])
        elif shape == "S":
            st = _streaming_state(s, fut, pr, 1.0, seed[name], ready=False)
        else:
            st = _worker_state(s, fut, pr, 1.0 if not ready else t, seed[name], ready=ready)
        out[name] = ({"focus": focus}, shape, st, geo)
    return {n: out[n] for n in STATE_NAMES}


@pytest.fixture
def _lockup_source(request, monkeypatch):
    """Pick the lockup source by state: the committed synthetic stand-in for PNG_LOCKUP_STATES, else the text wordmark
    (the brand PNG is not in the public export). `_lockup` is cached on the width only, so the cache is cleared around it."""
    if request.node.callspec.params["name"] in PNG_LOCKUP_STATES:
        assert STAND_IN_LOCKUP.is_absolute()        # os.path.join(_BRAND_DIR, absolute) is the absolute path
        monkeypatch.setattr(draw, "_LOCKUP_WHITE", str(STAND_IN_LOCKUP))
    else:
        monkeypatch.setattr(draw, "_LOCKUP_WHITE", "<missing>")
    draw._lockup.cache_clear()
    yield
    monkeypatch.undo()
    draw._lockup.cache_clear()


def _ci(env):
    """CI is set unless empty, "0" or "false"."""
    return env.get("CI", "").strip().lower() not in ("", "0", "false")


def _regen_requested(env):
    """Regenerate only for an explicit "1" or "true" (case-insensitive): "0", "false" or a typo never turn the gate off."""
    return env.get("BADAS3_REGEN_GOLDEN", "").strip().lower() in ("1", "true")


def _check_regen(env, n_selected):
    """True when the goldens are to be rewritten. Fails under CI, and when the run does not select every golden frame
    (the manifest records one stack for all the PNGs, so a subset would leave PNGs from two stacks under one manifest)."""
    if not _regen_requested(env):
        return False
    if _ci(env):
        pytest.fail("BADAS3_REGEN_GOLDEN is set under CI: regeneration is refused so a leaked variable cannot turn the gate off")
    if n_selected != len(STATE_NAMES):
        pytest.fail(f"regeneration needs all {len(STATE_NAMES)} golden frames selected, got {n_selected}: drop -k and node ids")
    return True


def _enforce_stack(cur, ref, env, regen=False):
    """Skip (fail under CI) when the render stack (font stack, machine type, OpenCV version) differs from the one the goldens were made with. A regenerating run
    records the new stack, so it ignores a drift, but it is refused when RAQM is off: goldens made without RAQM
    would fail everywhere else."""
    reason = None
    if not cur["raqm"]:
        reason = "RAQM layout unavailable (system libfribidi.so.0 missing?)"
        if regen:
            pytest.fail(f"regeneration refused: {reason}")
    elif regen:
        return
    else:
        diffs = [f"{label} {cur_v} differs from goldens' {ref_v}" for label, cur_v, ref_v in (
            ("FreeType", _major(cur["freetype"], 2), _major(ref.get("freetype"), 2)),
            ("HarfBuzz", _major(cur["harfbuzz"], 1), _major(ref.get("harfbuzz"), 1)),
            ("machine", cur["machine"], ref.get("machine")),
            ("OpenCV", cur["opencv"], ref.get("opencv"))) if cur_v != ref_v]
        if diffs:
            reason = "render stack differs: " + "; ".join(diffs)
    if reason:
        msg = f"{reason}; runtime {cur}, goldens {ref}"
        if _ci(env):
            pytest.fail(msg)
        pytest.skip(msg)


def _enforce_stack_from_manifest(regen=False, env=None):
    env = os.environ if env is None else env
    cur = _stack()
    ref = json.loads(MANIFEST.read_text())["stack"] if MANIFEST.exists() else cur
    _enforce_stack(cur, ref, env, regen)


def _guard(env, n_selected):
    """True when this run regenerates. The regen rules (CI, subset) come first, then the stack check."""
    regen = _check_regen(env, n_selected)
    _enforce_stack_from_manifest(regen, env)
    return regen


@pytest.fixture
def _font_stack_guard(request):
    return _guard(os.environ, sum(1 for i in request.session.items if i.originalname == "test_golden_frame"))


def _render(style_kw, st, geo):
    return render_frame(st, geo, OverlayStyle(**style_kw))




@pytest.fixture(scope="module")
def states():
    return _states()


@pytest.mark.parametrize("name", STATE_NAMES)
def test_golden_frame(name, states, request, _lockup_source, _font_stack_guard):
    style_kw, _, st, geo = states[name]
    r1 = _render(style_kw, st, geo)
    r2 = _render(style_kw, st, geo)
    assert r1 is not r2 and not np.shares_memory(r1, r2), f"{name}: renders share one buffer"
    a, b = r1.copy(), r2.copy()                       # compare copies: a later render must not rewrite an earlier one
    assert np.array_equal(a, b), f"{name}: two renders of one state differ"           # I3
    # which lockup source was drawn, checked by the alpha shape (independent of the resample filter) before any regeneration
    # can bake the wrong one into a golden
    w, h = STAND_IN_SIZE
    shape = draw._lockup(232)[1].shape
    assert draw._lockup.cache_info().currsize == 1
    assert (shape == (round(h * 232 / w), 232)) == (name in PNG_LOCKUP_STATES), f"{name}: lockup alpha shape {shape}"
    path = GOLDEN_DIR / f"{name}.png"
    if _font_stack_guard:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), a, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        manifest = {"layout": "raqm", "stack": _stack(),
                    "states": {n: states[n][1] for n in STATE_NAMES}}
        MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        pytest.skip("golden regenerated")
    ref = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert ref is not None, f"missing golden {path}"
    assert ref.shape == a.shape == (1080, 1920, 3)
    if not np.array_equal(ref, a):
        diff = np.any(ref != a, axis=2)
        ys, xs = np.nonzero(diff)
        pytest.fail(f"{name}: {int(diff.sum())} px differ, bbox x {xs.min()}-{xs.max()} y {ys.min()}-{ys.max()}; "
                    f"runtime {_stack()}; goldens {json.loads(MANIFEST.read_text())['stack']}")


def test_stand_in_lockup_is_synthetic_rgba_and_forces_a_resize():
    im = Image.open(STAND_IN_LOCKUP)
    assert im.mode == "RGBA" and im.size == STAND_IN_SIZE
    rgba = np.asarray(im)
    assert np.array_equal(rgba, _stand_in_lockup()), "the committed stand-in differs from its generator"
    alpha = rgba[..., 3]
    assert alpha.min() == 0 and alpha.max() == 255 and ((alpha > 0) & (alpha < 255)).any()
    assert im.width > 232 and im.width % 232 != 0      # the lockup is drawn 232 px wide: a fractional down-scale


def test_golden_set_is_complete(states):
    assert list(states) == STATE_NAMES
    assert len(STATE_NAMES) >= 6
    assert sorted(p.stem for p in GOLDEN_DIR.glob("*.png")) == sorted(STATE_NAMES)
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["layout"] == "raqm" and manifest["stack"]["raqm"] is True
    assert all(isinstance(manifest["stack"].get(k), str) and manifest["stack"][k] for k in ("machine", "opencv"))
    assert manifest["states"] == {n: states[n][1] for n in STATE_NAMES}
    for focus in ("all", "risk", "speed"):                                             # I4b: both shapes per history reader
        shapes = {states[n][1] for n in STATE_NAMES if states[n][0].get("focus", "all") == focus}
        assert shapes == {"W", "S"}, focus


@pytest.mark.parametrize("with_times", [True, False])
def test_risk_strip_follows_the_contents_of_a_reused_history_array(with_times):
    """The streaming renderer builds a new history array each frame and frees it, so CPython reuses its id: a strip
    cached on `id(history)` would freeze the live strip. Same array object, different contents -> different strips."""
    style = OverlayStyle()
    hist = np.full(20, 0.1)
    times = np.linspace(0.0, 19.0, 20) if with_times else None
    kw = dict(times=times, t_end=19.0) if with_times else {}
    low = draw.risk_timeline(300, hist, style, **kw).copy()
    hist[:] = 0.95
    high = draw.risk_timeline(300, hist, style, **kw)
    assert not np.array_equal(low, high)
    assert (high == np.array(style.timeline_high, np.uint8)).all(-1).any()


def test_bench_script_runs(capsys):
    sys.path.insert(0, str(SCRIPTS))
    try:
        import bench_render_frame
    finally:
        sys.path.remove(str(SCRIPTS))
    names = {"Text.commit": draw.Text.commit, "Text.width": draw.Text.__dict__["width"], "render_trace": draw.render_trace,
             "dashed_polyline": draw.dashed_polyline, "np.full": np.full}
    threads = cv2.getNumThreads()
    torch = sys.modules.get("torch")
    tthreads = torch.get_num_threads() if torch else None
    bench_render_frame.main(["--frames", "2", "--repeat", "1"])
    out = capsys.readouterr().out
    for section in ("text.commit", "text.width", "np.full calls", "trace", "rest", "total"):
        assert section in out
    assert (draw.Text.commit, draw.Text.__dict__["width"], draw.render_trace, draw.dashed_polyline, np.full) == tuple(names.values())
    assert cv2.getNumThreads() == threads
    if torch:
        assert torch.get_num_threads() == tthreads


def _mutations_script():
    sys.path.insert(0, str(SCRIPTS))
    try:
        import overlay_golden_mutations
    finally:
        sys.path.remove(str(SCRIPTS))
    return overlay_golden_mutations


def test_mutation_verdict_is_judged_against_the_baseline():
    v = _mutations_script().verdict
    assert v({"a"}, {"a", "b"}, set()) == "PASS"
    assert v({"a", "b"}, {"a"}, set()).startswith("FAIL")
    assert v({"a"}, {"a"}, {"a"}).startswith("BASELINE-RED")        # already red without the mutation: not caught
    assert v({"a"}, {"c"}, {"c"}).startswith("FAIL")                # only the baseline's own red state is red
    assert v(set(), {"c"}, {"c"}) == "UNTAKEN"
    assert v(set(), {"a", "c"}, {"c"}) == "TAKEN"
    assert v(None, {"a"}, set()) == "INFO"


def test_mutation_run_without_a_pytest_summary_is_an_error_and_a_moved_string_a_skip(monkeypatch):
    m = _mutations_script()
    entry = ("m", m.DRAW, "def risk_timeline(", "def risk_timeline (", {"x"})
    monkeypatch.setattr(m, "run_suite", lambda work, python: (set(), None, -9, ""))    # an OOM kill
    assert m.run_one(entry, sys.executable, set()).startswith("ERROR")
    gone = ("m", m.DRAW, "no such source string anywhere", "x", {"x"})
    assert "occurs 0 times" in m.run_one(gone, sys.executable, set()) and m.run_one(gone, sys.executable, set()).startswith("SKIP")


def _script_with_one_mutation(monkeypatch, runs):
    """The mutation script with a one-entry table and a stubbed suite: `runs` is the list of run_suite results, baseline first."""
    m = _mutations_script()
    entry = ("m", m.DRAW, "def risk_timeline(", "def risk_timeline (", {"a"})
    monkeypatch.setattr(m, "table", lambda: [entry])
    monkeypatch.setattr(m, "copy_tree", lambda work: (work / m.DRAW).parent.mkdir(parents=True, exist_ok=True)
                        or (work / m.DRAW).write_text((m.ROOT / m.DRAW).read_text()))
    it = iter(runs)
    monkeypatch.setattr(m, "run_suite", lambda work, python: next(it))
    return m


def test_mutation_run_one_judges_against_the_baseline_it_is_given(monkeypatch):
    m = _mutations_script()
    entry = ("m", m.DRAW, "def risk_timeline(", "def risk_timeline (", {"a"})
    monkeypatch.setattr(m, "copy_tree", lambda work: (work / m.DRAW).parent.mkdir(parents=True, exist_ok=True)
                        or (work / m.DRAW).write_text((m.ROOT / m.DRAW).read_text()))
    monkeypatch.setattr(m, "run_suite", lambda work, python: ({"a"}, "1 failed", 1, ""))
    assert m.run_one(entry, sys.executable, {"a"}).startswith("BASELINE-RED")
    assert m.run_one(entry, sys.executable, set()).startswith("PASS")


def test_mutation_main_fails_when_the_baseline_is_already_red(monkeypatch, capsys):
    red = ({"a"}, "1 failed", 1, "")
    m = _script_with_one_mutation(monkeypatch, [red, red])
    assert m.main(["--jobs", "1"]) == 1
    assert "BASELINE-RED" in capsys.readouterr().out


def test_mutation_main_passes_when_only_the_mutation_turns_the_state_red(monkeypatch, capsys):
    m = _script_with_one_mutation(monkeypatch, [(set(), "1 passed", 0, ""), ({"a"}, "1 failed", 1, "")])
    assert m.main(["--jobs", "1"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_mutation_main_fails_when_a_mutation_run_has_no_summary(monkeypatch, capsys):
    m = _script_with_one_mutation(monkeypatch, [(set(), "1 passed", 0, ""), (set(), None, -9, "")])
    assert m.main(["--jobs", "1"]) == 1
    assert "ERROR" in capsys.readouterr().out


@pytest.mark.parametrize("summary", ["1 passed, 1 skipped", "1 passed, 1 error", None])
def test_mutation_baseline_that_did_not_run_the_frames_is_unusable(monkeypatch, summary):
    m = _script_with_one_mutation(monkeypatch, [(set(), summary, 0, "")])
    assert m.baseline(sys.executable) is None
    m = _script_with_one_mutation(monkeypatch, [(set(), summary, 0, "")])
    assert m.main(["--jobs", "1"]) == 2


def test_mutation_baseline_returns_the_failing_ids(monkeypatch):
    m = _script_with_one_mutation(monkeypatch, [({"a"}, "1 failed", 1, "")])
    assert m.baseline(sys.executable) == {"a"}


def _outcome(fn, *args):
    """The pytest outcome `fn` raises (Failed, Skipped), or None. A skip must not pass for a fail, so no pytest.raises."""
    try:
        fn(*args)
    except BaseException as e:  # noqa: BLE001 - pytest outcomes derive from BaseException
        return type(e)
    return None


def _fake_manifest(tmp_path, monkeypatch, freetype=None, **over):
    """Write a manifest whose stack is the runtime's with `over` applied; an override of None drops that key."""
    ref = dict(_stack(), **over)
    if freetype is not None:
        ref["freetype"] = freetype
    ref = {k: v for k, v in ref.items() if v is not None}
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps({"layout": "raqm", "stack": ref, "states": {}}))
    monkeypatch.setattr(sys.modules[__name__], "MANIFEST", m)


@pytest.mark.parametrize("ci", ["true", "1"])
def test_stack_mismatch_fails_under_ci(tmp_path, monkeypatch, ci):
    _fake_manifest(tmp_path, monkeypatch, "9.9.0")
    monkeypatch.setenv("CI", ci)
    assert _outcome(_enforce_stack_from_manifest) is pytest.fail.Exception


def test_stack_mismatch_skips_outside_ci(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, "9.9.0")
    monkeypatch.delenv("CI", raising=False)
    assert _outcome(_enforce_stack_from_manifest) is pytest.skip.Exception


def test_matching_stack_passes(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, _stack()["freetype"])
    monkeypatch.setenv("CI", "true")
    if _stack()["raqm"]:
        _enforce_stack_from_manifest()


@pytest.mark.parametrize("key,value,label", [("machine", "arm64-test", "machine"), ("opencv", "0.0.0", "OpenCV")])
def test_machine_or_opencv_mismatch_skips_outside_ci_and_fails_under_ci(tmp_path, monkeypatch, key, value, label):
    _fake_manifest(tmp_path, monkeypatch, **{key: value})
    monkeypatch.delenv("CI", raising=False)
    with pytest.raises(pytest.skip.Exception) as skipped:
        _enforce_stack_from_manifest()
    assert label in str(skipped.value) and value in str(skipped.value)
    monkeypatch.setenv("CI", "true")
    assert _outcome(_enforce_stack_from_manifest) is pytest.fail.Exception


@pytest.mark.parametrize("key", ["machine", "opencv"])
def test_manifest_without_machine_or_opencv_is_a_mismatch(tmp_path, monkeypatch, key):
    _fake_manifest(tmp_path, monkeypatch, **{key: None})
    monkeypatch.delenv("CI", raising=False)
    assert _outcome(_enforce_stack_from_manifest) is pytest.skip.Exception
    monkeypatch.setenv("CI", "true")
    assert _outcome(_enforce_stack_from_manifest) is pytest.fail.Exception


def test_mismatch_message_names_every_difference(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, machine="arm64-test", opencv="0.0.0")
    monkeypatch.delenv("CI", raising=False)
    with pytest.raises(pytest.skip.Exception) as skipped:
        _enforce_stack_from_manifest()
    msg = str(skipped.value)
    assert "machine" in msg and "arm64-test" in msg and "OpenCV" in msg and "0.0.0" in msg


def test_regen_after_machine_or_opencv_drift_does_not_skip(tmp_path, monkeypatch):
    if not _stack()["raqm"]:
        pytest.skip("RAQM layout unavailable")
    _fake_manifest(tmp_path, monkeypatch, machine="arm64-test", opencv="0.0.0")
    env = {"BADAS3_REGEN_GOLDEN": "1"}
    assert _outcome(_guard, env, len(STATE_NAMES)) is None
    assert _guard(env, len(STATE_NAMES)) is True


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " True "])
def test_regen_runs_only_for_an_explicit_true(value):
    assert _check_regen({"BADAS3_REGEN_GOLDEN": value}, len(STATE_NAMES)) is True


@pytest.mark.parametrize("value", ["0", "false", "False", "", "yes", "on", "tru"])
def test_regen_does_not_run_for_anything_else(value):
    assert _check_regen({"BADAS3_REGEN_GOLDEN": value}, len(STATE_NAMES)) is False
    assert _check_regen({}, len(STATE_NAMES)) is False


@pytest.mark.parametrize("ci", ["true", "1", "yes"])
def test_regen_under_ci_fails(ci):
    assert _outcome(_check_regen, {"BADAS3_REGEN_GOLDEN": "1", "CI": ci}, len(STATE_NAMES)) is pytest.fail.Exception


def test_regen_under_ci_with_a_false_value_does_not_run():
    assert _check_regen({"BADAS3_REGEN_GOLDEN": "0", "CI": "true"}, len(STATE_NAMES)) is False


def test_regen_of_a_subset_fails():
    assert _outcome(_check_regen, {"BADAS3_REGEN_GOLDEN": "1"}, 3) is pytest.fail.Exception


def test_regen_after_stack_drift_does_not_skip(tmp_path, monkeypatch):
    if not _stack()["raqm"]:
        pytest.skip("RAQM layout unavailable")
    _fake_manifest(tmp_path, monkeypatch, "9.9.0")
    env = {"BADAS3_REGEN_GOLDEN": "1"}
    assert _outcome(_guard, env, len(STATE_NAMES)) is None
    assert _guard(env, len(STATE_NAMES)) is True


@pytest.mark.parametrize("drift", [True, False])
def test_regen_without_raqm_is_refused(tmp_path, monkeypatch, drift):
    real = _stack()
    _fake_manifest(tmp_path, monkeypatch, "9.9.0" if drift else real["freetype"])
    monkeypatch.setattr(sys.modules[__name__], "_stack", lambda: dict(real, raqm=False))
    assert _outcome(_guard, {"BADAS3_REGEN_GOLDEN": "1"}, len(STATE_NAMES)) is pytest.fail.Exception


def test_regen_under_ci_with_drift_fails(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, "9.9.0")
    env = {"BADAS3_REGEN_GOLDEN": "1", "CI": "true"}
    assert _outcome(_guard, env, len(STATE_NAMES)) is pytest.fail.Exception


def test_regen_of_a_subset_with_drift_fails(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, "9.9.0")
    assert _outcome(_guard, {"BADAS3_REGEN_GOLDEN": "1"}, 3) is pytest.fail.Exception


def test_guard_without_regen_still_skips_on_drift(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, "9.9.0")
    assert _outcome(_guard, {}, len(STATE_NAMES)) is pytest.skip.Exception
    assert _outcome(_guard, {"CI": "true"}, len(STATE_NAMES)) is pytest.fail.Exception


def test_regen_fixture_after_stack_drift_does_not_skip(tmp_path, monkeypatch, request):
    """The fixture the frame tests take must decide regeneration before it compares the font stack."""
    if not _stack()["raqm"]:
        pytest.skip("RAQM layout unavailable")
    _fake_manifest(tmp_path, monkeypatch, "9.9.0")
    monkeypatch.setenv("BADAS3_REGEN_GOLDEN", "1")
    monkeypatch.delenv("CI", raising=False)
    items = [SimpleNamespace(originalname="test_golden_frame")] * len(STATE_NAMES)
    monkeypatch.setattr(request.session, "items", items)
    assert _outcome(request.getfixturevalue, "_font_stack_guard") is None
    assert request.getfixturevalue("_font_stack_guard") is True
