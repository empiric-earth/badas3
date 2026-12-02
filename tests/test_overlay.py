"""Overlay: pure drawing, geometry / handedness, session round trip, the writer. No model, no GPU."""
import os
import tempfile

import numpy as np
import pytest

from badas3.overlay import (BevGeometry, OverlaySession, OverlayState, OverlayStyle, VideoWriter, fit_geometry,
                            iter_states, render_frame)
from badas3.overlay.offline import blended_futures
from badas3.overlay.video import model_frame_indices


def synthetic_session(seconds=20.0, fps=30.0, kappa=0.02, v=10.0, yaw_rate=0.2):
    """A clip driving a steady LEFT turn at v m/s; futures = the same left curve (mode 0 dominant)."""
    mfps, dt = 8.0, 0.1
    n_src = int(seconds * fps)
    src_idx = model_frame_indices(n_src, fps, mfps)
    N = len(src_idx) - 15
    anchor_t = np.arange(15, 15 + N) / mfps
    K, T = 6, 64
    ctrl = np.zeros((N, K, T, 2), np.float32); ctrl[..., 1] = kappa
    ctrl[:, 1:, :, 1] = np.linspace(-0.05, 0.05, K - 1)[None, :, None]
    logits = np.zeros((N, K), np.float32); logits[:, 0] = 3.0
    n = int(round((anchor_t[-1] - (anchor_t[0] - 1.9)) / dt)) + 1
    tg = anchor_t[0] - 1.9 + np.arange(n) * dt
    vf = np.full(n, v); w = np.full(n, yaw_rate); psi = np.cumsum(w) * dt
    P = np.cumsum(np.stack([vf * np.cos(psi), vf * np.sin(psi)], 1) * dt, 0)
    risk = (0.5 + 0.5 * np.sin(anchor_t / 3)).astype(np.float32)
    return OverlaySession(fps=fps, n_frames=n_src, model_fps=mfps, dt=dt, src_index=src_idx, anchor_t=anchor_t,
                          trajectory_logits=logits, trajectory_controls=ctrl, pose_controls=np.zeros((N, 2, 19), np.float32),
                          speed_head_mps=np.full(N, v, np.float32), speed_mps=np.full(N, v, np.float32), risk_raw=risk, risk=risk,
                          stitch_index=np.arange(0, N, 4), trail_t0=float(tg[0]), trail_positions=P, trail_heading=psi,
                          trail_speed=vf, trail_yaw_rate=w, meta={"model": "synthetic"})


def test_model_frame_indices_cover_the_clip():
    idx = model_frame_indices(600, 30.0, 8.0)
    assert idx[0] == 0 and idx[-1] <= 599 and len(idx) == 160         # floor(599/30*8)+1
    assert np.all(np.diff(idx) >= 0)


def test_session_round_trip():
    s = synthetic_session()
    with tempfile.TemporaryDirectory() as d:
        s.save(f"{d}/s.npz"); s2 = OverlaySession.load(f"{d}/s.npz")
    assert np.allclose(s2.trail_positions, s.trail_positions) and s2.meta == s.meta and s2.fps == s.fps
    assert s2.trail_times.shape == s.trail_positions.shape[:1]


def test_futures_world_probabilities_and_placement():
    s = synthetic_session()
    fut, pr = s.futures_world(ema=0.5)
    assert fut.shape == (len(s.anchor_t), 6, 64, 2) and pr.shape == (len(s.anchor_t), 6)
    assert np.allclose(pr.sum(1), 1.0)
    # every future starts at the trail position of its anchor (first waypoint is one step ahead of it)
    pos, _, _ = s.pose_at(float(s.anchor_t[40]))
    assert np.linalg.norm(fut[40, 0, 0] - pos) < 1.5


def test_left_turn_draws_left_and_ahead():
    """Model frame is forward/LEFT: a left-curving future must land LEFT of the ego marker (smaller pixel x)
    and ahead of it (smaller pixel y); the trail behind must be BELOW the marker."""
    s = synthetic_session()
    style = OverlayStyle()
    fut, pr = s.futures_world()
    geo = fit_geometry(s, style, fut, pr)
    pos, hd, _ = s.pose_at(10.0)
    end = geo.world_to_px(fut[40, 0], pos, hd)[-1]
    assert end[0] < geo.bev_w / 2 and end[1] < geo.ego_y
    trail = geo.world_to_px(s.trail_until(10.0), pos, hd)
    assert trail[-1, 1] == pytest.approx(geo.ego_y, abs=1.0) and trail[0, 1] > geo.ego_y
    # and a RIGHT turn lands right of the marker: the sign is not silently flipped anywhere
    r = synthetic_session(kappa=-0.02, yaw_rate=-0.2)
    fr, prr = r.futures_world(); posr, hdr, _ = r.pose_at(10.0)
    assert geo.world_to_px(fr[40, 0], posr, hdr)[-1, 0] > geo.bev_w / 2


def test_geometry_scale_is_bounded():
    style = OverlayStyle()
    g_near = BevGeometry.fit(style, forward_reach_m=5.0, v_peak_mps=3.0)      # clamps at min reach
    g_far = BevGeometry.fit(style, forward_reach_m=130.0, v_peak_mps=30.0)
    P = style.px
    assert g_near.ppm == pytest.approx(min((g_near.bev_w - P(120)) / style.max_width_m,
                                           (g_near.ego_y - g_near.map_y0 - P(40)) / style.min_reach_m))
    assert g_far.ppm < g_near.ppm and g_near.v_max_kmh == 20 and g_far.v_max_kmh == 160


def test_render_frame_shapes_and_alert():
    s = synthetic_session(); style = OverlayStyle(panel_h=360)
    fut, pr = s.futures_world(); geo = fit_geometry(s, style, fut, pr)
    cam = np.full((180, 320, 3), 90, np.uint8)
    pos, hd, sp = s.pose_at(10.0)
    st = OverlayState(t=10.0, camera_bgr=cam, ready=True, position=pos, heading=hd, speed_mps=sp, risk=0.85,
                      trail=s.trail_until(10.0), futures=fut[40], probs=pr[40], risk_history=s.risk, progress=0.5)
    f = render_frame(st, geo, style)
    assert f.shape == (360, 640, 3) and f.dtype == np.uint8 and f.shape[1] % 2 == 0   # the camera's own frame
    from badas3.overlay.draw import frame_layout
    cam_box, _card, _band = frame_layout(style, geo, f.shape[1], f.shape[0])
    px_y, px_x = cam_box[1] + 2, cam_box[0] + cam_box[2] // 2
    assert tuple(f[px_y, px_x]) == style.risk_high                           # alert rule on the picture for risk >= 0.8
    st.risk = 0.1
    f2 = render_frame(st, geo, style)
    assert tuple(f2[px_y, px_x]) != style.risk_high                          # no rule when calm
    f0 = render_frame(OverlayState(t=0.5, camera_bgr=cam, ready=False, risk_history=s.risk), geo, style)
    assert f0.shape == f.shape


def test_blended_futures_interpolate_between_anchors():
    """During [t_n, t_{n+1}) the display moves from anchor n-1's futures to anchor n's (never ahead of
    the latest update, never a snap): at t_n it shows n-1, halfway it shows the mean, at t_{n+1} it shows n."""
    s = synthetic_session()
    fut, pr = s.futures_world(ema=0.0)
    fa, _ = blended_futures(s, fut, pr, float(s.anchor_t[10]))
    assert np.allclose(fa, fut[9])
    t_mid = 0.5 * (s.anchor_t[10] + s.anchor_t[11])
    fb, pb = blended_futures(s, fut, pr, t_mid)
    assert np.allclose(fb, 0.5 * (fut[9] + fut[10])) and np.allclose(pb, 0.5 * (pr[9] + pr[10]))
    fc, _ = blended_futures(s, fut, pr, float(s.anchor_t[11]) - 1e-6)
    assert np.allclose(fc, fut[10], atol=1e-3)


def test_iter_states_and_writer(tmp_path):
    import cv2
    src = tmp_path / "src.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180))
    for i in range(90):
        w.write(np.full((180, 320, 3), i % 255, np.uint8))
    w.release()
    s = synthetic_session(seconds=3.0)
    style = OverlayStyle(panel_h=240)
    states = list(iter_states(s, str(src), style, out_fps=15))
    assert 40 <= len(states) <= 46                                             # 90 frames stepped by 2
    assert not states[0][0].ready and states[-1][0].ready
    frame = render_frame(states[-1][0], states[-1][1], style)
    out = tmp_path / "out.mp4"
    with VideoWriter(out, frame.shape[1], frame.shape[0], 15.0) as wr:
        for st, geo in states:
            wr.write(render_frame(st, geo, style))
    assert out.exists() and os.path.getsize(out) > 1000


def _band(style, r):
    return style.timeline_low if r < style.caution else style.timeline_mid if r < style.danger else style.timeline_high


def test_timeline_column_under_the_cursor_shows_the_risk_the_gauge_shows():
    """The strip is a time axis: the column under the cursor carries the band of `session.risk_at(t)`,
    the very value the alert rule and the risk instrument draw at that instant. Indexing the strip by
    window number (column x -> window x/W * N) put window n at n/N of the clip instead of at anchor_t[n],
    so the strip ran ahead of the readout by up to the 2 s warm-up and the two disagreed for whole seconds."""
    from badas3.overlay.draw import timeline_box
    s = synthetic_session(seconds=20.0, fps=30.0); style = OverlayStyle(panel_h=540)
    fut, pr = s.futures_world(); geo = fit_geometry(s, style, fut, pr)
    cam = np.full((180, 320, 3), 90, np.uint8)
    T = (s.n_frames - 1) / s.fps
    for t in np.linspace(0.0, T, 97):
        ready = t >= s.anchor_t[0]
        st = OverlayState(t=float(t), camera_bgr=cam, ready=ready, risk=s.risk_at(t) if ready else None,
                          risk_history=s.risk, risk_history_t=s.anchor_t, timeline_end=T, progress=t / T)
        f = render_frame(st, geo, style)
        x0, y0, w, h = timeline_box(style, geo, f.shape[1], f.shape[0])
        cx = int(round(t / T * (w - 1)))
        x = cx + 3 if cx + 3 < w - 1 else cx - 3                 # beside the cursor
        t_col = x / (w - 1) * T
        assert abs(t_col - t) <= 4.0 * T / (w - 1)                # the cursor rounds to a column
        px = tuple(int(v) for v in f[y0 + h // 2, x0 + x])
        if t_col < s.anchor_t[0]:
            assert px == style.timeline_unknown, f"t={t:.2f}: strip coloured before the first window"
        else:
            assert px == _band(style, s.risk_at(t_col)), f"t={t:.2f}: strip {px} vs readout risk {s.risk_at(t_col):.2f}"


def test_iter_states_places_the_timeline_on_the_display_time_axis(tmp_path):
    import cv2
    src = tmp_path / "src.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180))
    for i in range(90):
        w.write(np.full((180, 320, 3), i % 255, np.uint8))
    w.release()
    s = synthetic_session(seconds=3.0)
    st, _ = list(iter_states(s, str(src), OverlayStyle(panel_h=240)))[-1]
    assert np.array_equal(st.risk_history_t, s.anchor_t)
    assert st.timeline_end == pytest.approx(89 / 30.0)
    assert st.progress == pytest.approx(st.t / st.timeline_end)


# ── the brand ──────────────────────────────────────────────────────────────────────────────────────

def test_style_uses_only_the_brand_palette():
    """Every colour role in OverlayStyle resolves to one of the ten palette colours or the two data
    colours (getnexar/ee-design-system tokens). No colour typed from memory."""
    from badas3.overlay import draw
    palette = {draw.OBSIDIAN, draw.BASALT, draw.QUARTZ, draw.LIMESTONE, draw.WEATHERED_SLATE, draw.SEDIMENT,
               draw.ATMOSPHERIC_BLUE, draw.FIRED_EARTH, draw.WARM_SANDSTONE, draw.SUNLIT_GOLD, draw.GREEN, draw.DEEP_BLUE}
    style = OverlayStyle()
    roles = {k: v for k, v in vars(style).items() if isinstance(v, tuple) and len(v) == 3 and all(isinstance(c, int) for c in v)}
    assert roles, "no colour roles found"
    off = {k: v for k, v in roles.items() if v not in palette}
    assert not off, f"colours outside the palette: {off}"


def test_brand_assets_ship_with_the_package():
    """The faces, their licences and the lockup are package data, so a wheel renders the same overlay
    as a checkout, offline."""
    from badas3.overlay import draw
    for name in list(draw._FACES.values()) + ["OFL-Geist.txt", "OFL-SourceSerif4.txt"]:
        assert os.path.exists(os.path.join(draw._BRAND_DIR, name)), name
    assert draw._font("measure", 46).getlength("52") > 0
    rgb, alpha = draw._lockup(150)       # the logo when this checkout has it, the wordmark otherwise
    assert rgb.shape[1] == 150 and alpha.max() == 255


def test_lockup_falls_back_to_a_wordmark_without_the_logo(monkeypatch):
    """The logo is a brand asset the public repo leaves out: the overlay still renders, with a white wordmark of the same width."""
    from badas3.overlay import draw
    monkeypatch.setattr(draw, "_LOCKUP_WHITE", "no-such-logo.png")
    draw._lockup.cache_clear()
    try:
        rgb, alpha = draw._lockup(232)
        assert rgb.shape[1] == 232 and alpha.shape == rgb.shape[:2] and alpha.max() == 255 and (rgb[alpha == 255] == 255).all()
    finally:
        draw._lockup.cache_clear()


def test_alert_is_a_rule_and_a_line_not_a_field():
    """Fired Earth is a sliver: at high risk the top rule is in the band colour and the picture a
    few rows below it is still the camera, not a filled band."""
    s = synthetic_session(); style = OverlayStyle(panel_h=360)
    fut, pr = s.futures_world(); geo = fit_geometry(s, style, fut, pr)
    cam = np.full((180, 320, 3), 90, np.uint8)
    st = OverlayState(t=10.0, camera_bgr=cam, ready=True, risk=0.9, risk_history=s.risk, progress=0.5)
    f = render_frame(st, geo, style)
    from badas3.overlay.draw import frame_layout
    x, y, w, h = frame_layout(style, geo, f.shape[1], f.shape[0])[0]
    assert tuple(f[y + 2, x + w // 2]) == style.risk_high
    assert tuple(f[y + h // 2, x + w // 2]) == (90, 90, 90)                  # mid-picture, untouched


# ── the hazard card (the pause) ─────────────────────────────────────────────────────────────────────

def _hazard_pred():
    return {"description": "Action: brake now\nReasoning: a white car cuts in from the left lane",
            "bboxes": [(64, 64, 192, 192, 0.7)], "probability": 0.83}


def test_hazard_card_draws_the_box_the_card_and_the_equation():
    from badas3.overlay.hazard_card import HazardCard
    from badas3.overlay import draw
    pic = np.full((720, 1280, 3), 90, np.uint8)
    out = HazardCard(OverlayStyle()).draw_hazard_freeze(pic, _hazard_pred())
    assert out.shape == pic.shape and out.mean() < pic.mean()                # dimmed
    assert (out[300:420, 300:420].reshape(-1, 3) == draw.QUARTZ).all(axis=1).any()   # the hairline box
    assert (out[600:700, 100:1180].reshape(-1, 3) == draw.BASALT).all(axis=1).mean() > 0.3    # the card
    assert np.array_equal(pic, np.full((720, 1280, 3), 90, np.uint8))        # the input is untouched


def test_hazard_card_highlights_the_spoken_word_in_fired_earth_only():
    from badas3.overlay.hazard_card import HazardCard
    from badas3.overlay import draw
    pic = np.full((720, 1280, 3), 90, np.uint8)
    silent = HazardCard(OverlayStyle()).draw_hazard_freeze(pic, _hazard_pred())
    spoken = HazardCard(OverlayStyle()).draw_hazard_freeze(pic, _hazard_pred(), active_word_idx=1)
    def orange(img):
        return (np.abs(img[560:710].astype(int) - np.array(draw.FIRED_EARTH)).sum(axis=2) < 60).sum()
    assert orange(silent) == 0 and orange(spoken) > 20


def test_hazard_card_typing_reveals_the_text_gradually():
    from badas3.overlay.hazard_card import HazardCard
    pic = np.full((720, 1280, 3), 90, np.uint8)
    card = HazardCard(OverlayStyle())
    a = card.draw_hazard_freeze(pic, _hazard_pred(), chars_visible=6)
    b = card.draw_hazard_freeze(pic, _hazard_pred(), chars_visible=1000)
    light = lambda img: (img[560:710].max(axis=2) > 200).sum()               # noqa: E731
    assert 0 < light(a) < light(b)


def test_hazard_card_survives_a_window_without_boxes_or_text():
    from badas3.overlay.hazard_card import HazardCard
    pic = np.full((360, 640, 3), 90, np.uint8)
    out = HazardCard(OverlayStyle(panel_h=540)).draw_hazard_freeze(pic, {"probability": 0.5})
    assert out.shape == pic.shape


def test_speedometer_arc_is_the_accent_and_absent_at_rest():
    from badas3.overlay import draw
    style = OverlayStyle()
    def arc_pixels(v):
        img = np.full((200, 200, 3), style.card, np.uint8)
        txt = draw.Text(img)
        draw.draw_speedometer(img, txt, 100, 100, 60, v, 60, 10, style)
        txt.commit()
        return (np.abs(img.astype(int) - np.array(draw.FIRED_EARTH)).sum(axis=2) < 30).sum()
    assert arc_pixels(0) == 0 and arc_pixels(30) > 100 and arc_pixels(60) > arc_pixels(30)


def test_iter_states_evaluates_an_overridden_frame_at_the_given_time(tmp_path):
    """A narrator freezing on a window's anchor frame asks for the window's exact time: the camera frame
    is unchanged, the readouts are the window's own (risk_at(t_anchor), not the frame's interpolation)."""
    import cv2
    src = tmp_path / "src.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for i in range(60):
        w.write(np.full((180, 320, 3), i % 255, np.uint8))
    w.release()
    s = synthetic_session(seconds=6.0, fps=10.0)
    anchor = float(s.anchor_t[10])                                 # 3.125 s; frame 31 is 3.1 s
    frame = int(anchor * 10.0)
    plain = {int(round(st.t * 10)): st for st, _ in iter_states(s, str(src), OverlayStyle(panel_h=540))}
    over = [st for st, _ in iter_states(s, str(src), OverlayStyle(panel_h=540), time_overrides={frame: anchor})
            if abs(st.t - anchor) < 1e-9]
    assert len(over) == 1
    st = over[0]
    assert st.risk == pytest.approx(s.risk_at(anchor)) == pytest.approx(float(s.risk[10]))
    assert st.risk != pytest.approx(plain[frame].risk)              # the frame's own time gave a different value
    assert np.array_equal(st.camera_bgr, plain[frame].camera_bgr)  # same picture
    assert st.progress == pytest.approx(anchor / st.timeline_end)


def test_session_run_accepts_a_runtime_in_place_of_the_forward(tmp_path):
    """A runtime (an engine, or anything callable like the model) replaces the per-window forward while the
    model still supplies the config and the stitcher; with the model itself as the runtime the session is
    the same as the plain path up to autocast."""
    import cv2
    import torch
    from badas3.overlay.session import _run_runtime
    src = tmp_path / "src.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (64, 64))
    for i in range(40):
        w.write(np.full((64, 64, 3), (i * 6) % 255, np.uint8))
    w.release()

    class Runtime:                                       # batch-1 "engine" that answers with the model's own fields
        batch_size = 1
        def __init__(self, fields): self.fields = fields; self.calls = 0
        def __call__(self, video, speed_source=None, speed_mps=None):
            self.calls += 1
            from types import SimpleNamespace
            B = video.shape[0]
            return SimpleNamespace(**{k: (v[:B] if v.shape[0] >= B else v.repeat(B, *([1] * (v.dim() - 1)))) for k, v in self.fields.items()})

    fields = {"trajectory_logits": torch.zeros(1, 6), "trajectory_controls": torch.zeros(1, 6, 64, 2), "pose_controls": torch.zeros(1, 2, 19),
              "speed_head_mps": torch.full((1,), 3.0), "speed_mps": torch.full((1,), 3.0), "risk_prob": torch.full((1,), 0.2), "pooled_tokens": torch.zeros(1, 8, 4)}
    rt = Runtime(fields)
    out = _run_runtime(rt, torch.zeros(5, 3, 16, 8, 8), {"speed_source": "head"})
    assert rt.calls == 5 and out.risk_prob.shape == (5,) and out.pooled_tokens.shape == (5, 8, 4)
    out = _run_runtime(rt, torch.zeros(2, 3, 16, 8, 8), {"speed_source": "sensor", "speed_mps": torch.tensor([1.0, 2.0])})
    assert out.speed_mps.shape == (2,)


def _focus_fixture():
    s = synthetic_session(); fut, pr = s.futures_world()
    cam = np.full((180, 320, 3), 90, np.uint8)
    pos, hd, sp = s.pose_at(10.0)
    st = OverlayState(t=10.0, camera_bgr=cam, ready=True, position=pos, heading=hd, speed_mps=sp, risk=0.85,
                      trail=s.trail_until(10.0), futures=fut[40], probs=pr[40], risk_history=s.risk, progress=0.5)
    return s, fut, pr, st


def test_focus_is_an_allowlist():
    from badas3.overlay import FOCUS_MODES
    assert FOCUS_MODES == ("all", "risk", "trajectory", "ego_pose", "speed")
    with pytest.raises(ValueError):
        OverlayStyle(focus="heatmap")


def test_focused_frames_keep_the_shape_and_differ_from_each_other_and_from_all():
    """One output per frame: the four focused compositions are each their own picture, none is the
    combined one, and every one keeps the frame size so a gallery can tile them."""
    s, fut, pr, st = _focus_fixture()
    frames = {}
    for focus in ("all", "risk", "trajectory", "ego_pose", "speed"):
        style = OverlayStyle(panel_h=360, focus=focus)
        geo = fit_geometry(s, style, fut, pr)
        frames[focus] = render_frame(st, geo, style)
        assert frames[focus].shape == (360, 640, 3)
    keys = list(frames)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            assert np.abs(frames[a].astype(int) - frames[b].astype(int)).sum() > 0, (a, b)


def test_focus_hides_the_other_outputs():
    """The trace draws only what the focus is about. Colour counts are compared between focuses because
    the palette is shared (the car's windshield is the trail colour, the hung statistics the forecast's):
    the trajectory frame carries far less trail colour than the ego-pose frame, and the ego-pose frame far
    less forecast colour than the trajectory frame; risk and speed draw no trace at all."""
    s, fut, pr, st = _focus_fixture()
    from badas3.overlay.draw import frame_layout
    base = OverlayStyle(panel_h=360)

    def count(color, focus):
        style = OverlayStyle(panel_h=360, focus=focus)
        g = fit_geometry(s, style, fut, pr)
        f = render_frame(st, g, style)
        _cam, (x, y, w, h), _row = frame_layout(style, g, f.shape[1], f.shape[0])
        region = f[y:y + h, x:x + w].reshape(-1, 3)
        return int((np.abs(region.astype(int) - np.array(color)).sum(1) < 30).sum())

    assert count(base.trail, "trajectory") < 0.25 * count(base.trail, "ego_pose")
    assert count(base.forecast, "ego_pose") < 0.25 * count(base.forecast, "trajectory")
    for focus in ("risk", "speed"):
        assert not OverlayStyle(focus=focus).shows_trace
    assert OverlayStyle(focus="ego_pose").shows_trail and not OverlayStyle(focus="ego_pose").shows_futures
    assert OverlayStyle(focus="trajectory").shows_futures and not OverlayStyle(focus="trajectory").shows_trail


def test_focus_caption_names_the_output():
    s, fut, pr, st = _focus_fixture()
    assert OverlayStyle(focus="risk").caption == "[ BADAS 3.0 · COLLISION RISK ]"
    assert OverlayStyle(focus="trajectory").caption == "[ BADAS 3.0 · FUTURE TRAJECTORY ]"
    assert OverlayStyle(focus="ego_pose").caption == "[ BADAS 3.0 · EGO POSE ]"
    assert OverlayStyle(focus="speed").caption == "[ BADAS 3.0 · SPEED ]"
    assert OverlayStyle().caption == "[ BADAS 3.0 ]"
