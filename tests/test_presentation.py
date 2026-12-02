"""Lens-matched presentation (badas3.presentation): the rule, the shipped camera
constants, and that it is off by default. The profile built on it: tests/test_profile.py."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from badas3 import presentation as P
from badas3.profile import SourceProfile
from badas3.eval.datasets import base
from badas3.eval.formats import squash


def test_factors_narrow_lens_pads_to_the_target():
    assert P.factors(1.0789, 1.6183) == (1.798, 1.517)            # Waymo FRONT 1920x1280
    assert P.factors(0.7915, 1.4071) == (1.319, 1.319)            # nuScenes CAM_FRONT, already 16:9: same factor both ways
    sx, sy = P.factors(1.1467, 0.8679)                            # AV2 portrait: bars at the sides, crop top and bottom
    assert (sx, sy) == (1.911, 0.814) and sy < 1 < sx


def test_factors_inside_the_training_range_change_nothing():
    assert P.factors(0.60, 0.60 * 16 / 9) == (1.0, 1.0)           # Nexar
    assert P.factors(0.482, 0.482 * 16 / 9) == (1.0, 1.0)         # PhysicalAI front wide
    sx, sy = P.factors(0.58, 1.92)                                # KITTI 1242x375: width kept, padded to 16:9
    assert sx == 1.0 and sy == pytest.approx(1242 / (16 / 9) / 375, abs=0.01)


def test_a_wider_lens_keeps_its_width_and_a_foreign_target_is_rejected():
    assert P.factors(0.30, 0.30 * 16 / 9) == (1.0, 1.0)           # wider than any training camera: no change (P4)
    assert P.resolve({"fx_over_w": 0.30, "fy_over_h": 0.40})["rule"] == "wider"
    with pytest.raises(ValueError):
        P.factors(1.0, 1.0, target=0.70)                          # a target outside the training range


def test_canvas_pads_black_and_crops_centre():
    f = np.full((1280, 1920, 3), 200, np.uint8)
    c = P.canvas(f, 1.798, 1.517)
    assert c.shape == (1942, 3452, 3)
    top, left = (1942 - 1280) // 2, (3452 - 1920) // 2
    assert (c[top:top + 1280, left:left + 1920] == 200).all() and c[:top].max() == 0 and c[:, :left].max() == 0
    assert abs(c.shape[1] / c.shape[0] - 16 / 9) < 0.01
    p = np.arange(2048, dtype=np.uint8)[:, None, None].repeat(1550, 1).repeat(3, 2)   # portrait, row index as value
    c = P.canvas(p, 1.911, 0.814)
    assert c.shape == (1667, 2962, 3)
    y = (2048 - 1667) // 2
    assert (c[:, 2962 // 2, 0] == p[y:y + 1667, 0, 0]).all()         # the centre rows survive, uncut
    assert P.canvas(f, 1.0, 1.0) is f


def test_shipped_constants_give_the_documented_presentations():
    for_set = lambda s, target=0.60: SourceProfile.for_set(s, target).presenter()
    got = {s: (p.sx, p.sy) for s in ("waymo", "nuscenes", "av2-sensor", "av2-tbv") for p in [for_set(s)]}
    assert got == {"waymo": (1.798, 1.517), "nuscenes": (1.319, 1.319), "av2-sensor": (1.911, 0.814), "av2-tbv": (1.812, 0.771)}
    assert for_set("waymo-long").sx == 1.798 and for_set("av2-long").sy == 0.814
    assert for_set("waymo", None) is None
    with pytest.raises(KeyError):
        for_set("nexar_3d_recon")


def test_off_by_default():
    assert inspect.signature(base.WindowAdapter.prepare).parameters["profile"].default is None
    assert base.SetReader.presentation is None
    f = np.random.default_rng(0).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    assert P.present(f, None) is f
    assert np.array_equal(squash(P.present(f, None)), squash(f))


def test_readers_apply_the_presentation():
    import cv2
    from badas3.eval.datasets import av2, waymo
    f = np.random.default_rng(1).integers(0, 255, (128, 192, 3), dtype=np.uint8)
    jpg = cv2.imencode(".jpg", f)[1].tobytes()
    dec = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    p = P.Presentation(1.798, 1.517, 0.60)
    assert np.array_equal(waymo.decode_squish(jpg), squash(dec))
    assert np.array_equal(waymo.decode_squish(jpg, p), squash(p.apply(dec)))
    assert np.array_equal(av2.decode_frame(jpg, "stretch_full"), squash(dec))
    assert np.array_equal(av2.decode_frame(jpg, "stretch_full", p), squash(p.apply(dec)))
    assert not np.array_equal(waymo.decode_squish(jpg, p), waymo.decode_squish(jpg))


def test_sequence_windows_are_presented_frame_by_frame():
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from badas3.eval.tasks.ego_pose import _present_window
    p = SourceProfile.for_set("waymo-long", 0.60).presenter()
    frames = [np.full((128, 192, 3), i, np.uint8) for i in range(3)]
    w = _present_window(SimpleNamespace(frames=list(frames), key="k"), p)
    assert [f.shape for f in w.frames] == [p.apply(frames[0]).shape] * 3
    assert all(np.array_equal(a, p.apply(b)) for a, b in zip(w.frames, frames))


def test_the_run_option_presents_sequence_sets_only():
    """`run --lens-match` is for the native-resolution sequence sets (ego_pose_long). The window sets are lens-matched by
    `prepare`; applying it again to their 256x256 clips would pad them twice."""
    pytest.importorskip("torch")
    from badas3.eval.tasks import ego_pose
    assert "_present_window" in inspect.getsource(ego_pose.run_ego_pose_long)
    assert "_present_window" not in inspect.getsource(ego_pose.run_ego_pose_2s)


# ============================================================================ the two-sided replicate pad (R1)
def test_pad_to_aspect_both_directions():
    from badas3.eval.tasks.ego_pose import pad_to_training_aspect
    rng = np.random.default_rng(0)
    wide = rng.integers(0, 255, (376, 1241, 3), dtype=np.uint8)                 # KITTI 3.3:1: top / bottom
    assert P.pad_amounts(376, 1241) == (161, 161, 0, 0)
    assert np.array_equal(P.pad_to_aspect(wide), pad_to_training_aspect(wide))  # the full-drive rows' pad, exactly
    tall = rng.integers(0, 255, (1280, 1920, 3), dtype=np.uint8)                # Waymo 3:2: left / right
    t, b, l, r = P.pad_amounts(1280, 1920)
    assert (t, b) == (0, 0) and l + r == round(1280 * 16 / 9) - 1920 and abs(l - r) <= 1
    out = P.pad_to_aspect(tall)
    assert out.shape == (1280, 1920 + l + r, 3) and np.array_equal(out[:, l:l + 1920], tall)
    assert np.array_equal(out[:, 0], tall[:, 0]) and np.array_equal(out[:, -1], tall[:, -1])   # replicate, not black
    portrait = rng.integers(0, 255, (2048, 1550, 3), dtype=np.uint8)
    assert P.pad_to_aspect(portrait).shape[1] / 2048 == pytest.approx(16 / 9, abs=1e-3)
    hd = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    assert P.pad_to_aspect(hd) is hd                                            # 16:9: unchanged


def test_pad_to_aspect_torch_matches_numpy():
    import torch
    rng = np.random.default_rng(1)
    for shape in ((376, 1241, 3), (1280, 1920, 3)):
        f = rng.integers(0, 255, shape, dtype=np.uint8)
        t = P.pad_to_aspect(torch.from_numpy(f).permute(2, 0, 1))                # a GPU-decoded (C, H, W) frame
        assert t.dtype == torch.uint8 and np.array_equal(t.permute(1, 2, 0).numpy(), P.pad_to_aspect(f))



def test_joint_policy_plans():
    """The joint presentation policy (docs/SCHEMA.md `presentation`): one camera in, one transform out."""
    pai = P.CameraMeta(1920, 1080, 120.0, 67.5, "ftheta")
    av2 = P.CameraMeta.from_intrinsics(1550, 2048, 1773.0)
    kitti = P.CameraMeta.from_intrinsics(1241, 376, 718.856)
    waymo = P.CameraMeta(1920, 1280, 50.4, 34.84)
    plans = {n: P.plan_presentation(c) for n, c in (("pai", pai), ("av2", av2), ("kitti", kitti), ("waymo", waymo))}
    assert plans["pai"].identity and plans["pai"].rule == "identity"
    assert plans["waymo"].identity and abs(plans["waymo"].anisotropy - 1.229) < 0.01      # inside [0.75, 1.67]: squash
    assert plans["kitti"].identity and plans["kitti"].rule == "wide-keep"                # wide: its benchmark presentation
    p = plans["av2"]
    assert p.rule == "R1'-bounded" and p.pad[:2] == (0, 0) and abs(p.pad[2] - p.pad[3]) <= 1
    assert abs(p.anisotropy - 2.26) < 0.01 and abs(p.anisotropy_after - 1.67) < 0.01
    assert abs(1550 / (1550 + p.pad[2] + p.pad[3]) - 0.74) < 0.01                       # content 74 % of the width
    portrait = P.plan_presentation(P.CameraMeta(1080, 1920))                             # no FOV: the pixel aspect
    assert portrait.rule == "R1'-bounded" and abs(portrait.anisotropy_after - 1.67) < 0.01
    assert P.plan_presentation(P.CameraMeta(1280, 720)).identity


def test_joint_policy_applies_to_numpy_and_torch():
    import torch
    plan = P.plan_presentation(P.CameraMeta(108, 192))
    f = np.random.default_rng(0).integers(0, 255, (192, 108, 3), dtype=np.uint8)
    out = plan.apply(f)
    t, b, l, r = plan.pad
    assert out.shape == (192, 108 + l + r, 3) and np.array_equal(out[:, l:l + 108], f) and np.array_equal(out[:, 0], f[:, 0])
    tt = plan.apply(torch.from_numpy(f).permute(2, 0, 1))
    assert np.array_equal(tt.permute(1, 2, 0).numpy(), out)
