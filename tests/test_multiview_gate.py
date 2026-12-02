"""The risk gate (every camera) and multi-view (cameras wider than 120 deg), badas3.multiview / release spec risk_gate,
wide_camera. CPU. The equality with the reference implementation on its stored NCAP outputs (12892 / 12892 windows on
the four rows) is checked on the research VM (the stored dump is not shipped)."""
import copy

import numpy as np
import pytest
import torch

from badas3 import BADAS3Model, BADAS31Model, BADAS3Output
from badas3.modeling_badas3 import integrate_forward
from badas3.multiview import GATE_BONUS, apply_risk_gate, fuse_views, risk_gate
from badas3.presentation import CameraMeta, multiview_columns
from badas3.release import RiskGateSpec, WideCameraSpec
from test_badas31 import S, tiny_config


def test_view_columns():
    assert multiview_columns(CameraMeta(256, 256, 150.0, 46.7, "cylindrical")) == [(0, 205), (25, 230), (51, 256)]
    assert multiview_columns(CameraMeta(1920, 1080, 120.0, 67.5, "ftheta")) is None          # at the reference: one view
    assert multiview_columns(CameraMeta(1280, 720, 100.0, 60.0)) is None
    # the horizontal FOV alone decides (a camera given without its vertical FOV is still split)
    assert multiview_columns(CameraMeta(256, 256, 150.0, projection="cylindrical")) == [(0, 205), (25, 230), (51, 256)]
    assert multiview_columns(CameraMeta(1920, 1080)) is None
    assert multiview_columns(CameraMeta(1280, 720)) is None                                     # no FOV: one view
    import math
    cols = multiview_columns(CameraMeta(2000, 800, 160.0, 60.0, "pinhole"))                   # pinhole: the tan law
    w = round(2000 * math.tan(math.radians(60)) / math.tan(math.radians(80)))
    assert cols == [(0, w), ((2000 - w) // 2, (2000 - w) // 2 + w), (2000 - w, 2000)]


def _views(seed=0, B=3, K=6, T=64):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)                  # noqa: E731
    return BADAS3Output(trajectory_logits=r(B, K), trajectory_base_logits=r(B, K), trajectory_controls=r(B, K, T, 2) * 0.3,
                        trajectory_xy=r(B, K, T, 2), speed_mps=torch.rand(B, generator=g) * 15, risk_logit=r(B) * 2,
                        pooled_tokens=r(B, 4, 8), pose_controls=r(B, 2, 19), pose_xy=r(B, 20, 2), speed_head_mps=r(B))


def _reference_pick(f, thr=0.75, t_brake=3.0, dt=0.1):
    """The reference's gate (mvgate_ref.mvgate) on an output whose risk logit carries the offset."""
    B, K, T, _ = f.trajectory_controls.shape
    v = f.speed_mps.float().reshape(-1, 1).expand(B, K).reshape(-1)
    xy = integrate_forward(f.trajectory_controls.float().reshape(B * K, T, 2), v, dt).view(B, K, T, 2)
    d = xy[:, :, int(round(t_brake / dt)) - 1].norm(dim=-1)
    fired = torch.sigmoid(f.risk_logit.float().reshape(-1)) > thr
    return torch.where(fired, d.argmin(-1), f.trajectory_logits.float().argmax(-1)), fired


def test_fusion_mean_max_centre():
    v = _views()
    f = fuse_views(v)
    assert torch.allclose(f.trajectory_logits[0], v.trajectory_logits.mean(0)) and torch.allclose(f.trajectory_base_logits[0], v.trajectory_base_logits.mean(0))
    assert f.risk_logit[0] == v.risk_logit.max() and torch.equal(f.trajectory_xy[0], v.trajectory_xy[1])
    assert torch.equal(f.trajectory_controls[0], v.trajectory_controls[1]) and torch.equal(f.speed_mps[0], v.speed_mps[1])


@pytest.mark.parametrize("seed", range(6))
def test_gate_matches_the_reference(seed):
    for out in (_views(seed, B=5), fuse_views(_views(seed))):
        ref, fired_ref = _reference_pick(out)
        base = out.trajectory_base_logits.clone()
        g = apply_risk_gate(copy.copy(out), {"threshold": 0.75, "t_brake_s": 3.0}, 0.1)
        assert torch.equal(g.trajectory_logits.argmax(-1), ref) and torch.equal(g.risk_gate_fired, fired_ref)
        assert torch.equal(g.trajectory_base_logits, base)                                   # the base pick is not gated


def test_gate_fires_only_above_the_threshold():
    v = _views(1, B=2)
    v["risk_logit"] = torch.tensor([10.0, -10.0])
    logits, fired = risk_gate(v.trajectory_logits, v.trajectory_controls, v.speed_mps, v.risk_logit)
    assert fired.tolist() == [True, False]
    assert torch.equal(logits[1], v.trajectory_logits[1].float())
    assert (logits[0] - v.trajectory_logits[0]).max() == GATE_BONUS


@pytest.fixture(scope="module")
def gated_model():
    torch.manual_seed(0)
    m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).eval()
    m.release.risk.logit_offset = 0.214
    m.release.risk_gate = RiskGateSpec()
    m.release.wide_camera = WideCameraSpec()
    return m


def _frames(n, w=96, h=64, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)]


def test_gate_on_a_camera_at_most_120_deg(gated_model):
    """A <= 120 deg camera: one view (byte-identical to giving no camera), and the gate acts on every tick."""
    from badas3.streaming import StreamingSession
    m = gated_model
    a = StreamingSession(m, m.config, device="cpu", camera=CameraMeta(96, 64, 100.0, 66.0))
    b = StreamingSession(m, m.config, device="cpu")
    assert a.views is None and a.streamer.B == 1
    ungated = copy.deepcopy(m)
    ungated.release.risk_gate = None
    c = StreamingSession(ungated, ungated.config, device="cpu")
    with torch.no_grad():
        for i, f in enumerate(_frames(24)):
            sa, sb, sc = a.push_frame(f, i / 8), b.push_frame(f, i / 8), c.push_frame(f, i / 8)
            if sa is None:
                continue
            for k in ("trajectory_logits", "risk_logit", "trajectory_xy", "pose_xy"):
                assert torch.equal(sa.output[k], sb.output[k]), k
            ref, fired = _reference_pick(sc.output)
            assert torch.equal(sa.output.trajectory_logits.argmax(-1), ref)
            assert torch.equal(sa.output.risk_gate_fired, fired)
            assert torch.equal(sa.output.trajectory_base_logits, sc.output.trajectory_base_logits)


def test_multiview_and_gate_on_a_150_deg_camera(gated_model):
    """A 150 deg camera: three crops streamed as batch 3, fused, then gated; equal to the three views run separately."""
    from badas3.streaming import StreamingSession
    m = gated_model
    cam = CameraMeta(96, 64, 150.0, 60.0, "cylindrical")
    cols = multiview_columns(cam)
    s = StreamingSession(m, m.config, device="cpu", camera=cam)
    assert s.views == cols and s.streamer.B == 3
    singles = [StreamingSession(m, m.config, device="cpu") for _ in cols]
    ungated = copy.deepcopy(m)
    ungated.release.risk_gate = None
    for x in singles:
        x.runtime = ungated
        x.streamer.m = ungated
    got = 0
    with torch.no_grad():
        for i, f in enumerate(_frames(24, w=96)):
            st = s.push_frame(f, i / 8)
            outs = [x.push_frame(np.ascontiguousarray(f[:, c0:c1]), i / 8) for x, (c0, c1) in zip(singles, cols)]
            if st is None:
                continue
            got += 1
            stacked = BADAS3Output(**{k: torch.cat([o.output[k] for o in outs]) for k in outs[0].output.keys()})
            ref = apply_risk_gate(fuse_views(stacked), {"threshold": 0.75, "t_brake_s": 3.0}, 0.1)
            for k in ("trajectory_logits", "trajectory_base_logits", "risk_logit", "trajectory_xy", "speed_mps"):
                assert torch.allclose(st.output[k], ref[k], atol=1e-5), k
    assert got == 9                                       # the 8 Hz default: both instances, every frame from the 16th
