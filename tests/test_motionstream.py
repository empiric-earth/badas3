"""MotionStream (badas3/motionstream.py) on random weights, CPU, fp32: the deployed tick (K/V cache, GRU state) equals the
batched forward, the read-out equals the batched online paths, checkpoints round-trip, the per-camera output
calibration selects as the protocol says, and LongEgoPose ticks every second BADAS-3.1 output."""
import copy

import numpy as np
import pytest
import torch

from badas3.modeling_badas3 import integrate_backward
from badas3.motionstream import (INPUTS, LongEgoPose, MotionStream, OutputCalibration, chain_increment,
                                 compose_increments, fit_output_calibration, model_speed, online_paths, record_tick,
                                 tick_features)

SMALL = {"d": 32, "layers": 2, "heads": 4, "W": 12, "gru_hid": 24, "gru_layers": 2, "feat_dim": 96}


def stream_inputs(T, feat_dim=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)                 # noqa: E731
    return {"feat": r(1, T, 8, feat_dim).half(), "pose_feat": r(1, T, 256).half(), "speed_feat": r(1, T, 256).half(),
            "pose_controls": r(1, T, 2, 19) * 0.01, "speed_raw": r(1, T), "cinc": r(1, T, 3) * 0.1}


def perturbed(cfg, seed=1):
    torch.manual_seed(seed)
    m = MotionStream(cfg).eval()
    with torch.no_grad():                                       # the zero / tiny inits would hide the residual paths
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m


@pytest.mark.parametrize("ctx", ["hybrid", "attn", "gru"])
def test_deploy_equals_forward(ctx):
    m = perturbed({**SMALL, "ctx": ctx})
    T = 30                                                      # longer than W: the attention window slides
    x = stream_inputs(T)
    with torch.no_grad():
        full = m(x)
        st = m.init_state(1)
        for i in range(T):
            R, c = m.step({k: v[:, i] for k, v in x.items()}, st)
            assert torch.allclose(R, full["R"][:, i], atol=2e-5), (ctx, i)
            assert torch.allclose(c, full["corr"][:, i], atol=2e-5), (ctx, i)
        P = online_paths(full["R"], full["corr"], 10)
        assert torch.allclose(MotionStream.read_out(st, 10)[0], P[0, -1], atol=1e-4)
        whole = MotionStream.read_out(st)                       # every tick since the start
        assert whole.shape == (1, T + 1, 3)
        assert torch.allclose(whole[:, :11], MotionStream.read_out(st, 10), atol=1e-6)   # longer horizon = same prefix


def test_bounded_corrections():
    m = MotionStream(SMALL)
    c = m.correction(torch.tensor([[100.0, 100.0], [-100.0, -100.0]]))
    assert torch.allclose(c.abs(), torch.tensor([[0.15, 0.02], [0.15, 0.02]]), atol=1e-6)


def test_read_out_geometry():
    """Straight driving at 10 m/s with no correction: the past path is a straight line behind the car."""
    m = MotionStream(SMALL)
    st = m.init_state(1)
    for _ in range(6):
        record_tick(st, torch.tensor([[-5.0, 0.0, 0.0]]), torch.zeros(1, 2))   # pose 0.5 s ago in the current frame
    P = MotionStream.read_out(st, 4)[0]
    assert torch.allclose(P[:, 0], torch.tensor([0.0, -5.0, -10.0, -15.0, -20.0])) and torch.allclose(P[:, 1:], torch.zeros(5, 2))
    st.history.buf[st.ticks - 1, :, 3:5] = torch.tensor([[float(np.log(2.0)), 0.0]])   # the newest tick's correction
    assert torch.allclose(MotionStream.read_out(st, 2, corr_mode="retro")[0, 2, 0], torch.tensor(-20.0))   # every increment
    assert torch.allclose(MotionStream.read_out(st, 2)[0, 2, 0], torch.tensor(-15.0))     # commit: the newest one only
    v = model_speed(torch.stack(st.R, 1), torch.stack(st.corr, 1))
    assert torch.allclose(v[0, :-1], torch.full((5,), 10.0))


def test_compose_increments_turns():
    inc = torch.tensor([[[1.0, 0.0, np.pi / 2], [1.0, 0.0, np.pi / 2]]])
    P = compose_increments(inc)[0]
    assert torch.allclose(P[-1], torch.tensor([1.0, 1.0, np.pi]), atol=1e-6)


def test_chain_increment_matches_the_pose_decode():
    g = torch.Generator().manual_seed(3)
    pc = torch.randn(4, 2, 19, generator=g) * torch.tensor([0.5, 0.01])[None, :, None]
    v = torch.rand(4, generator=g) * 15
    xy, _ = integrate_backward(pc[:, 0], pc[:, 1], v, 0.1)                      # (4, 20, 2), row 19 = now
    ci = chain_increment(pc.numpy(), v.numpy())
    assert np.allclose(ci[:, :2], xy[:, 14].numpy(), atol=1e-4)                  # the pose 0.5 s back


def test_save_load_round_trip(tmp_path):
    m = perturbed(SMALL)
    m.save_pretrained(tmp_path / "ms")
    m2 = MotionStream.from_pretrained(str(tmp_path / "ms"))
    assert m2.config == m.config
    sd, sd2 = m.state_dict(), m2.state_dict()
    assert set(sd) == set(sd2) and all(torch.equal(sd[k], sd2[k]) for k in sd)
    torch.save({"model": m.state_dict(), "args": {"steps": 1}}, tmp_path / "ck.pt")      # a training checkpoint
    m3 = MotionStream.from_checkpoint(str(tmp_path / "ck.pt"), SMALL)
    assert all(torch.equal(sd[k], m3.state_dict()[k]) for k in sd)


def test_shipped_configuration_builds():
    m = MotionStream()
    n = sum(p.numel() for p in m.parameters())
    assert 8.0e6 < n < 9.5e6                                     # 8.7 M parameters
    assert m.ctx == "hybrid" and m.scale_mode == "bounded" and m.W == 120
    with pytest.raises(ValueError, match="step"):
        MotionStream({"mode": "full", "L": 8})


# ============================================================================ per-camera output calibration
def _clips(scale, n=5, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        u = rng.uniform(3, 20, 40)
        out.append((u, scale * u * (1 + 0.01 * rng.standard_normal(40))))
    return out


def test_calibration_selects_identity_on_a_calibrated_camera():
    cal = fit_output_calibration(_clips(1.0))
    assert cal.kind in ("identity", "scalar") and abs(float(cal.f(np.array([10.0]))[0]) / 10.0 - 1.0) < 0.02


def test_calibration_fixes_a_slow_camera():
    cal = fit_output_calibration(_clips(1.55))
    assert cal.kind in ("scalar", "linear")
    assert abs(float(cal.ratio(torch.tensor([10.0]))[0]) - 1.55) < 0.03
    assert OutputCalibration.from_dict(cal.to_dict()).kind == cal.kind
    one = fit_output_calibration(_clips(1.3, n=1))
    assert one.kind == "scalar" and abs(one.params["c"] - 1.3) < 0.02


def test_calibration_applies_at_read_out():
    m = perturbed(SMALL)
    x = stream_inputs(8)
    cal = OutputCalibration("scalar", {"c": 2.0})
    with torch.no_grad():
        a, b = m.init_state(1), m.init_state(1)
        for i in range(8):
            m.step({k: v[:, i] for k, v in x.items()}, a)
            m.step({k: v[:, i] for k, v in x.items()}, b, cal)
    Pa, Pb = MotionStream.read_out(a, 6), MotionStream.read_out(b, 6)
    assert torch.allclose(Pb[..., :2], 2.0 * Pa[..., :2], atol=1e-5) and torch.allclose(Pb[..., 2], Pa[..., 2])


# ============================================================================ on a BADAS-3.1 stream
def test_long_ego_pose_on_a_badas31_stream():
    from test_badas31 import tiny_config
    from badas3 import BADAS3Model, BADAS31Model
    torch.manual_seed(0)
    m31 = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).eval()
    ms = perturbed(SMALL)
    ego = LongEgoPose(ms, m31)
    s = m31.streamer()
    x = torch.randn(1, 3, 40, 64, 64)
    assert ego.past_path() is None
    with torch.no_grad():
        s.start(x[:, :, :16])
        assert ego.push(s.tokens, 1.875)
        feats = [tick_features(m31, s.tokens)]
        for t in range(8, 20):
            s.step(x[:, :, 2 * t:2 * t + 2])
            if ego.push(s.tokens):
                feats.append(tick_features(m31, s.tokens))
    assert ego.state.ticks == 7 == len(feats)                   # outputs 0, 2, ..., 12 of 13
    assert ego.past_path(1.0).shape == (3, 3) and ego.past_path().shape == (8, 3)
    f = feats[0]
    assert f["feat"].shape == (1, 8, 96) and f["feat"].dtype == torch.float16 and f["cinc"].shape == (1, 3)
    assert set(f) == set(INPUTS)
    with torch.no_grad():                                       # the online path equals the batched one
        x_all = {k: torch.stack([fe[k] for fe in feats], 1) for k in INPUTS}
        full = ms(x_all)
    assert torch.allclose(torch.from_numpy(ego.past_path()), online_paths(full["R"], full["corr"], 7)[0, -1], atol=1e-4)


# ============================================================================ trunk-agnostic: an edge-sized trunk
EDGE = {"d": 32, "layers": 2, "heads": 4, "W": 12, "gru_hid": 24, "gru_layers": 2,
        "feat_dim": 384, "n_vec": 5, "vec_dim": 16, "aux_dim": 96, "ctrl_dim": 2 * 9 + 5}


def edge_ticks(T, seed=0, with_cinc=True):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)                 # noqa: E731
    x = {"feat": r(1, T, 5, 384), "aux": r(1, T, 96), "pose_controls": r(1, T, 2, 9) * 0.01, "speed_raw": r(1, T) * 0.3 + 2}
    if with_cinc:
        x["cinc"] = r(1, T, 3) * 0.1
    return x


def test_edge_sized_motionstream_runs_without_a_badas31_model():
    """feat_dim 384 (a ViT-S trunk), 5 vec rows, a 96-wide aux row, 9 pose steps: step == forward, LongEgoPose on the
    per-tick feature dict alone (no model), past_path, and the output calibration."""
    m = perturbed(EDGE)
    assert m.tick.ctrl[0].in_features == 23 and m.tick.vec_norm.normalized_shape == (384,)
    T = 16
    x = edge_ticks(T)
    with torch.no_grad():
        full = m(x)
        st = m.init_state(1)
        for i in range(T):
            R, c = m.step({k: v[:, i] for k, v in x.items()}, st)
            assert torch.allclose(R, full["R"][:, i], atol=2e-5) and torch.allclose(c, full["corr"][:, i], atol=2e-5)
    cal = OutputCalibration("scalar", {"c": 1.5})
    ego, ego_cal = LongEgoPose(m), LongEgoPose(m, calibration=cal)
    assert ego.past_path() is None
    for i in range(2 * T):                                      # every trunk output; every second one is a tick
        f = {k: v[:, i // 2] for k, v in x.items()}
        assert ego.push_features(f) == (i % 2 == 0)
        ego_cal.push_features(f)
    assert ego.state.ticks == T
    P = ego.past_path(3.0)
    assert P.shape == (7, 3) and np.allclose(P[0], 0.0)
    with torch.no_grad():
        ref = online_paths(full["R"], full["corr"], 6)[0, -1].numpy()
    assert np.allclose(P, ref, atol=1e-4)
    assert np.allclose(ego_cal.past_path(3.0)[:, :2], 1.5 * P[:, :2], atol=1e-4)
    fit = fit_output_calibration(_clips(1.2))
    assert abs(float(fit.ratio(torch.tensor([8.0]))[0]) - 1.2) < 0.03
    with pytest.raises(ValueError, match="push_features"):
        ego.push(torch.zeros(1, 10, 384))


def test_cinc_is_derived_when_not_given():
    m = perturbed(EDGE)
    x = edge_ticks(6, with_cinc=False)
    ins = m.tick_inputs(x)
    pc, sr = x["pose_controls"], x["speed_raw"]
    v = np.maximum(np.exp(sr.double().numpy()) - 0.1, 0.0)
    ref = chain_increment(pc.reshape(-1, 2, 9).numpy(), v.reshape(-1))
    assert torch.allclose(ins[-1].reshape(-1, 3), torch.from_numpy(ref))
    with torch.no_grad():
        assert torch.isfinite(m(x)["R"]).all()


def test_widths_are_checked_against_the_config():
    m = MotionStream(EDGE)
    x = edge_ticks(3)
    x["aux"] = torch.zeros(1, 3, 512)
    with pytest.raises(ValueError, match="aux"):
        m(x)
    y = edge_ticks(3)
    y["pose_controls"] = torch.zeros(1, 3, 2, 19)
    with pytest.raises(ValueError, match="ctrl_dim"):
        m(y)


def test_default_config_is_the_released_layout():
    """The defaults are BADAS-3.1's widths: the released state dict's shapes."""
    from badas3.motionstream import DEFAULT_CONFIG
    assert {k: DEFAULT_CONFIG[k] for k in ("feat_dim", "n_vec", "vec_dim", "aux_dim", "ctrl_dim")} == \
        {"feat_dim": 1408, "n_vec": 8, "vec_dim": 64, "aux_dim": 512, "ctrl_dim": 43}
    sd = MotionStream().state_dict()
    assert sd["tick.vec_proj.weight"].shape == (64, 1408) and sd["tick.vec_mix.weight"].shape == (256, 512)
    assert sd["tick.aux.1.weight"].shape == (256, 512) and sd["tick.ctrl.0.weight"].shape == (256, 43)


# ============================================================================ the opt-in "commit" read-out (BADAS Edge)
def _with_corrections(cfg, seed=0, std=0.5):
    torch.manual_seed(seed)
    m = MotionStream(cfg).eval()
    for p in m.glob.parameters():                               # non-trivial history corrections
        torch.nn.init.normal_(p, std=std)
    return m


def _commit_inputs(T, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {"feat": torch.randn(1, T, 8, 96, generator=g), "pose_feat": torch.randn(1, T, 256, generator=g),
            "speed_feat": torch.randn(1, T, 256, generator=g), "pose_controls": torch.randn(1, T, 2, 19, generator=g) * 0.01,
            "speed_raw": torch.full((1, T), 2.3), "cinc": torch.randn(1, T, 3, generator=g) * torch.tensor([3.0, 0.1, 0.01])}


def test_retro_readout_is_the_research_formula():
    """The research read-out ("retro", kept for parity), written out: the newest tick's correction on every increment.
    The shipped default is "commit"."""
    m, T = _with_corrections(SMALL), 30
    x = _commit_inputs(T)
    with torch.no_grad():
        o = m(x)
    R, C = o["R"], o["corr"]
    ref = []
    for t in range(T):
        idx = [max(t - q, 0) for q in range(20)]
        inc = R[:, idx]
        c = C[:, t]
        inc = torch.cat([inc[..., :2] * torch.exp(c[:, None, :1]), inc[..., 2:] + 0.5 * c[:, None, 1:2]], -1)
        ref.append(compose_increments(inc))
    ref = torch.stack(ref, 1)
    assert torch.equal(online_paths(R, C, 20, corr_mode="retro"), ref)
    assert not torch.equal(online_paths(R, C, 20), ref)              # the default is commit
    st = m.init_state(1)
    with torch.no_grad():
        for t in range(T):
            m.step({k: v[:, t] for k, v in x.items()}, st)
    assert torch.equal(MotionStream.read_out(st, 20), MotionStream.read_out(st, 20, corr_mode="commit"))
    with pytest.raises(ValueError, match="retro or commit"):
        online_paths(R, C, 20, corr_mode="both")
    with pytest.raises(ValueError, match="retro or commit"):
        LongEgoPose(m, corr_mode="both")


def test_commit_deploy_equals_batched_and_never_moves():
    m, T = _with_corrections(SMALL, std=0.02), 30              # corrections that change from tick to tick (unsaturated)
    x = _commit_inputs(T)
    with torch.no_grad():
        o = m(x)
        ego = LongEgoPose(m, corr_mode="commit")
        for t in range(T):                                      # two trunk outputs per MotionStream tick
            ego.push_features({k: v[:, t] for k, v in x.items()})
            ego.push_features({k: v[:, t] for k, v in x.items()})
    dep = torch.from_numpy(ego.past_path(None))
    bat = online_paths(o["R"], o["corr"], T, torch.tensor([T - 1]), corr_mode="commit")[0, 0]
    assert (dep - bat).abs().max() < 1e-4
    com = online_paths(o["R"].double(), o["corr"].double(), 20, corr_mode="commit")[0]      # (T, 21, 3)
    ret = online_paths(o["R"].double(), o["corr"].double(), 20, corr_mode="retro")[0]

    def reanchor(P):                                            # a path in the frame of its row 1 (the previous tick)
        d = P[1:, :2] - P[1, :2]
        c, s = torch.cos(P[1, 2]), torch.sin(P[1, 2])
        return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)

    t = 25                                                      # the newest tick's path, back one tick, == the previous path
    assert (reanchor(com[t])[:19] - com[t - 1][:19, :2]).abs().max() < 1e-9
    assert (reanchor(ret[t])[:19] - ret[t - 1][:19, :2]).abs().max() > 1e-5      # the retroactive one moves
    assert float(o["corr"][0, :, 0].std()) > 1e-4


# ============================================================================ the ensemble (ENS) and the shipped component
def test_ensemble_is_the_mean_of_its_members_and_deploys_equal(tmp_path):
    from badas3.motionstream import MotionStreamEnsemble, load_long_ego
    members = [perturbed(SMALL, seed=s) for s in (1, 2, 3)]
    ens = MotionStreamEnsemble(members).eval()
    T = 14
    x = stream_inputs(T)
    with torch.no_grad():
        outs = [m(x) for m in members]
        full = ens(x)
        assert torch.allclose(full["R"], torch.stack([o["R"] for o in outs]).mean(0))
        assert torch.allclose(full["corr"], torch.stack([o["corr"] for o in outs]).mean(0))
        ego = LongEgoPose(ens)
        for i in range(T):
            ego.push_features({k: v[:, i] for k, v in x.items()})
            ego.push_features({k: v[:, i] for k, v in x.items()})
    assert np.allclose(ego.past_path(), online_paths(full["R"], full["corr"], T)[0, -1].numpy(), atol=1e-4)
    ens.save_pretrained(str(tmp_path / "long_ego"))
    back = load_long_ego(str(tmp_path / "long_ego"))
    assert isinstance(back, MotionStreamEnsemble) and len(back.members) == 3
    sd, sd2 = ens.state_dict(), back.state_dict()
    assert all(torch.equal(sd[k], sd2[k]) for k in sd)


def test_long_ego_from_the_release_spec(tmp_path):
    """A BADAS-3.1 checkpoint whose release spec names a 3-member MotionStream with the commit read-out."""
    import json
    from badas3 import BADAS3Model, BADAS31Model
    from badas3.motionstream import MotionStreamEnsemble
    from test_badas31 import tiny_config
    torch.manual_seed(0)
    m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).eval()
    m.save_pretrained(str(tmp_path))
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["release"]["long_ego"] = {"family": "motionstream", "readout": "commit", "seeds": 3, "weights": "long_ego/"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    MotionStreamEnsemble([perturbed(SMALL, seed=s) for s in (1, 2, 3)]).save_pretrained(str(tmp_path / "long_ego"))
    m2 = BADAS31Model.from_pretrained(str(tmp_path))
    ego = LongEgoPose.for_model(m2)
    assert ego.corr_mode == "commit" and len(ego.ms.members) == 3
    s = m2.streamer()
    xx = torch.randn(1, 3, 24, 64, 64)
    with torch.no_grad():
        s.start(xx[:, :, :16]); ego.push(s.tokens)
        for t in range(8, 12):
            s.step(xx[:, :, 2 * t:2 * t + 2]); ego.push(s.tokens)
    assert ego.past_path().shape == (4, 3)
    # the session runs the release's long ego on every output: the same past path as LongEgoPose on its tokens
    from badas3.streaming import StreamingSession
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (48, 80, 3), dtype=np.uint8) for _ in range(30)]
    sess = StreamingSession(m2, m2.config, device="cpu", phases=1)     # one instance (two: tests/test_phases.py)
    manual = LongEgoPose.for_model(m2)
    with torch.no_grad():
        for i, f in enumerate(frames):
            st = sess.push_frame(f, 0.125 * (i + 1))
            if st is not None:
                manual.push(sess.streamer.tokens)
                assert st.assembled is None
    assert sess.long_ego is not None and sess.long_ego.state.ticks == manual.state.ticks == 4
    assert np.array_equal(sess.past_path(), manual.past_path()) and sess.past_path(1.0).shape == (3, 3)
    sess.reset()
    assert sess.past_path() is None
    assert StreamingSession(m2, m2.config, device="cpu", long_ego=False).long_ego is None


EDGE_WIDTHS = {"d": 64, "layers": 2, "heads": 4, "W": 16, "gru_hid": 48, "gru_layers": 2, "ref_layers": 1,
               "feat_dim": 384, "n_vec": 8, "vec_dim": 32, "aux_dim": 256, "ctrl_dim": 43}


@pytest.mark.parametrize("stored", ["none", "config", "namespace_args"])
def test_from_checkpoint_reads_the_widths_of_a_raw_384_wide_checkpoint(tmp_path, stored):
    """A raw training checkpoint of another trunk (badas-3-edge: 384-wide features) loads with its own widths, read from
    its stored config / args or, without one, from the weights; the default (1408-wide) config never applies."""
    import argparse
    from badas3.motionstream import config_from_state_dict
    src = perturbed(EDGE_WIDTHS, seed=4)
    ck = {"model": src.state_dict()}
    if stored == "config":
        ck["config"] = {k: EDGE_WIDTHS[k] for k in ("feat_dim", "aux_dim", "vec_dim")}
    elif stored == "namespace_args":
        ck["args"] = argparse.Namespace(lr=3e-4, steps=10, feat_dim=384, seed=0)
    torch.save(ck, tmp_path / "hyb_bounded.pt")
    inferred = config_from_state_dict(src.state_dict())
    assert {k: inferred[k] for k in EDGE_WIDTHS} == EDGE_WIDTHS and inferred["ctx"] == "hybrid"
    m = MotionStream.from_checkpoint(str(tmp_path / "hyb_bounded.pt"))
    assert m.config["feat_dim"] == 384 and m.config["aux_dim"] == 256 and m.config["d"] == 64
    sd, ref = m.state_dict(), src.state_dict()
    assert sd.keys() == ref.keys() and all(torch.equal(sd[k], ref[k]) for k in sd)
    x = stream_inputs(6, feat_dim=384)
    x["pose_feat"], x["speed_feat"] = x["pose_feat"][..., :128], x["speed_feat"][..., :128]
    with torch.no_grad():
        a, b = m(x), src(x)
    assert torch.equal(a["R"], b["R"]) and torch.equal(a["corr"], b["corr"])


def test_from_checkpoint_refuses_a_config_that_contradicts_the_weights(tmp_path):
    import argparse
    src = perturbed(EDGE_WIDTHS, seed=4)
    torch.save({"model": src.state_dict()}, tmp_path / "a.pt")
    with pytest.raises(ValueError, match="feat_dim = 1408 but the weights say 384"):
        MotionStream.from_checkpoint(str(tmp_path / "a.pt"), {"feat_dim": 1408})
    torch.save({"model": src.state_dict(), "args": argparse.Namespace(aux_dim=512)}, tmp_path / "b.pt")
    with pytest.raises(ValueError, match="aux_dim = 512 but the weights say 256"):
        MotionStream.from_checkpoint(str(tmp_path / "b.pt"))
    with pytest.raises(ValueError, match="not a MotionStream state dict"):
        torch.save({"model": {"x": torch.zeros(1)}}, tmp_path / "c.pt")
        MotionStream.from_checkpoint(str(tmp_path / "c.pt"))


def test_rot_residual_keeps_the_chain_step_length_and_the_wide_scale_bound():
    """residual "rot" rotates each tick's chain step and never rescales it (|R_xy| == |cinc_xy|); scale_bound sets the
    history log-scale bound. The defaults ("free", 0.15) are the shipped computation, bit for bit."""
    torch.manual_seed(0)
    rot = perturbed({**SMALL, "residual": "rot", "scale_bound": 0.6}, seed=5)
    x = stream_inputs(10)
    with torch.no_grad():
        out = rot(x)
        cinc = rot.tick_inputs({k: v.float() for k, v in x.items()})[-1].float()
    lr, lc = out["R"][..., :2].norm(dim=-1), cinc[..., :2].norm(dim=-1)
    assert torch.allclose(lr, lc, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(out["R"][..., :2], cinc[..., :2])                # it does rotate
    g = torch.linspace(-50, 50, 101)[:, None].expand(-1, 2)
    assert rot.correction(g)[:, 0].abs().max() <= 0.6 and rot.correction(g)[:, 0].abs().max() > 0.59
    # the deployed tick equals the batched forward under "rot" too
    st = rot.init_state(1, "cpu")
    with torch.no_grad():
        for t in range(10):
            R, corr = rot.tick_once({k: v[:, t] for k, v in x.items()}, st)
            assert torch.allclose(R, out["R"][:, t], atol=1e-5) and torch.allclose(corr, out["corr"][:, t], atol=1e-6)
    # defaults unchanged: no new keys == the explicit defaults == the shipped bound 0.15
    a, b = perturbed(SMALL, seed=6), perturbed({**SMALL, "residual": "free", "scale_bound": 0.15}, seed=6)
    with torch.no_grad():
        oa, ob = a(x), b(x)
    assert torch.equal(oa["R"], ob["R"]) and torch.equal(oa["corr"], ob["corr"])
    assert torch.equal(a.correction(g), torch.stack([0.15 * torch.tanh(g[..., 0] / 0.15),
                                                     0.02 * torch.tanh(0.1 * g[..., 1] / 0.02)], -1))
    with pytest.raises(ValueError, match="residual"):
        MotionStream({**SMALL, "residual": "scale"})
