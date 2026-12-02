"""BADAS-3.1 on a tiny random config, CPU, fp32: the active-block stream computes what it claims.

Ported from the research tests of the 3.1 streaming work (active block A = 2, window cold start, the fast streamer):
  * the first output of a stream is BADAS-3.0's window forward with the same weights (the V-JEPA2 encoder);
  * the batched stream (`stream_windows`, one call or chunked) equals an obvious per-tubelet reference and the deployed
    streamer, tick by tick, for A = 2 (the shipped model) and other A;
  * the streamer's own heads equal `from_tokens`; save / load round trip; research-only options are refused;
  * StreamingSession ticks once per tubelet with a BADAS-3.1 model, and still once per frame with BADAS-3.0.
GPU checks (CUDA graph, torch.compile) and the real-weights checks: tests/test_badas31_gpu.py."""
import copy
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from badas3 import BADAS3Config, BADAS3Model, BADAS31Model, BADAS3Output
from badas3.modeling_badas31 import b31_settings, is_badas31_config

S = 64          # tiny: 64 px frames, 4 x 4 patches per tubelet, 96-wide 2-block trunk
N_TUB = 13      # tubelets streamed (ticks 7..12)


def tiny_config() -> BADAS3Config:
    cfg = BADAS3Config()
    cfg.backbone = dict(cfg.backbone, hidden_size=96, num_hidden_layers=2, num_attention_heads=4, mlp_ratio=2.0,
                        crop_size=S)
    cfg.feature_dim, cfg.image_size, cfg.token_grid, cfg.pool = 96, S, [8, 4, 4], 2
    return cfg


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


@pytest.fixture(scope="module")
def base():
    torch.manual_seed(0)
    return BADAS3Model(tiny_config()).eval()


@pytest.fixture(scope="module")
def model(base):
    return BADAS31Model.from_badas3(copy.deepcopy(base), active=2).eval()


@pytest.fixture(scope="module")
def video():
    g = torch.Generator().manual_seed(1)
    return torch.randn(1, 3, 2 * N_TUB, S, S, generator=g)


def deploy(m, video, n_tub=N_TUB):
    """The deployed streamer: tokens and outputs of ticks 7 .. n_tub - 1."""
    s = m.streamer()
    toks, outs = [], []
    outs.append(s.start(video[:, :, :16]))
    toks.append(s.tokens.clone())
    for t in range(8, n_tub):
        outs.append(s.step(video[:, :, 2 * t:2 * t + 2]))
        toks.append(s.tokens.clone())
    return toks, outs


@torch.no_grad()
def naive(m, video, A):
    """Obvious reference: per tubelet and per block K / V in Python dicts; window slots for RoPE; the oldest active
    tubelet's K / V and token are (re)stored every tick; cold start = the bidirectional window over tubelets 0..7."""
    tr = m.trunk
    n, Fz, T = tr.n, 8 - A, video.size(2) // 2
    emb = tr.embed_tubelets(video).view(1, T, n, -1)
    K, V, TOK = {}, {}, {}

    def layer_pass(h, frozen, slots_f, slots_a):
        ks, vs = [], []
        for l, blk in enumerate(tr.blocks):
            q, k, v = blk.qkv_heads(h)
            pa = tr._pos(torch.tensor(slots_a), h.device)
            kk = [tr._rope(K[j][l], tr._pos(torch.tensor([s]), h.device)) for j, s in zip(frozen, slots_f)] + [tr._rope(k, pa)]
            vv = [V[j][l] for j in frozen] + [v]
            h = blk.finish(h, F.scaled_dot_product_attention(tr._rope(q, pa), torch.cat(kk, 2), torch.cat(vv, 2)))
            ks.append(k)
            vs.append(v)
        return tr.norm(h), ks, vs

    out = []
    h, ks, vs = layer_pass(emb[:, :8].reshape(1, 8 * n, -1), [], [], list(range(8)))
    for j in range(8):
        K[j] = [k[:, :, j * n:(j + 1) * n] for k in ks]
        V[j] = [v[:, :, j * n:(j + 1) * n] for v in vs]
        TOK[j] = h[:, j * n:(j + 1) * n]
    out.append(h)
    for t in range(8, T):
        act, fro = list(range(t - A + 1, t + 1)), list(range(t - 7, t - A + 1))
        hh, ks, vs = layer_pass(emb[:, act[0]:t + 1].reshape(1, A * n, -1), fro, list(range(Fz)), list(range(Fz, 8)))
        out.append(torch.cat([TOK[j] for j in fro] + [hh], 1))
        j0 = act[0]
        K[j0] = [k[:, :, :n] for k in ks]
        V[j0] = [v[:, :, :n] for v in vs]
        TOK[j0] = hh[:, :n]
    return out


# ============================================================================ the cold start is BADAS-3.0's window
@torch.no_grad()
def test_first_output_is_badas30_window(base, model, video):
    x = video[:, :, :16]
    ref = base.encode(x)                                       # transformers' V-JEPA2 encoder (Conv3d patch embedding)
    assert rel(model.encode(x), ref) < 1e-5                    # the port: same function to float rounding
    toks, outs = deploy(model, video, 8)
    assert rel(toks[0], ref) < 1e-5
    o30 = base.from_tokens(ref)
    assert float((outs[0].risk_logit - o30.risk_logit).abs().max()) < 1e-4
    assert float((outs[0].trajectory_xy - o30.trajectory_xy).abs().max()) < 1e-3
    st = model.init_state(1)
    w = model.stream_windows(x, st)
    assert w.shape == (1, 1, 128, 96) and torch.equal(w[:, 0], model.encode(x))   # op for op


# ============================================================================ stream == reference == deploy
@pytest.mark.parametrize("A", [2, 4])
@torch.no_grad()
def test_stream_equals_naive_reference(base, video, A):
    m = BADAS31Model.from_badas3(copy.deepcopy(base), active=A).eval()
    ref = naive(m, video, A)
    w = m.stream_windows(video, m.init_state(1))
    assert w.shape[1] == N_TUB - 7
    assert max(rel(w[0, i], ref[i][0]) for i in range(len(ref))) < 1e-5
    toks, _ = deploy(m, video)
    assert max(rel(toks[i][0], ref[i][0]) for i in range(len(ref))) < 1e-5


@torch.no_grad()
def test_chunked_stream_equals_one_call_and_deploy(model, video):
    """The window completes across calls (3, then 6, then 4 tubelets) and the steady state spans calls."""
    one = model.stream_windows(video, model.init_state(1))
    st, parts = model.init_state(1), []
    for a, b in ((0, 3), (3, 9), (9, N_TUB)):
        r = model.stream_windows(video[:, :, 2 * a:2 * b], st)
        if r is not None:
            parts.append(r)
    chunked = torch.cat(parts, 1)
    assert chunked.shape == one.shape and rel(chunked, one) < 1e-6
    assert st["seen"] == N_TUB
    toks, _ = deploy(model, video)
    assert max(rel(toks[i][0], one[0, i]) for i in range(len(toks))) < 1e-5


@torch.no_grad()
def test_stream_outputs_frames_and_values(model, video):
    got = list(model.stream_outputs(video, chunk=3))
    assert [f for f, _ in got] == list(range(15, 2 * N_TUB, 2))
    _, outs = deploy(model, video)
    assert max(float((o.risk_logit - r.risk_logit).abs().max()) for (_, o), r in zip(got, outs)) < 1e-4


@torch.no_grad()
def test_streamer_heads_equal_from_tokens(model, video):
    s = model.streamer()
    s.start(video[:, :, :16])
    out = s.step(video[:, :, 16:18])
    ref = model.from_tokens(s.tokens.clone())
    for f in ("risk_logit", "risk_prob", "speed_mps", "speed_head_mps", "trajectory_xy", "trajectory_logits", "pose_xy",
              "pose_controls", "pooled_tokens"):
        assert torch.allclose(getattr(out, f), getattr(ref, f), atol=1e-5), f
    sensor = s.step(video[:, :, 18:20], speed_source="sensor", speed_mps=torch.tensor([7.0]))
    assert float(sensor.speed_mps[0]) == 7.0
    assert isinstance(out, BADAS3Output) and out.trajectory_xy.shape == (1, 6, 64, 2) and out.pose_xy.shape == (1, 20, 2)


def test_step_before_start_raises(model):
    with pytest.raises(RuntimeError, match="start"):
        model.streamer().step(torch.zeros(1, 3, 2, S, S))


def test_streamer_reset_restarts(model, video):
    s = model.streamer()
    with torch.no_grad():
        first = s.start(video[:, :, :16]).risk_logit.clone()
        s.step(video[:, :, 16:18])
        s.reset()
        assert not s.started
        assert torch.allclose(s.start(video[:, :, :16]).risk_logit, first)


# ============================================================================ checkpoints and config
def test_save_load_round_trip(model, video, tmp_path):
    model.save_pretrained(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["b31"]["active"] == 2 and cfg["b31"]["cold"] == "window"
    assert cfg["architectures"] == ["BADAS31Model"] and "auto_map" not in cfg
    assert not any(k.startswith("base.encoder") for k in model.state_dict())
    m2 = BADAS31Model.from_pretrained(str(tmp_path), dtype=torch.float32)
    sd, sd2 = model.state_dict(), m2.state_dict()
    assert set(sd) == set(sd2) and all(torch.equal(sd[k], sd2[k]) for k in sd)
    assert m2.active == 2 and m2.cold == "window" and not m2.training
    with torch.no_grad():
        assert torch.equal(m2(video[:, :, :16]).risk_logit, model(video[:, :, :16]).risk_logit)
    from badas3 import BADAS3VideoProcessor
    proc = BADAS3VideoProcessor.from_pretrained(str(tmp_path))
    assert proc.image_size == S and proc.num_frames == 16
    from badas3.pipeline import is_badas31
    assert is_badas31(str(tmp_path))


def test_a_badas30_checkpoint_is_not_badas31(base, tmp_path):
    base.config.save_pretrained(tmp_path)
    from badas3.pipeline import is_badas31
    assert not is_badas31(str(tmp_path)) and not is_badas31_config(base.config)
    with pytest.raises(ValueError, match="b31"):
        BADAS31Model.from_pretrained(str(tmp_path))


@pytest.mark.parametrize("b31, msg", [({"active": 1, "cold": "window"}, "A = 1"),
                                      ({"active": 2, "cold": "block"}, "window"),
                                      ({"active": 2, "cold": "window", "refresh": 8}, "refresh"),
                                      ({"active": 2, "cold": "window", "long_ctx": {"seconds": 10}}, "research"),
                                      ({"active": 2, "cold": "window", "tickmem": {"k": 1}}, "research")])
def test_research_only_options_are_refused(b31, msg):
    cfg = tiny_config()
    cfg.b31 = b31
    with pytest.raises(ValueError, match=msg):
        b31_settings(cfg)


def test_heads_are_reachable_on_the_model(model):
    assert model.stitcher is model.base.stitcher and model.trajectory_head is model.base.trajectory_head
    model.set_speed_factor(1.5)
    assert model.base._speed_factor == 1.5
    model.set_speed_factor(1.0)
    caps = model.capabilities()
    assert caps["streaming"] and not caps["tensorrt"] and model.frames_per_step == 2


def test_warmup_follows_the_release_spec(base):
    """BADAS-3.1's spec: bf16 trunk and bf16 heads (validated); the heads run under bf16 autocast and every output is
    fp32. There is no user switch."""
    m = BADAS31Model.from_badas3(copy.deepcopy(base)).warmup("cpu")
    assert m.release.heads_dtype == "bfloat16"
    assert m.trunk.embed.weight.dtype == torch.bfloat16 and m.base.risk_head.q.dtype == torch.bfloat16
    with torch.no_grad():
        s = m.streamer()
        out = s.start(torch.randn(1, 3, 16, S, S))
        out2 = s.step(torch.randn(1, 3, 2, S, S))
        ref = m.from_tokens(s.tokens.clone(), mode="st")
    for o in (out, out2, ref):
        assert all(o[k].dtype == torch.float32 for k in o.keys() if o[k].is_floating_point())
    assert torch.equal(out2.risk_logit, ref.risk_logit) and torch.equal(out2.trajectory_xy, ref.trajectory_xy)
    import inspect
    assert "heads_dtype" not in inspect.signature(BADAS31Model.warmup).parameters


# ============================================================================ the session API
def _frames(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, (48, 80, 3), dtype=np.uint8) for _ in range(n)]


def test_streaming_session_ticks_once_per_tubelet(model):
    from badas3.streaming import StreamingSession
    from badas3.processing_badas3 import FrameRing
    s = StreamingSession(model, model.config, device="cpu", phases=1)
    frames = _frames(28)
    states = [s.push_frame(f, i / 8.0) for i, f in enumerate(frames)]
    ticks = [i for i, st in enumerate(states) if st is not None]
    assert ticks == list(range(15, 28, 2))                       # the 16th frame, then every second frame
    assert [states[i].tick for i in ticks] == list(range(len(ticks)))
    # BADAS-3.1 runs no stitcher: its long-horizon ego is the release's MotionStream (none in this test model)
    assert s.assembler is None and all(states[i].assembled is None and not states[i].assembled_now for i in ticks)
    from badas3.modeling_badas31 import LongEgoUnavailable
    with pytest.raises(LongEgoUnavailable):
        s.past_path(15.0)
    from badas3.assembly import TrajectoryAssembler
    with pytest.raises(ValueError, match="MotionStream"):
        StreamingSession(model, model.config, device="cpu", assembler=TrajectoryAssembler(model.stitcher))
    # the same frames through the model's own stream
    ring = FrameRing("cpu", 16, S, model.config.image_mean, model.config.image_std)
    px = [ring.push(f)[:, :, -1:].clone() for f in frames]
    video = torch.cat(px, 2)
    toks, outs = deploy(model, video, 14)
    for k, i in enumerate(ticks):
        assert torch.allclose(states[i].output.risk_logit, outs[k].risk_logit, atol=1e-6)
    s.reset()
    assert s.push_frame(frames[0], 0.0) is None and not s.streamer.started


def test_streaming_session_badas30_unchanged(base):
    """BADAS-3.0 keeps one tick per frame."""
    from badas3.streaming import StreamingSession
    s = StreamingSession(base, base.config, device="cpu")
    states = [s.push_frame(f, i / 8.0) for i, f in enumerate(_frames(20))]
    assert [i for i, st in enumerate(states) if st is not None] == list(range(15, 20))
    assert s.streamer is None


def test_run_video_refuses_a_stream_model(model):
    from badas3.pipeline import run_video
    with pytest.raises(ValueError, match="run_stream"):
        run_video(model, "missing.mp4")


@torch.no_grad()
def test_two_head_phases_equal_badas3_heads(model, video):
    """The streamer's heads run in two phases (pose / speed first, for the host pose decode); together they are
    `BADAS3Model.heads` + the head speed + `rank_modes`, bit for bit."""
    s = model.streamer()
    s.start(video[:, :, :16])
    raw = s._post_fn(s.tokens)
    base = model.base
    h = base.heads(s.tokens)
    v = base.speed_from_head(h["speed_raw"])
    xy, logits = base.rank_modes(h, v)
    ref = {**h, "speed_mps": v, "trajectory_xy": xy, "trajectory_logits": logits}
    assert set(raw) == set(ref) | {"pose_xy"}
    assert all(torch.equal(raw[k], ref[k]) for k in ref)
    from badas3.modeling_badas3 import integrate_backward                # the pose decode on the device (here: CPU)
    host, _ = integrate_backward(raw["pose_controls"][:, 0], raw["pose_controls"][:, 1], raw["speed_mps"], 0.1)
    assert torch.allclose(raw["pose_xy"], host, atol=1e-6)


def test_assembler_device_speed_matches_host_float():
    """A 0-d float32 device speed (what the streaming session hands the assembler, read only when the trail is) gives
    the same trail as the host float of that value; the explicit causal flag gives the stitcher's earlier outputs."""
    from badas3.assembly import TrajectoryAssembler
    from badas3.modeling_badas3 import Stitcher
    torch.manual_seed(0)
    st = Stitcher(64, 32, 2, 4).eval()
    a, b = TrajectoryAssembler(st, context=4), TrajectoryAssembler(st, context=4)
    rng = np.random.default_rng(0)
    for i in range(7):
        tok = torch.from_numpy(rng.standard_normal((128, 64)).astype(np.float32))
        ak = torch.from_numpy(rng.standard_normal((2, 19)).astype(np.float32) * 0.05)
        v = torch.tensor(np.float32(6.0 + 0.37 * i))
        a.add(tok, ak, float(v), 1.0 + 0.5 * i)
        b.add(tok, ak, v, 1.0 + 0.5 * i)
    ta, tb = a.trajectory(), b.trajectory()
    assert np.array_equal(ta.positions, tb.positions) and np.array_equal(ta.speed, tb.speed)
    x = torch.randn(1, 5, 2, 19), torch.rand(1, 5) * 9, torch.rand(1, 5), torch.randn(1, 5, 128, 64)
    with torch.inference_mode():
        d, l, p = st(*x)
        h = st.ctrl(torch.cat([x[0].flatten(2), x[1][..., None], x[2][..., None]], -1))
        tt = x[3].flatten(0, 1)
        q, _ = st.fattn(st.fq.expand(tt.size(0), -1, -1), tt, tt)
        h = h + st.fproj(q[:, 0]).view(1, 5, -1)
        o = st.out(st.tf(h, mask=torch.triu(torch.ones(5, 5, dtype=torch.bool), 1))).view(1, 5, 19, 3)
    assert torch.equal(d, o[..., 0]) and torch.equal(l, o[..., 1].clamp(-4, 2)) and torch.equal(p, o[..., 2])


def test_every_entry_point_loads_the_release_configuration(model, tmp_path):
    """A loaded BADAS-3.1 runs in its release configuration (trunk bf16, heads in release.heads_dtype) whatever the entry
    point: BADAS31Model.from_pretrained, pipeline.load (python -m badas3 run), transformers AutoModel and
    BADAS3Model.from_pretrained (a 3.1 checkpoint is a BADAS31Model, never a 3.0 model with a random encoder), warmup.
    The evaluation harness keeps its documented split: fp32 weights under autocast, heads in the release dtype."""
    from transformers import AutoModel
    from badas3 import BADAS3Model
    from badas3 import pipeline as P
    from badas3.eval.model import BADAS3Runner
    model.save_pretrained(tmp_path)
    path = str(tmp_path)
    ref = BADAS31Model.from_pretrained(path, dtype=torch.float32)
    heads = ref.release.torch_heads_dtype

    def release_config(m):
        assert isinstance(m, BADAS31Model)
        assert all(p.dtype == torch.bfloat16 for p in m.trunk.parameters())
        assert all(p.dtype == heads for p in m.base.parameters() if p.is_floating_point())
        assert not m.training
    loaded = {"BADAS31Model.from_pretrained": BADAS31Model.from_pretrained(path),
              "AutoModel.from_pretrained": AutoModel.from_pretrained(path),
              "BADAS3Model.from_pretrained": BADAS3Model.from_pretrained(path)}
    loaded["warmup"] = BADAS31Model.from_pretrained(path).warmup("cpu")
    if torch.cuda.is_available():                                # the CLI on a GPU: the release configuration
        loaded["pipeline.load"] = P.load(path, device="cuda")[0].to("cpu")
        loaded["pipeline.load compile"] = P.load(path, device="cuda", engine="compile")[0].to("cpu")
    for name, m in loaded.items():
        release_config(m)
    with pytest.warns(RuntimeWarning, match="not a validated release configuration"):   # the CLI on the CPU: fp32
        cpu = P.load(path, device="cpu")[0]
    assert all(p.dtype == torch.float32 for p in cpu.parameters())
    sd = {k: v.to(torch.bfloat16 if k.startswith("trunk.") else heads) if v.is_floating_point() else v
          for k, v in ref.state_dict().items()}                  # the same values as casting the fp32 checkpoint
    for name, m in loaded.items():
        assert all(torch.equal(sd[k], v) for k, v in m.state_dict().items()), name
    r = BADAS3Runner(path, device="cpu", dtype="bf16")
    assert all(p.dtype == heads for p in r.model.base.parameters() if p.is_floating_point())
    assert all(p.dtype == torch.float32 for p in r.model.trunk.parameters())


def _trunk_digest(tensors, dtype=torch.bfloat16) -> str:
    """sha256 over the trunk (encoder) tensors, name-sorted, in `dtype`: the weights as the release configuration holds them."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(k for k in tensors if k.startswith("trunk.")):
        h.update(k.encode())
        h.update(tensors[k].detach().to(dtype).contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def assert_autoloads_badas31(path):
    """AutoModel and BADAS3Model.from_pretrained on a BADAS-3.1 checkpoint give a BADAS31Model whose encoder is the
    checkpoint's, not a random initialisation: the digest of its trunk tensors equals the digest of model.safetensors'."""
    import os
    from safetensors.torch import load_file
    from transformers import AutoModel
    from badas3 import BADAS3Model
    want = _trunk_digest(load_file(os.path.join(path, "model.safetensors")))
    for m in (AutoModel.from_pretrained(path), BADAS3Model.from_pretrained(path)):
        assert isinstance(m, BADAS31Model)
        assert _trunk_digest({k: v.cpu() for k, v in m.state_dict().items()}) == want


def test_automodel_loads_the_checkpoint_encoder(model, tmp_path):
    """Regression (3.13.0): AutoModel built BADAS-3.0's class for a 3.1 checkpoint and initialised its encoder at random."""
    model.save_pretrained(tmp_path)
    assert_autoloads_badas31(str(tmp_path))


def test_from_pretrained_honours_dtype_and_device_map(model, tmp_path):
    """Review finding 4: an explicit dtype (torch dtype, its name, "auto"), transformers' torch_dtype and a one-device
    device_map are honoured by from_pretrained and the AutoModel route; warmup(float32) on the release-configuration
    load raises instead of upcasting bf16-rounded weights; an fp32 load stays exactly the checkpoint."""
    from transformers import AutoModel
    model.save_pretrained(tmp_path)
    p = str(tmp_path)
    ref = BADAS31Model.from_pretrained(p, dtype=torch.float32)
    sd = ref.state_dict()
    for kw in ({"dtype": "float32"}, {"dtype": "torch.float32"}, {"torch_dtype": torch.float32}):
        assert all(torch.equal(sd[k], v) for k, v in BADAS31Model.from_pretrained(p, **kw).state_dict().items())
    for kw in ({"dtype": "float32"}, {"dtype": torch.float32}, {"torch_dtype": torch.float32}):   # forms transformers'
        m = AutoModel.from_pretrained(p, **kw)                     # own config parsing accepts ("torch.float32" it rejects)
        assert all(torch.equal(sd[k], v) for k, v in m.state_dict().items())
    auto = BADAS31Model.from_pretrained(p, dtype="auto")
    assert auto.trunk.embed.weight.dtype == torch.bfloat16
    assert next(BADAS31Model.from_pretrained(p, device_map="cpu").parameters()).device.type == "cpu"
    assert next(AutoModel.from_pretrained(p, device_map={"": "cpu"}).parameters()).device.type == "cpu"
    with pytest.raises(ValueError, match="several devices"):
        BADAS31Model.from_pretrained(p, device_map={"trunk": 0, "base": 1})
    with pytest.raises(ValueError, match="casting them up"):
        BADAS31Model.from_pretrained(p).warmup("cpu", dtype=torch.float32)
    w = BADAS31Model.from_pretrained(p, dtype=torch.float32).warmup("cpu", dtype=torch.float32)
    assert all(torch.equal(sd[k], v) for k, v in w.state_dict().items() if k.startswith("trunk."))
