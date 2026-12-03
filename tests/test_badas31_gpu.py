"""BADAS-3.1 checks that need a GPU (CUDA graph, torch.compile) and, optionally, real weights.

    python -m pytest tests/test_badas31_gpu.py -q                                  # tiny random model, any CUDA GPU
    BADAS3_MODEL=<local nexar-ai/badas-3.0 dir> python -m pytest tests/test_badas31_gpu.py -q
    BADAS31_MODEL=<local BADAS-3.1 checkpoint dir> python -m pytest tests/test_badas31_gpu.py -q

Ported from the research tests of the 3.1 streaming work (test_fast_stream.py, test_active_block*.py): with BADAS-3.0's
weights the A = 2 stream equals the per-tubelet reference and its first output equals BADAS-3.0's window forward; the
recorded CUDA graph equals the eager tick; the compiled bf16 graph is as close to fp32 as the eager bf16 tick."""
import copy
import os

import numpy as np

import pytest
import torch

from badas3 import BADAS3Model, BADAS31Model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
DEV = "cuda"
B30 = os.environ.get("BADAS3_MODEL")
B31 = os.environ.get("BADAS31_MODEL")


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


@pytest.fixture(autouse=True)
def _no_tf32():
    m, c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = m, c


def run(stream, video, graph=False):
    toks = []
    stream.start(video[:, :, :16])
    toks.append(stream.tokens.clone())
    if graph:
        stream.enable_cuda_graph()
    for t in range(8, video.size(2) // 2):
        stream.step(video[:, :, 2 * t:2 * t + 2])
        toks.append(stream.tokens.clone())
    return toks


@pytest.fixture(scope="module")
def tiny():
    from test_badas31 import tiny_config
    torch.manual_seed(0)
    return BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).to(DEV).eval()


@torch.no_grad()
def test_graph_equals_eager_fp32(tiny):
    v = torch.randn(1, 3, 32, 64, 64, device=DEV)
    a, b = run(tiny.streamer(), v), run(tiny.streamer(), v, graph=True)
    assert max(rel(x, y) for x, y in zip(b, a)) < 1e-5
    s, e = tiny.streamer(cuda_graph=True), tiny.streamer()
    out, _ = s.start(v[:, :, :16]), e.start(v[:, :, :16])
    for t in range(8, 12):                               # the head pieces on three streams == one eager stream
        og, oe = s.step(v[:, :, 2 * t:2 * t + 2]), e.step(v[:, :, 2 * t:2 * t + 2])
        for f in ("risk_logit", "speed_mps", "pose_xy", "trajectory_xy", "trajectory_logits", "pooled_tokens"):
            assert torch.allclose(getattr(og, f), getattr(oe, f), atol=1e-5), f
    ref = tiny.from_tokens(s.tokens.clone())
    assert torch.allclose(og.risk_logit, ref.risk_logit, atol=1e-5) and out.risk_logit.shape == (1,)
    assert torch.equal(og.pose_xy, ref.pose_xy) or torch.allclose(og.pose_xy, ref.pose_xy, atol=1e-6)


@torch.no_grad()
def test_graphed_finish_equals_the_model_post_processing(tiny):
    """The recorded finish piece (the stream's risk offset, the probability, the risk gate; every output packed and
    copied once) gives, per tick, exactly what `from_tokens(mode="st")` gives on the same tokens, and the same as the
    eager streamer; gate=False leaves the K-way logits ungated. Run with an offset and a gate that fires."""
    from badas3.release import RiskGateSpec
    m = copy.deepcopy(tiny)
    m.release.risk.logit_offset = 0.214
    m.release.risk_gate = RiskGateSpec(threshold=0.3)
    v = torch.randn(1, 3, 40, 64, 64, device=DEV)
    s, e = m.streamer(cuda_graph=True), m.streamer()
    outs = [(s.start(v[:, :, :16]), e.start(v[:, :, :16]), s.tokens.clone())]
    for t in range(8, 20):
        x = v[:, :, 2 * t:2 * t + 2]
        outs.append((s.step(x), e.step(x), s.tokens.clone()))
    fired = 0
    for og, oe, tok in outs:
        ref = m.from_tokens(tok, mode="st")
        for f in ("risk_logit", "risk_prob", "trajectory_logits", "trajectory_base_logits", "trajectory_xy",
                  "trajectory_controls", "speed_mps", "speed_head_mps", "pose_controls", "pooled_tokens"):
            assert torch.allclose(og[f], ref[f], atol=1e-5), f
            assert torch.equal(og[f], oe[f]) or torch.allclose(og[f], oe[f], atol=1e-5), f
        assert torch.equal(og.trajectory_logits.argmax(-1), ref.trajectory_logits.argmax(-1))
        assert torch.equal(og.risk_gate_fired, ref.risk_gate_fired) and torch.equal(oe.risk_gate_fired, ref.risk_gate_fired)
        fired += int(og.risk_gate_fired.sum())
    assert fired > 0                                       # the gate path was exercised
    og = s.step(v[:, :, 40 - 2:40], gate=False)            # ungated: the selector's own logits, no fired flag
    assert not hasattr(og, "risk_gate_fired") and torch.equal(og.trajectory_logits, s._graph_out["trajectory_logits"])


@torch.no_grad()
def test_compiled_graph_matches_eager_bf16(tiny):
    m = copy.deepcopy(tiny).warmup(DEV)
    v = torch.randn(1, 3, 32, 64, 64, device=DEV)
    ref = run(tiny.streamer(), v)
    eager = run(m.streamer(), v.bfloat16())
    comp = run(m.streamer(compile=True), v.bfloat16(), graph=True)
    we = max(rel(x, y) for x, y in zip(eager, ref))
    wc = max(rel(x, y) for x, y in zip(comp, ref))
    assert wc <= 1.25 * we + 1e-3, (we, wc)


@pytest.fixture(scope="module")
def real():
    if not B30:
        pytest.skip("set BADAS3_MODEL to a local nexar-ai/badas-3.0 directory")
    b3 = BADAS3Model.from_pretrained(B30, dtype=torch.float32).to(DEV).eval()
    return b3


@torch.no_grad()
def test_real_weights_first_output_and_reference(real):
    from test_badas31 import naive
    g = torch.Generator().manual_seed(1)
    v = torch.randn(1, 3, 28, 256, 256, generator=g).to(DEV)
    w30 = real.encode(v[:, :, :16])
    o30 = real.from_tokens(w30)
    m = BADAS31Model.from_badas3(copy.deepcopy(real)).eval()
    toks = run(m.streamer(), v)
    assert rel(toks[0], w30) < 1e-4                                         # the cold start is BADAS-3.0's window
    assert float((m.from_tokens(toks[0]).risk_logit - o30.risk_logit).abs().max()) < 1e-3
    ref = naive(m, v, 2)
    assert max(rel(toks[i], ref[i]) for i in range(len(ref))) < 1e-4       # A = 2 == the per-tubelet reference
    w = m.stream_windows(v, m.init_state(1))
    assert max(rel(toks[i][0], w[0, i]) for i in range(len(toks))) < 1e-4


@pytest.mark.skipif(not B31, reason="needs a streaming checkpoint, not part of this release (BADAS31_MODEL)")
@torch.no_grad()
def test_real_badas31_checkpoint(tmp_path):
    m = BADAS31Model.from_pretrained(B31, dtype=torch.float32).to(DEV).eval()
    assert m.active >= 2 and m.cold == "window"
    g = torch.Generator().manual_seed(2)
    v = torch.randn(1, 3, 24, 256, 256, generator=g).to(DEV)
    toks = run(m.streamer(), v)
    w = m.stream_windows(v, m.init_state(1))
    assert max(rel(toks[i][0], w[0, i]) for i in range(len(toks))) < 1e-4
    assert rel(toks[0], m.encode(v[:, :, :16])) < 1e-5


@torch.no_grad()
def test_device_pose_decode_tolerance(tiny):
    """The streamer decodes the pose track on the GPU (`integrate_backward_device`); the host loop
    (`integrate_backward`) is the reference: equal to float rounding (documented tolerance 1e-5 m)."""
    from badas3.modeling_badas3 import integrate_backward
    v = torch.randn(1, 3, 40, 64, 64, device=DEV)
    s = tiny.streamer(cuda_graph=True)
    s.start(v[:, :, :16])
    worst = 0.0
    for t in range(8, 20):
        o = s.step(v[:, :, 2 * t:2 * t + 2])
        host, _ = integrate_backward(o.pose_controls[:, 0], o.pose_controls[:, 1], o.speed_mps, 0.1)
        worst = max(worst, float((o.pose_xy - host).abs().max()))
    assert worst < 1e-5, worst


@torch.no_grad()
def test_graphed_long_ego_equals_eager_and_batched():
    """The long-ego tick (tick features, every ensemble member, the mean) as one CUDA graph == eager == batched."""
    from badas3.motionstream import LongEgoPose, MotionStream, MotionStreamEnsemble, online_paths, tick_features
    from test_badas31 import tiny_config
    torch.manual_seed(0)
    m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).to(DEV).eval()
    cfg = {"d": 32, "layers": 2, "heads": 4, "W": 12, "gru_hid": 24, "gru_layers": 2, "feat_dim": 96}
    members = []
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        mm = MotionStream(cfg).eval()
        for p in mm.parameters():
            p.add_(0.05 * torch.randn_like(p))
        members.append(mm)
    ens = MotionStreamEnsemble(members).to(DEV).eval()
    ego_g = LongEgoPose(ens, m)                                   # CUDA: graphed
    ens_cpu = MotionStreamEnsemble([copy.deepcopy(x) for x in members]).eval()
    ego_e = LongEgoPose(ens_cpu, None)                              # eager (CPU) on the same features
    s = m.streamer()
    x = torch.randn(1, 3, 60, 64, 64, device=DEV)
    feats = []
    s.start(x[:, :, :16])
    for t in range(7, 30):
        if t > 7:
            s.step(x[:, :, 2 * t:2 * t + 2])
        f = tick_features(m, s.tokens)
        if ego_g.push(s.tokens):
            feats.append(f)
        ego_e.push_features({k: v.cpu() for k, v in f.items()})
    assert ego_g._graph is not None and ego_g.state.ticks == len(feats) == ego_e.state.ticks
    Pg, Pe = ego_g.past_path(), ego_e.past_path()
    assert np.allclose(Pg, Pe, atol=1e-4)
    full = ens(({k: torch.stack([f[k] for f in feats], 1) for k in feats[0]}))
    Pb = online_paths(full["R"], full["corr"], len(feats))[0, -1].cpu().numpy()
    assert np.allclose(Pg, Pb, atol=1e-4)


@torch.no_grad()
def test_recorded_cold_start_is_bit_identical(tiny):
    """With CUDA graphs the cold start is recorded too (the same eager kernels): in the deployed precision (bf16,
    `warmup`) tokens, cache and the first outputs equal an eager streamer's start bit for bit, and so do the following
    ticks to the steady graph's own rounding."""
    m = copy.deepcopy(tiny).warmup(DEV)
    v = torch.randn(1, 3, 30, 64, 64, device=DEV).bfloat16()
    g, e = m.streamer(cuda_graph=True), m.streamer()
    og, oe = g.start(v[:, :, :16]), e.start(v[:, :, :16])
    assert g._start_graph is not None
    assert torch.equal(g.tokens, e.tokens) and torch.equal(g.fk, e.fk) and torch.equal(g.fv, e.fv)
    assert torch.equal(og.risk_logit, oe.risk_logit) and torch.equal(og.trajectory_xy, oe.trajectory_xy)
    g.reset(); e.reset()                                       # a second stream replays the recorded start
    g.start(v[:, :, 2:18]); e.start(v[:, :, 2:18])
    assert torch.equal(g.tokens, e.tokens)
    for t in range(9, 15):                                     # the steady graph itself is equal to float rounding,
        g.step(v[:, :, 2 * t:2 * t + 2]); e.step(v[:, :, 2 * t:2 * t + 2])   # as before (test_graph_equals_eager_fp32)
        assert rel(g.tokens, e.tokens) < 2e-2


def test_frame_ring_pinned_upload_is_bit_identical():
    """The pinned double-buffered upload (torch host copy, side-stream copy, per-buffer events) stores exactly what the
    plain preprocessing of the same frames does, across many pushes reusing both buffers."""
    from badas3.processing_badas3 import FrameRing, preprocess_frame_gpu
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(9)]
    ring = FrameRing("cuda", num_frames=4, image_size=64)
    for i, f in enumerate(frames):
        buf = ring.push(f)
        ref = preprocess_frame_gpu(torch.from_numpy(f).cuda(), "cuda", True, 64, ring.image_mean, ring.image_std,
                                   torch.float32, "area")
        assert torch.equal(buf[0, :, -1], ref), i
    torch.cuda.synchronize()


@pytest.mark.skipif(not B31, reason="needs a streaming checkpoint, not part of this release (BADAS31_MODEL)")
def test_real_badas31_automodel_loads_the_checkpoint_encoder():
    """The released checkpoint through AutoModel / BADAS3Model.from_pretrained: a BADAS31Model whose encoder digest equals
    the digest of the checkpoint's model.safetensors (3.13.0 built a BADAS-3.0 model with a random encoder)."""
    from test_badas31 import assert_autoloads_badas31
    assert_autoloads_badas31(B31)


def _tiny_long_ego():
    """A tiny model, a 3-member MotionStream ensemble on the GPU (graphed) and the same ensemble on the CPU (eager)."""
    from badas3.motionstream import LongEgoPose, MotionStream, MotionStreamEnsemble
    from test_badas31 import tiny_config
    torch.manual_seed(0)
    m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).to(DEV).eval()
    cfg = {"d": 32, "layers": 2, "heads": 4, "W": 12, "gru_hid": 24, "gru_layers": 2, "feat_dim": 96}
    members = []
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        mm = MotionStream(cfg).eval()
        for p in mm.parameters():
            p.add_(0.05 * torch.randn_like(p))
        members.append(mm)
    ego_g = LongEgoPose(MotionStreamEnsemble(members).to(DEV).eval(), m)
    ego_e = LongEgoPose(MotionStreamEnsemble([copy.deepcopy(x) for x in members]).eval(), None)
    return m, ego_g, ego_e


@torch.no_grad()
def test_long_ego_history_growth_with_after_keeps_every_tick():
    """Regression: with push(after=) the side stream waited only on `after`, so when the history buffer grew, the
    zero-fill and copy queued on the current stream could land after the side stream wrote the new row (the tick's
    increment silently became 0). Forced here: a tiny buffer (it grows at ticks 2, 4, 8, ...) and the current stream
    kept busy after `after` is recorded. Every tick must equal the eager reference."""
    from badas3.motionstream import tick_features
    m, ego_g, ego_e = _tiny_long_ego()
    ego_g.state.history.buf = torch.zeros(2, 1, 6, device=DEV)
    s = m.streamer()
    x = torch.randn(1, 3, 80, 64, 64, device=DEV)
    s.start(x[:, :, :16])
    cur = torch.cuda.current_stream()
    for t in range(7, 40):
        if t > 7:
            s.step(x[:, :, 2 * t:2 * t + 2])
        f = tick_features(m, s.tokens)
        ev = torch.cuda.Event()
        ev.record(cur)                                   # the tokens are final here
        torch.cuda._sleep(20_000_000)                    # the current stream stays busy (as with the heads)
        ego_g.push(s.tokens, after=ev)
        ego_g.fence()
        ego_e.push_features({k: v.cpu() for k, v in f.items()})
    R = torch.stack(ego_g.state.R, 1).cpu()
    assert ego_g.state.ticks == ego_e.state.ticks == 17 and bool((R.abs().sum(-1) > 0).all())
    assert np.allclose(ego_g.past_path(), ego_e.past_path(), atol=1e-4)


@torch.no_grad()
def test_long_ego_push_features_does_not_overwrite_a_running_tick():
    """Regression: without `after`, the static input was overwritten on the current stream while the previous tick's
    replay (side stream) could still be reading it. Forced here: the side stream kept busy before each tick, then
    push_features called back to back. Every tick must equal the eager reference."""
    from badas3.motionstream import tick_features
    m, ego_g, ego_e = _tiny_long_ego()
    s = m.streamer()
    x = torch.randn(1, 3, 80, 64, 64, device=DEV)
    s.start(x[:, :, :16])
    feats = []
    for t in range(7, 40):
        if t > 7:
            s.step(x[:, :, 2 * t:2 * t + 2])
        feats.append(tick_features(m, s.tokens))
    ego_g.push_features(feats[0])                        # records the graph
    ego_e.push_features({k: v.cpu() for k, v in feats[0].items()})
    for f in feats[1:]:
        if ego_g._side is not None:
            with torch.cuda.stream(ego_g._side):
                torch.cuda._sleep(20_000_000)            # the previous replay is still pending
        ego_g.push_features(f)
        ego_e.push_features({k: v.cpu() for k, v in f.items()})
    assert ego_g.state.ticks == ego_e.state.ticks
    assert np.allclose(ego_g.past_path(), ego_e.past_path(), atol=1e-4)


@torch.no_grad()
def test_two_sessions_in_one_process_equal_one_session():
    """Two compiled, graphed sessions in one process, fed alternately (their graphs replay concurrently), give each
    stream exactly what a single session gives. torch.cuda.Stream() hands out a pool of 32 streams per device in turn,
    so without dedicated streams the second session's graphs could be recorded on the same streams (and cuBLAS
    workspaces) as the first's; the pool is rotated here so that they would."""
    from badas3.streaming import StreamingSession
    from test_badas31 import tiny_config
    torch.manual_seed(0)
    m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).to(DEV).eval()
    m.warmup(DEV)
    rng = np.random.default_rng(0)
    clips = [[rng.integers(0, 255, (72, 128, 3), dtype=np.uint8) for _ in range(40)] for _ in range(2)]

    def run(sessions, order):
        outs = {i: [] for i in range(len(sessions))}
        for k in range(40):
            for i in order:
                st = sessions[i].push_frame(clips[i][k], (k + 1) / 8)
                if st is not None:
                    o = st.output
                    outs[i].append(torch.cat([o.risk_logit.float(), o.trajectory_logits.float().flatten(),
                                              o.pose_xy.float().flatten(), o.speed_mps.float()]).cpu())
        return outs
    one = run([StreamingSession(m, m.config, compile=True, long_ego=False)], [0])[0]
    a = StreamingSession(m, m.config, compile=True, long_ego=False)
    _ = [torch.cuda.Stream() for _ in range(27)]             # rotate the stream pool
    b = StreamingSession(m, m.config, compile=True, long_ego=False)
    both = run([a, b], [0, 1])
    assert len(both[0]) == len(one) > 0
    assert all(torch.equal(x, y) for x, y in zip(both[0], one))


def test_compile_options_rule():
    """Review finding 3: the streamer's compile options: inductor's deterministic mode where it exists, else the
    no-autotuning fallback (only options the installed inductor has); mode and options together are refused."""
    import torch._inductor.config as ic
    from badas3.streaming31 import compile_options
    o = compile_options()
    if hasattr(ic, "deterministic"):
        assert o == {"deterministic": True}
    else:
        assert o.get("triton.autotune_pointwise") is False
    s = BADAS31Model.from_badas3(BADAS3Model(__import__("test_badas31").tiny_config()).eval()).streamer()
    with pytest.raises(ValueError, match="not both"):
        s.compile(mode="default", options={"deterministic": True})


_TEARDOWN = r'''
import gc, sys
sys.path.insert(0, "tests")
import numpy as np, torch
from badas3 import BADAS3Model, BADAS31Model
from badas3.processing_badas3 import FrameRing
from badas3.streaming import StreamingSession
from test_badas31 import tiny_config
rng = np.random.default_rng(0)
frames = [rng.integers(0, 255, (72, 128, 3), dtype=np.uint8) for _ in range(40)]
for _ in range(3):                                  # one graphed ring in a reference cycle
    r = FrameRing("cuda", 16, 64, cuda_graph=True)
    for f in frames:
        r.push(f)
    r.me = r
    del r
    gc.collect()
torch.manual_seed(0)
m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).to("cuda").eval().warmup("cuda")
for _ in range(3):                                  # two compiled sessions referencing each other
    a = StreamingSession(m, m.config, compile=True, long_ego=False)
    b = StreamingSession(m, m.config, compile=True, long_ego=False)
    a.other, b.other = b, a
    for k, f in enumerate(frames):
        a.push_frame(f, (k + 1) / 8)
        b.push_frame(f, (k + 1) / 8)
    del a, b
    gc.collect()
keep = FrameRing("cuda", 16, 64, cuda_graph=True)   # alive at exit
for f in frames:
    keep.push(f)
print("TEARDOWN-OK", flush=True)
'''


def test_teardown_in_reference_cycles_and_at_exit():
    """Regression (3.13.1-rc1): dedicated streams were destroyed by a finaliser; collected in a reference cycle, a graphed
    FrameRing's stream could be destroyed before its pinned staging buffers, whose release records an event on it (a
    segfault), and at exit torch warned "Failed to record an event while freeing a pinned host block". Streams are now
    recycled, never destroyed."""
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = subprocess.run([sys.executable, "-c", _TEARDOWN], cwd=root, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "TEARDOWN-OK" in p.stdout
    assert "Failed to record an event" not in p.stderr


def test_new_stream_recycles_handles():
    import gc
    from badas3._streams import _FREE, new_stream
    s = new_stream(DEV)
    h, idx = s.cuda_stream, s.device.index
    del s
    gc.collect()
    free = list(_FREE.get(idx, []))
    assert h in free                                   # returned to the free list, not destroyed
    t = new_stream(DEV)
    assert t.cuda_stream in free                       # a new stream reuses a returned handle
    u = new_stream(DEV)
    assert u.cuda_stream != t.cuda_stream             # live streams stay distinct


_CAPTURE_GC = r'''
import gc, os, sys
import numpy as np, torch
from badas3 import BADAS31Model
from badas3.streaming import StreamingSession
m = BADAS31Model.from_pretrained(os.environ["BADAS31_MODEL"]).warmup("cuda")
rng = np.random.default_rng(1)
frames = [rng.integers(0, 255, (660, 1584, 3), dtype=np.uint8) for _ in range(20)]
gc.set_threshold(1, 1, 1)                           # a collection at almost every allocation: during every capture
for _ in range(8):                                  # a new session per stream, its streamer and rings captured again
    s = StreamingSession(m, m.config, compile=True, long_ego=False)
    for k, f in enumerate(frames):
        s.push_frame(f, (k + 1) / 8)
print("CAPTURE-GC-OK", flush=True)
'''


@pytest.mark.skipif(not B31, reason="needs a streaming checkpoint, not part of this release (BADAS31_MODEL)")
def test_graph_captures_survive_garbage_collection():
    """Regression (3.13.0 and 3.13.1-rc2): a cyclic collection during a CUDA graph capture freed an earlier session's
    objects, whose CUDA teardown invalidated the capture (cudaErrorStreamCaptureInvalidated / "Invalid stream capture
    status"); with collections forced at almost every allocation, 8 sessions in a row failed in 3 of 3 runs on rc2.
    Three runs, each in its own process."""
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for _ in range(3):
        p = subprocess.run([sys.executable, "-c", _CAPTURE_GC], cwd=root, capture_output=True, text=True, timeout=1800,
                           env={**os.environ, "BADAS31_MODEL": B31})
        assert p.returncode == 0 and "CAPTURE-GC-OK" in p.stdout, p.stderr[-3000:]


def test_graph_capture_restores_the_collector():
    import gc
    from badas3._streams import graph_capture
    assert gc.isenabled()
    x = torch.zeros(4, device=DEV)
    torch.cuda.synchronize()
    with graph_capture(torch.cuda.CUDAGraph()):
        assert not gc.isenabled()                       # off for the capture
        x.add_(1)
    assert gc.isenabled()
    with pytest.raises(RuntimeError, match="inside"):
        with graph_capture(torch.cuda.CUDAGraph()):
            x.add_(1)
            raise RuntimeError("inside the capture")
    assert gc.isenabled()                               # restored when the capture raises
    torch.cuda.synchronize()
    gc.disable()
    try:
        with graph_capture(torch.cuda.CUDAGraph()):
            x.add_(1)
        assert not gc.isenabled()                       # a caller's disabled collector stays disabled
    finally:
        gc.enable()


def test_a_dropped_compiled_streamer_needs_no_collector():
    """The compiled head pieces are stored unbound: a dropped compiled, graphed streamer is freed by reference counting
    (it was in a reference cycle, freed only by the cyclic collector at some later time)."""
    import gc
    import weakref
    from test_badas31 import tiny_config
    torch.manual_seed(0)
    m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).to(DEV).eval().warmup(DEV)
    x = torch.randn(1, 3, 20, 64, 64, device=DEV, dtype=m.trunk.embed.weight.dtype)
    gc.disable()
    try:
        s = m.streamer(1, DEV, compile=True, cuda_graph=True)
        s.start(x[:, :, :16])
        s.step(x[:, :, 16:18])
        r = weakref.ref(s)
        del s
        assert r() is None
    finally:
        gc.enable()


_CAPTURE_THREAD = r'''
import sys, threading
sys.path.insert(0, "tests")
import numpy as np, torch
from badas3 import BADAS3Model, BADAS31Model
from badas3.streaming import StreamingSession
from test_badas31 import tiny_config
torch.manual_seed(0)
m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).to("cuda").eval().warmup("cuda")
rng = np.random.default_rng(1)
frames = [rng.integers(0, 255, (72, 128, 3), dtype=np.uint8) for _ in range(20)]
stop = False
def worker():                                       # another thread: CUDA work with a host synchronisation, nonstop
    s = torch.cuda.Stream()
    while not stop:
        with torch.cuda.stream(s):
            float(torch.randn(1 << 16, device="cuda").sum())
th = threading.Thread(target=worker, daemon=True)
th.start()
try:
    for _ in range(6):                              # every session records its graphs while the thread runs
        sess = StreamingSession(m, m.config, compile=True, long_ego=False)
        for k, f in enumerate(frames):
            sess.push_frame(f, (k + 1) / 8)
finally:
    stop = True
    th.join()
print("THREAD-SYNC-OK", flush=True)
'''


def test_graph_captures_survive_another_threads_cuda_syncs():
    """Regression: in CUDA's default "global" capture mode, another thread's host-synchronising CUDA work during a
    capture invalidated it ("operation not permitted when stream is capturing"; 3 of 3 runs before the fix). Captures
    now run in thread-local mode. Three runs, each in its own process."""
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for _ in range(3):
        p = subprocess.run([sys.executable, "-c", _CAPTURE_THREAD], cwd=root, capture_output=True, text=True, timeout=900)
        assert p.returncode == 0 and "THREAD-SYNC-OK" in p.stdout, p.stderr[-3000:]
