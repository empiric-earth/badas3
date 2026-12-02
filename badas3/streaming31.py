"""The deployed BADAS-3.1 runtime: the active-block stream with static buffers, a ring cache and one CUDA graph per tick.

    model = BADAS31Model.from_pretrained("<a BADAS-3.1 checkpoint directory>").warmup("cuda")
    stream = model.streamer(compile=True, cuda_graph=True)      # or ActiveBlockStreamer(model)
    out = stream.start(frames16)      # (B, 3, 16, S, S) normalised: the cold-start window (tick 7), a BADAS3Output
    out = stream.step(frames2)        # (B, 3, 2, S, S): the next tubelet, a BADAS3Output
    stream.tokens                     # (B, 2048, 1408) the current window's tokens (a static buffer)

Per tick (A active tubelets, F = 8 - A frozen; see badas3/modeling_badas31.py): the newest tubelet is embedded, the A
active tubelets (their patch embeddings kept in `emb`) run through every block attending to the F frozen tubelets'
cached raw K / V, kept in a ring; the oldest active tubelet's K / V and final tokens then overwrite the oldest ring
entry (ring position `ptr`, a host int). Every index of a tick depends only on `ptr`, so each pointer value has its own
static layout (RoPE tables in ring order, slice writes) and, under CUDA graphs, its own recorded trunk graph (F graphs
sharing one memory pool): a tick has no index tensor and no host synchronisation. Every buffer is updated in place, so
the tick (trunk and, by default, the heads with the speed and K-way ranking) is recorded as CUDA graphs
(`enable_cuda_graph`), optionally of a `torch.compile`d fused block (`compile`). The heads run in pieces, each recorded
as a graph: phase A (pooled tokens, the pose and speed heads, the head speed and the pose decode,
`integrate_backward_device`: BADAS-3.0's integration on the GPU), the risk head, the trajectory head, the K-way ranking
and the finish (the release's risk offset and risk gate, `_finish`, with every output packed into one buffer: a tick's
output is one copy). Phase A, risk and trajectory run side by side on three streams after the trunk, each recorded on
its own capture stream (its own cuBLAS workspace). The heads are `BADAS3Model.heads` / `rank_modes` bit for bit; the
GPU pose decode differs from the host loop by float rounding (about 1e-6 m).

The cold start (`start`) is the "window" cold start: BADAS-3.0's bidirectional window forward over the first 8
tubelets, which also fills the ring with tubelets 1..F and the active embeddings with tubelets F..7.
"""
from __future__ import annotations

import functools
from typing import Optional

import torch
import torch.nn.functional as F

from .modeling_badas3 import BADAS3Output
from ._streams import graph_capture, new_stream
from .modeling_badas31 import WINDOW_TUBELETS


def _rope(t, c, s):
    """V-JEPA2 rotary on (..., N, hd) with tables (N, hd): adjacent pairs (-y2, y1) (StreamingViT.rope_apply)."""
    y1, y2 = t.unflatten(-1, (-1, 2)).unbind(-1)
    return t * c + torch.stack((-y2, y1), -1).flatten(-2) * s


def _layer(h, w1, b1, wqkv, bqkv, wp, bp, w2, b2, wf1, bf1, wf2, bf2, fk, fv, fc, fs, ac, asn, eps: float, H: int, n: int):
    """One block of the active block over [frozen cache, active] keys, written as plain tensor ops so that one
    `torch.compile(fullgraph)` serves every block (weights are arguments) and the cache rotation fuses with the
    concatenation. Same math as `Block.qkv_heads` + attention + `Block.finish`. Returns (h, raw k and v of the oldest
    active tubelet)."""
    B, N, D = h.shape
    hd = D // H
    qkv = F.linear(F.layer_norm(h, (D,), w1, b1, eps), wqkv, bqkv).view(B, N, 3, H, hd).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    K = torch.cat([_rope(fk, fc, fs), _rope(k, ac, asn)], 2)
    V = torch.cat([fv, v], 2)
    ctx = F.scaled_dot_product_attention(_rope(q, ac, asn), K, V)
    h = h + F.linear(ctx.transpose(1, 2).reshape(B, N, D), wp, bp)
    h = h + F.linear(F.gelu(F.linear(F.layer_norm(h, (D,), w2, b2, eps), wf1, bf1)), wf2, bf2)
    return h, k[:, :, :n], v[:, :, :n]


def compile_options() -> dict:
    """The streamer's torch.compile options (see `ActiveBlockStreamer.compile`): no kernel chosen by timing, so a compiled
    stream gives the same outputs in every process.
      torch >= 2.10   inductor's deterministic mode (no on-device benchmarking that affects numerics);
      older torch     no runtime autotuning of pointwise / reduction launch configurations
                      (`triton.autotune_pointwise` off) and no coalescing-driven extra reduction candidate
                      (`triton.coalesce_tiling_analysis` off): one configuration per kernel (read from torch 2.9's
                      heuristics, checked across processes on 2.9). An option the installed inductor lacks is left out,
                      with a warning that the compiled outputs may then differ between processes."""
    import warnings
    import torch._inductor.config as ic
    if hasattr(ic, "deterministic"):
        return {"deterministic": True}
    wanted = {"triton.autotune_pointwise": False, "triton.coalesce_tiling_analysis": False}
    have = {}
    for k, v in wanted.items():
        mod, name = ic, k
        if "." in k:
            sub, name = k.split(".", 1)
            mod = getattr(ic, sub, None)
        if mod is not None and hasattr(mod, name):
            have[k] = v
    if len(have) < len(wanted):
        warnings.warn(f"torch {torch.__version__}: inductor lacks {sorted(set(wanted) - set(have))}; the compiled "
                      f"BADAS-3.1 stream may give slightly different outputs in different processes (torch >= 2.10 "
                      f"is deterministic)", RuntimeWarning, stacklevel=3)
    return have


_FIELDS = ("pooled_tokens", "trajectory_logits", "trajectory_base_logits", "trajectory_controls", "trajectory_xy",
           "pose_controls", "pose_xy", "speed_mps", "risk_logit")


def integrate_backward_device(a: torch.Tensor, kappa: torch.Tensor, v0: torch.Tensor, dt: float) -> torch.Tensor:
    """`modeling_badas3.integrate_backward`'s arithmetic on the tensors' own device, graph-safe: a, kappa (B, T), v0 (B,)
    -> (B, T + 1, 2), row T = the anchor. On the GPU the cos / sin differ from the host loop by float rounding (pose
    within about 1e-6 m; tests/test_badas31_gpu.py); on the CPU it is the host loop's arithmetic."""
    a, k = a.float(), kappa.float()
    v = v0.float().reshape(-1)
    B, T = a.shape
    x = torch.zeros_like(v)
    y = torch.zeros_like(v)
    psi = torch.zeros_like(v)
    out = [torch.stack([x, y], -1)]
    for t in range(T - 1, -1, -1):
        x = x - v * torch.cos(psi) * dt
        y = y - v * torch.sin(psi) * dt
        psi = psi - v * k[:, t] * dt
        v = (v - a[:, t] * dt).clamp_min(0.0)
        out.append(torch.stack([x, y], -1))
    return torch.stack(out[::-1], 1)


class ActiveBlockStreamer:
    """`batch_size` streams of a BADAS31Model that start together. Buffers live on `device` (default: the trunk's) in
    the trunk's dtype; the heads run in their own dtype (fp32 after `BADAS31Model.warmup`)."""

    def __init__(self, model, batch_size: int = 1, device=None):
        tr = model.trunk
        self.m, self.tr = model, tr
        self.A = int(model.active)
        self.F = WINDOW_TUBELETS - self.A
        self.B = int(batch_size)
        p = tr.embed.weight
        self.dev = torch.device(device) if device is not None else p.device
        self.dt = p.dtype
        self.n, self.D, self.H, self.L = tr.n, tr.D, tr.H, len(tr.blocks)
        self.hd = tr.D // tr.H
        n, Fz, B, dt, dev = self.n, self.F, self.B, self.dt, self.dev
        cs, ss = zip(*(tr.rope_tables(s, dt, dev) for s in range(WINDOW_TUBELETS)))
        self.rcos, self.rsin = torch.stack(cs), torch.stack(ss)                         # (8, n, hd) per window slot
        z = lambda *s: torch.zeros(*s, device=dev, dtype=dt)                            # noqa: E731
        S = int(model.config.image_size)
        self.frames = z(B, 3, model.frames_per_step, S, S)                              # input buffer (normalised)
        self.emb = z(B, self.A * n, self.D)                                             # active patch embeddings
        self.fk = z(self.L, B, self.H, Fz * n, self.hd)                                 # frozen raw K / V ring
        self.fv = z(self.L, B, self.H, Fz * n, self.hd)
        self.ftok = z(B, Fz * n, self.D)                                                # frozen final tokens ring
        self.tokens = z(B, WINDOW_TUBELETS * n, self.D)                                 # the window's tokens (output)
        self.W = [(b.norm1.weight, b.norm1.bias, b.qkv.weight, b.qkv.bias, b.proj.weight, b.proj.bias, b.norm2.weight,
                   b.norm2.bias, b.fc1.weight, b.fc1.bias, b.fc2.weight, b.fc2.bias) for b in tr.blocks]
        self.eps = float(tr.blocks[0].norm1.eps)
        self._layer = _layer
        self._compiled = {}          # compiled head pieces, unbound (empty: eager). No bound method is stored on self:
        self.graph = None            # `compile`: a discarded eager streamer frees its buffers at once
        self._graphs = None          # the head pieces' graphs (`capture`)
        self._start_graph = None     # the recorded cold start (`_capture_start`)
        self._frames16 = None
        self.raw = None              # the heads' raw outputs of the last tick (static buffers under a CUDA graph)
        self._graph_out = None       # the recorded tick's raw head outputs
        self._packed = self._fired = self._layout = None    # the recorded finish piece's outputs (`_pack`)
        self._cap = None             # capture streams (`_capture_streams`)
        self._graph_wanted = False
        self._pool = None            # the memory pool the per-pointer trunk graphs share (never replayed concurrently)
        # the ring pointer q (the ring position of the oldest frozen tubelet, the one this tick overwrites) is a host
        # int; everything that depends on it is laid out per value here, so a tick needs no index tensor: the frozen
        # tubelets' RoPE tables in ring order (ring position p sits at window slot (p - q) mod F) and the active ones
        self._fcs = [self.rcos[[(p - q) % Fz for p in range(Fz)]].reshape(Fz * n, -1) for q in range(Fz)]
        self._fss = [self.rsin[[(p - q) % Fz for p in range(Fz)]].reshape(Fz * n, -1) for q in range(Fz)]
        self._ac = self.rcos[Fz:].reshape(self.A * n, -1)
        self._as = self.rsin[Fz:].reshape(self.A * n, -1)
        self._ev_a = torch.cuda.Event() if dev.type == "cuda" else None                 # phase A done (graph join)
        self.ptr = 0
        self.t = -1                  # index of the newest tubelet (7 after `start`)

    @property
    def started(self) -> bool:
        return self.t >= WINDOW_TUBELETS - 1

    def reset(self) -> None:
        """Forget the stream (the next call must be `start`). Buffers and a recorded graph are kept."""
        self.t = -1
        self._set_ptr(0)

    # ------------------------------------------------------------------ heads, in two phases
    def _heads_a(self, tokens):
        """Phase A: the pooled tokens, the pose and speed heads and the head speed (`BADAS3Model.heads` /
        `speed_from_head`, the same modules on the same tokens), and the pose decode on the device."""
        base = self.m.base
        with self.m.heads_autocast(self.dev.type):                                     # the heads' precision
            pooled = base.pool(tokens.to(self.m._head_dtype()))
            sr = base.speed_head(pooled).float()
            pc = base.pose_head(pooled).float()
        v = base.speed_from_head(sr)
        pose_xy = integrate_backward_device(pc[:, 0], pc[:, 1], v, float(self.m.config.dt))
        return {"pooled_tokens": pooled.float(), "pose_controls": pc, "speed_raw": sr, "speed_mps": v, "pose_xy": pose_xy}

    def _heads_traj(self, tokens):
        """The trajectory head (its K candidates and the head's own classifier)."""
        with self.m.heads_autocast(self.dev.type):
            base_logits, controls, feats = self.m.base.trajectory_head(tokens.to(self.m._head_dtype()), None)
        return {"trajectory_base_logits": base_logits.float(), "trajectory_controls": controls.float(),
                "trajectory_features": feats.float()}

    def _heads_risk(self, tokens):
        with self.m.heads_autocast(self.dev.type):
            return {"risk_logit": self.m.base.risk_head(tokens.to(self.m._head_dtype())).float()}

    def _heads_rank(self, a, risk, traj):
        """The K-way ranking of the candidates integrated with the head speed (`BADAS3Model.rank_modes`)."""
        h = {**a, **traj, **risk}
        with self.m.heads_autocast(self.dev.type):
            xy, logits = self.m.base.rank_modes(h, a["speed_mps"])
        return {**h, "trajectory_xy": xy.float(), "trajectory_logits": logits.float()}

    def _post_fn(self, tokens):
        """The eager reference of a tick's heads on `tokens`: phase A, then the risk and trajectory heads and the ranking
        (= `BADAS3Model.heads`, the head speed and `rank_modes`; tests/test_badas31.py), with the pose decode on the
        device. The tick itself runs the same pieces through `_fn` (compiled when the streamer is)."""
        return self._heads_rank(self._heads_a(tokens), self._heads_risk(tokens), self._heads_traj(tokens))

    def _fn(self, name):
        c = self._compiled.get(name)
        return functools.partial(c, self) if c is not None else getattr(self, "_heads_" + name)

    def _phase_a(self):
        return self._fn("a")(self.tokens)

    def _phase_b(self, a):
        return self._fn("rank")(a, self._fn("risk")(self.tokens), self._fn("traj")(self.tokens))

    def _finish(self, raw, gate: bool = True):
        """The release's post-processing of the raw heads, graph-safe: the stream's risk logit offset, the probability
        and (`gate`, when the release has one) the risk gate on the K-way logits. -> the output tensors by name
        (`_FIELDS`, with `risk_prob`; `trajectory_logits_gated` and `risk_gate_fired` with the gate). The same arithmetic
        as `BADAS31Model.apply_risk_offset` + `apply_risk_gate` (badas3.multiview)."""
        m = self.m
        out = {k: raw[k] for k in _FIELDS}
        rl = raw["risk_logit"]
        b = m.release.risk.offset("st")
        if b:
            rl = rl + b
        out["risk_logit"] = rl
        out["risk_prob"] = torch.sigmoid(rl)
        gs = m.release.risk_gate
        if gate and gs is not None:
            from .multiview import risk_gate
            out["trajectory_logits_gated"], out["risk_gate_fired"] = risk_gate(
                raw["trajectory_logits"], raw["trajectory_controls"], raw["speed_mps"], rl, gs.threshold, gs.t_brake_s,
                float(m.config.dt))
        return out

    def _pack(self, fin) -> None:
        """Lay the recorded finish piece's float outputs out in one static buffer (`_packed`, recorded in the graph):
        a tick's output is then one copy of it (`_unpack`) instead of one copy per field."""
        names = [k for k, v in fin.items() if v.dtype == torch.float32]
        self._layout, o = [], 0
        for k in names:
            n = fin[k].numel()
            self._layout.append((k, o, n, tuple(fin[k].shape)))
            o += n
        return torch.cat([fin[k].reshape(-1) for k in names])

    def _unpack(self) -> dict:
        p = self._packed.clone()
        out = {k: p[o:o + n].view(shape) for k, o, n, shape in self._layout}
        if self._fired is not None:
            out["risk_gate_fired"] = self._fired.clone()
        return out

    def _output(self, raw, speed_source=None, speed_mps=None, past_pose=None, gate: bool = True) -> BADAS3Output:
        """The tick's BADAS3Output. With the head speed (the default) from the raw heads of the tick (the recorded finish
        piece under a CUDA graph: one copy of its packed outputs); any other speed source, a sensor speed or an ego
        history re-runs the heads on the window tokens (`from_tokens`)."""
        src = speed_source or self.m.config.speed_default_source
        if raw is None or src != "head" or speed_mps is not None or past_pose is not None:
            kw = {"speed_source": speed_source, "speed_mps": speed_mps, "past_pose": past_pose}
            return self.m.from_tokens(self.tokens.clone(), mode="st", gate=gate, **{k: v for k, v in kw.items() if v is not None})
        fin = self._unpack() if raw is self._graph_out and self._graph_out is not None else self._finish(raw, gate)
        v = fin["speed_mps"]
        gated = gate and "trajectory_logits_gated" in fin
        out = BADAS3Output(pooled_tokens=fin["pooled_tokens"],
                           trajectory_logits=fin["trajectory_logits_gated"] if gated else fin["trajectory_logits"],
                           trajectory_base_logits=fin["trajectory_base_logits"], trajectory_controls=fin["trajectory_controls"],
                           trajectory_xy=fin["trajectory_xy"], pose_controls=fin["pose_controls"], pose_xy=fin["pose_xy"],
                           speed_head_mps=v, speed_mps=v, risk_logit=fin["risk_logit"], risk_prob=fin["risk_prob"])
        if gated:
            out.risk_gate_fired = fin["risk_gate_fired"]
        return out

    # ------------------------------------------------------------------ ring bookkeeping (before each tick)
    def _set_ptr(self, ptr: int) -> None:
        self.ptr = ptr % self.F                                                         # the oldest frozen = slot 0

    # ------------------------------------------------------------------ the tick (graph body: no host syncs)
    def _trunk_tick(self, q: Optional[int] = None) -> None:
        """One tick of the trunk at ring pointer q (default: the stream's): the new tubelet embedded, the active block
        through every layer over [frozen ring, active], the oldest active tubelet's K / V and final tokens written
        over ring position q, the window's tokens into `tokens`. Every index is static for a given q."""
        tr, n, Fz, B = self.tr, self.n, self.F, self.B
        q = self.ptr if q is None else q
        new = tr.embed_tubelets(self.frames)                                            # (B, n, D)
        h = torch.cat([self.emb[:, n:], new], 1)
        self.emb.copy_(h)
        # the window's frozen tokens in slot order (slot j = ring position (j + q) mod F), read before this tick
        # overwrites position q
        self.tokens[:, :(Fz - q) * n].copy_(self.ftok[:, q * n:])
        if q:
            self.tokens[:, (Fz - q) * n:Fz * n].copy_(self.ftok[:, :q * n])
        w = slice(q * n, (q + 1) * n)                                                   # ring position q
        for l in range(self.L):
            h, k, v = self._layer(h, *self.W[l], self.fk[l], self.fv[l], self._fcs[q], self._fss[q], self._ac, self._as,
                                  self.eps, self.H, n)
            self.fk[l][:, :, w].copy_(k)                                                # the oldest active tubelet
            self.fv[l][:, :, w].copy_(v)
        h = tr.norm(h)
        self.tokens[:, Fz * n:].copy_(h)
        self.ftok[:, w].copy_(h[:, :n])

    def _tick(self, heads: bool = True):
        """One eager tick: the trunk, then the heads -> the raw heads."""
        self._trunk_tick()
        return self._heads() if heads else None

    def _heads(self):
        """The raw heads of the window in `tokens` (phase A, then risk, trajectory and the ranking), not recorded."""
        return self._phase_b(self._phase_a())

    # ------------------------------------------------------------------ cold start
    @torch.no_grad()
    def start(self, frames16: torch.Tensor, heads: bool = True, **output_kwargs) -> Optional[BADAS3Output]:
        """frames16 (B, 3, 16, S, S) normalised: the first window (BADAS-3.0's window forward with this model's
        weights), tick 7. Fills the state and returns the window's BADAS3Output (None with heads=False)."""
        graphed = self._graph_wanted and self.dev.type == "cuda"
        if graphed:                                     # the cold start as its own CUDA graph: the same kernels
            if self._start_graph is None:
                self._capture_start()
            if self.graph is None:                      # recorded before the cold start fills every state buffer, so
                self._set_ptr(0)                        # recording needs no copy of the state (`capture`)
                self.capture(preserve=False)
            self._frames16.copy_(frames16)
            self._start_graph.replay()
        else:
            self._cold(frames16.to(self.dev, self.dt))
        self.t = WINDOW_TUBELETS - 1
        self._set_ptr(0)
        if not heads:
            return None
        if self._graphs is not None:                    # the recorded head pieces read the window tokens just written
            self._replay_heads()
            self.raw = self._graph_out
        else:
            self.raw = self._heads()
        return self._output(self.raw, **output_kwargs)

    def _cold(self, frames16: torch.Tensor, pos=None) -> None:
        """The window cold start into the buffers: BADAS-3.0's window forward over the first 8 tubelets."""
        tr, n, Fz = self.tr, self.n, self.F
        emb = tr.embed_tubelets(frames16)                                               # (B, 8 n, D)
        tok = tr(emb, keep_kv=slice(n, (Fz + 1) * n), pos=pos, kv_out=(self.fk, self.fv))   # ring = tubelets 1..F
        self.emb.copy_(emb[:, Fz * n:])                                                 # active = tubelets F..7
        self.ftok.copy_(tok[:, n:(Fz + 1) * n])
        self.tokens.copy_(tok)

    def _capture_start(self, warm: int = 2) -> None:
        """Record the cold start (embedding, the window forward, the buffer fills) as a CUDA graph over a static input:
        the eager kernels without their launch overhead, so the first output is bit-identical to the eager start."""
        S = int(self.m.config.image_size)
        self._frames16 = torch.zeros(self.B, 3, 2 * WINDOW_TUBELETS, S, S, device=self.dev, dtype=self.dt)
        pos = self._pos8 = self.tr._pos(torch.arange(WINDOW_TUBELETS), self.dev)     # kept alive: the graph reads it
        s = new_stream(self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(warm):
                self._cold(self._frames16, pos)
        torch.cuda.current_stream(self.dev).wait_stream(s)
        self._start_graph = torch.cuda.CUDAGraph()
        # the trunk's memory pool: the cold start and the per-pointer trunk graphs never run concurrently and write only
        # the static buffers, so their intermediates can share one pool
        with graph_capture(self._start_graph, pool=self._pool, stream=self._capture_streams()["main"]), torch.no_grad():
            self._cold(self._frames16, pos)
        self._pool = self._start_graph.pool()

    # ------------------------------------------------------------------ steady state
    @torch.no_grad()
    def step(self, frames2: torch.Tensor, heads: bool = True, **output_kwargs) -> Optional[BADAS3Output]:
        """frames2 (B, 3, 2, S, S) normalised: the next tubelet. Returns the new window's BADAS3Output (None with
        heads=False; the tokens are in `self.tokens` either way). `output_kwargs`: speed_source, speed_mps, past_pose
        as `BADAS3Model.forward`."""
        if not self.started:
            raise RuntimeError("step() before start(): the stream begins with a 16-frame window")
        self.frames.copy_(frames2)
        if self.graph is not None:
            self._replay()
            raw = self._graph_out
        else:
            raw = self._tick(heads)
        self.raw = raw
        self._set_ptr(self.ptr + 1)
        self.t += 1
        return self._output(raw, **output_kwargs) if heads else None

    def compile(self, mode: Optional[str] = None, heads: bool = True, options: Optional[dict] = None) -> "ActiveBlockStreamer":
        """torch.compile the fused block once (every block shares it) and each head piece; the tick itself stays Python
        so its in-place ring writes are plain ops inside the manual CUDA graphs (no inductor cudagraphs).

        Default: `compile_options()`, no kernel chosen by timing (inductor's deterministic mode on torch >= 2.10), so a
        compiled stream gives the same outputs in every process. `mode` (e.g. "max-autotune-no-cudagraphs", the 3.13.0
        default) or `options` override it; max-autotune and the default mode's runtime kernel autotuning pick kernels by
        timing in each process, so their outputs differ between processes (unless the inductor cache is shared)."""
        if mode is not None and options is not None:
            raise ValueError("compile: give mode or options, not both (torch.compile accepts one of them)")
        kw = {"mode": mode} if mode is not None else {"options": dict(compile_options() if options is None else options)}
        self._layer = torch.compile(_layer, dynamic=False, fullgraph=True, **kw)
        if heads:   # the compiled functions are stored unbound: a bound one would keep a reference cycle to the streamer
            for name in ("a", "risk", "traj", "rank"):        # (freed only by the cyclic collector, at any later time)
                self._compiled[name] = torch.compile(getattr(type(self), "_heads_" + name), dynamic=False, **kw)
        return self

    def _replay(self) -> None:
        """One recorded tick. The head pieces that do not depend on each other run on three streams (the GPU is far
        from busy with one head at batch 1): after the trunk, phase A (pose / speed and the pose decode), the risk head and the trajectory head run side by side; the ranking
        joins them. Same graphs, same kernels, same values as one stream."""
        self.graph[self.ptr].replay()                                                   # the trunk at this pointer
        self._replay_heads()

    @property
    def tokens_ready(self):
        """CUDA graphs: the event recorded right after the trunk wrote this tick's window tokens (before the heads), for
        work that reads only the tokens (MotionStream) to start beside the heads. None otherwise."""
        return self._ev_trunk if self._graphs is not None else None

    def _replay_heads(self) -> None:
        """The recorded head pieces on the window tokens: phase A and the risk head side by side with the trajectory
        head, then the ranking."""
        g, cur = self._graphs, torch.cuda.current_stream(self.dev)
        self._ev_trunk.record(cur)
        for st, gr, ev in ((self._s_a, g["a"], self._ev_a), (self._s_risk, g["risk"], self._ev_risk)):
            st.wait_event(self._ev_trunk)
            with torch.cuda.stream(st):
                gr.replay()
            ev.record(st)
        g["traj"].replay()
        cur.wait_event(self._ev_a)
        cur.wait_event(self._ev_risk)
        g["rank"].replay()
        g["finish"].replay()

    def _capture_streams(self) -> dict:
        if self._cap is None:
            self._cap = {k: new_stream(self.dev) for k in ("main", "a", "risk")}     # kept: their graphs live on
        return self._cap

    def enable_cuda_graph(self) -> "ActiveBlockStreamer":
        """Record the tick as CUDA graphs at the next `start` (or now, when the stream has started)."""
        if self.dev.type != "cuda":
            raise RuntimeError("CUDA graphs need the streamer on a CUDA device")
        self._graph_wanted = True
        if self.started and self.graph is None:
            self.capture()
        return self

    def capture(self, warm: int = 3, preserve: bool = True) -> "ActiveBlockStreamer":
        """Record one tick as CUDA graphs over the static buffers: the trunk (one graph per ring pointer), then the
        head pieces (phase A, the risk head, the trajectory head, the ranking, the finish; `_replay` runs the first
        three side by side). With `preserve` (a running stream) the state is saved and restored around the warm-up and
        capture ticks, so capturing does not advance the stream; `start` records before its cold start, which
        overwrites every state buffer, and skips that copy (the K / V ring is most of the streamer's memory)."""
        bufs = (self.emb, self.fk, self.fv, self.ftok, self.tokens)
        snap = [t.clone() for t in bufs] if preserve else None
        ptr = self.ptr
        s = new_stream(self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(warm):
                self._trunk_tick()
                self._heads()
        torch.cuda.current_stream(self.dev).wait_stream(s)
        trunk = [torch.cuda.CUDAGraph() for _ in range(self.F)]
        g = {k: torch.cuda.CUDAGraph() for k in ("a", "risk", "traj", "rank", "finish")}
        # pieces replayed side by side (phase A, the risk head, the trajectory head) are recorded on their own capture
        # streams: each then carries its own cuBLAS workspace (one shared capture stream bakes the same workspace into
        # every graph, which pieces running concurrently would both write)
        cap = self._capture_streams()
        with torch.no_grad():
            for q, gq in enumerate(trunk):          # one trunk graph per ring pointer, all in one memory pool
                with graph_capture(gq, pool=self._pool, stream=cap["main"]):
                    self._trunk_tick(q)
                self._pool = gq.pool()
            self.graph = trunk
            with graph_capture(g["a"], stream=cap["a"]):
                a = self._phase_a()
            with graph_capture(g["risk"], stream=cap["risk"]):
                r = self._fn("risk")(self.tokens)
            with graph_capture(g["traj"], stream=cap["main"]):
                tr = self._fn("traj")(self.tokens)
            with graph_capture(g["rank"], stream=cap["main"]):
                self._graph_out = self._fn("rank")(a, r, tr)
            with graph_capture(g["finish"], stream=cap["main"]):
                fin = self._finish(self._graph_out)
                self._packed = self._pack(fin)
                self._fired = fin.get("risk_gate_fired")
        self._graphs = g
        self._s_a, self._s_risk = new_stream(self.dev), new_stream(self.dev)
        self._ev_trunk, self._ev_risk = torch.cuda.Event(), torch.cuda.Event()
        torch.cuda.synchronize(self.dev)
        if snap is not None:
            for t, v in zip(bufs, snap):
                t.copy_(v)
            del snap
        self._set_ptr(ptr)
        # the warm-up ran on a side stream that is not used again: its cached blocks (and the state copy) would stay
        # reserved for nothing
        torch.cuda.empty_cache()
        return self

__all__ = ["ActiveBlockStreamer"]
