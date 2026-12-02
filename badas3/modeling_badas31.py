"""BADAS-3.1: BADAS-3.0's video model run as a stream, one 2-frame tubelet per tick, with an active-block K/V cache.

    from badas3 import BADAS31Model
    model = BADAS31Model.from_pretrained("<a BADAS-3.1 checkpoint directory>").warmup("cuda")      # trunk bf16, heads bf16 (release)
    stream = model.streamer()                                                       # one stream, batch 1
    out = stream.start(first_16_frames)          # (1, 3, 16, 256, 256) normalised: the first window, a BADAS3Output
    out = stream.step(next_2_frames)             # (1, 3, 2, 256, 256): every later tick, a BADAS3Output

The backbone is BADAS-3.0's ViT-g (40 blocks x 1408, 22 heads, 8 x 16 x 16 tokens per 16-frame window) and the heads are
BADAS-3.0's (`BADAS3Model.from_tokens`): every output has the same names, shapes and conventions as BADAS-3.0's. What
changes is how the window tokens are computed once the stream is running.

Active block (`config.b31["active"]` = A, 2 in the shipped model; F = 8 - A frozen tubelets):
  tick t (window = tubelets t-7 .. t, one tubelet = 2 frames = 256 tokens)
    active  tubelets t-A+1 .. t: recomputed through all 40 blocks from their patch embeddings, attending to each other
            and, at every block, to the cached raw keys / values of the F frozen tubelets (full attention over the
            8-tubelet window, as BADAS-3.0)
    frozen  tubelets t-7 .. t-A: per-block raw K / V and final tokens, cached when the tubelet left the active block
            (computed then with every frame up to that tick: no future frame is ever used)
  RoPE: every token is rotated at its slot in the current window (0..7), the window forward's positions; the cache
  holds raw K and rotates it when read.
Cold start (`config.b31["cold"]` = "window", the shipped model): the first 8 tubelets of a stream are one bidirectional
window, BADAS-3.0's window forward with this model's weights (the first output), which also seeds the cache.

Three ways to compute the same tokens:
  encode(16 frames)      the cold-start window alone (= the first output of a stream; the per-window harness rows)
  stream_windows(...)    many ticks in one batched pass (offline evaluation over a clip)
  streamer()             the deployed runtime: static buffers, a ring cache, optional torch.compile + one CUDA graph per
                         tick (badas3/streaming31.py); equal to `stream_windows` tick by tick (tests/test_badas31.py)

Checkpoint: `save_pretrained` writes config.json (a BADAS3Config with the "b31" field) and model.safetensors (the
trunk `trunk.*` and BADAS-3.0's heads `base.*`; no V-JEPA2 encoder copy). Research-only options of the training stack
(refresh, long context, prediction / latent memory, risk recency, the "block" cold start, A = 1) are not part of the
library: a config that asks for one is refused with a message.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configuration_badas3 import BADAS3Config
from .modeling_badas3 import BADAS3Model, BADAS3Output
from .release import ReleaseSpec, badas31_defaults

# The shipped BADAS-3.1 configuration (`config.b31`). "band" and "causal" describe how the trunk was trained before
# the active block (a causal banded stream); with A >= 2 and the window cold start neither changes any computation.
DEFAULT_B31 = {"active": 2, "cold": "window", "band": 8, "causal": True, "refresh": 0}
RESEARCH_ONLY = ("tickmem", "long_ctx", "risk_recency")
WINDOW_TUBELETS = 8


def b31_settings(config) -> Dict:
    """The validated `b31` field of a config: {"active": A, "cold": "window", ...}. Raises for anything the library does
    not run (module docstring)."""
    b = getattr(config, "b31", None)
    if not isinstance(b, dict):
        raise ValueError("not a BADAS-3.1 config: it has no 'b31' field (a BADAS-3.0 checkpoint loads with BADAS3Model)")
    extra = [k for k in RESEARCH_ONLY if b.get(k)]
    if extra:
        raise ValueError(f"b31 options {extra} belong to the research training stack and are not supported by the library")
    if int(b.get("refresh", 0) or 0):
        raise ValueError("b31.refresh (depth-hybrid streaming) is a research option, not supported by the library")
    A = int(b.get("active", 1) or 1)
    if not 2 <= A <= WINDOW_TUBELETS - 1:
        raise ValueError(f"b31.active = {A}: the library runs the active block with 2 <= A <= 7 (A = 1, the pure causal "
                         f"cache, is a research option)")
    cold = str(b.get("cold", "block"))
    if cold != "window":
        raise ValueError(f"b31.cold = {cold!r}: the library runs the 'window' cold start (BADAS-3.0's first window)")
    return {**DEFAULT_B31, **b, "active": A, "cold": cold}


def is_badas31_config(config_or_dict) -> bool:
    """True for a config (or config.json dict) that carries the BADAS-3.1 `b31` field."""
    b = config_or_dict.get("b31") if isinstance(config_or_dict, dict) else getattr(config_or_dict, "b31", None)
    return isinstance(b, dict)


# ============================================================================ trunk
class Block(nn.Module):
    """One pre-norm ViT block, fused qkv (BADAS-3.0's V-JEPA2 layer with query / key / value concatenated), exact GELU."""

    def __init__(self, D: int, H: int, mlp_ratio: float, eps: float):
        super().__init__()
        self.D, self.H = D, H
        self.norm1 = nn.LayerNorm(D, eps=eps)
        self.norm2 = nn.LayerNorm(D, eps=eps)
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        self.fc1 = nn.Linear(D, int(D * mlp_ratio))
        self.fc2 = nn.Linear(int(D * mlp_ratio), D)

    def qkv_heads(self, x: torch.Tensor):
        B, N, _ = x.shape
        hd = self.D // self.H
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        return (t.view(B, N, self.H, hd).transpose(1, 2) for t in (q, k, v))        # (B, H, N, hd)

    def finish(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        x = x + self.proj(ctx.transpose(1, 2).reshape(B, -1, self.D))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class StreamingViT(nn.Module):
    """BADAS-3.0's ViT-g with the patch Conv3d folded into a Linear over the flattened tubelet patch, so that tubelets
    can be embedded one at a time. `forward` is the bidirectional window forward (BADAS-3.0's encoder, to float
    rounding); the active-block stream reuses its blocks, embedding and RoPE."""

    def __init__(self, hidden: int, layers: int, heads: int, mlp_ratio: float, patch: int = 16, tubelet: int = 2,
                 in_chans: int = 3, eps: float = 1e-6, grid=(8, 16, 16)):
        super().__init__()
        self.D, self.H, self.patch, self.tubelet = hidden, heads, patch, tubelet
        self.T, self.gh, self.gw = (int(g) for g in grid)
        self.embed = nn.Linear(in_chans * tubelet * patch * patch, hidden)
        self.blocks = nn.ModuleList([Block(hidden, heads, mlp_ratio, eps) for _ in range(layers)])
        self.norm = nn.LayerNorm(hidden, eps=eps)
        hd = hidden // heads
        self.rope_dim = int(2 * ((hd // 3) // 2))                                     # per axis, as V-JEPA2

    @property
    def n(self) -> int:
        """Tokens per tubelet."""
        return self.gh * self.gw

    # ------------------------------------------------------------------ embedding
    def embed_tubelets(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T_frames, S, S) -> (B, T_frames // tubelet * gh * gw, D), tubelet-major, row-major."""
        B, C, Tf, Hh, Ww = x.shape
        p, tb = self.patch, self.tubelet
        x = x.reshape(B, C, Tf // tb, tb, Hh // p, p, Ww // p, p)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(B, (Tf // tb) * (Hh // p) * (Ww // p), C * tb * p * p)
        return self.embed(x)

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        """Raw frames (B, C, T, S, S) or already embedded tokens (B, N, D)."""
        if x.dim() == 3:
            return x
        if not torch.is_autocast_enabled(x.device.type):
            x = x.to(self.embed.weight.dtype)
        return self.embed_tubelets(x)

    # ------------------------------------------------------------------ rope
    def _pos(self, slots: torch.Tensor, device):
        """Frame / height / width ids of tubelet-major tokens, given each tubelet's window slot."""
        n = self.n
        ids = torch.arange(n, device=device)
        h = (ids // self.gw).repeat(len(slots))
        w = (ids % self.gw).repeat(len(slots))
        f = slots.to(device).repeat_interleave(n)
        return f, h, w

    def _rope(self, t: torch.Tensor, pos) -> torch.Tensor:
        """V-JEPA2's 3-D rotary embedding (transformers' own function) at positions `pos`."""
        from transformers.models.vjepa2.modeling_vjepa2 import rotate_queries_or_keys
        f, h, w = pos
        d = self.rope_dim
        parts = [rotate_queries_or_keys(t[..., 0:d], f), rotate_queries_or_keys(t[..., d:2 * d], h),
                 rotate_queries_or_keys(t[..., 2 * d:3 * d], w)]
        if 3 * d < t.size(-1):
            parts.append(t[..., 3 * d:])
        return torch.cat(parts, -1)

    def rope_tables(self, slot: int, dtype, device):
        """(cos, sin), each (n, hd): `_rope` of one tubelet at window slot `slot` as tables, so that
        `rope_apply(t, cos, sin)` equals `_rope(t, pos)` (same omega, angles and sin / cos in `dtype`)."""
        hd = self.D // self.H
        d = self.rope_dim
        cs, ss = [], []
        for p in self._pos(torch.tensor([int(slot)]), device):
            omega = torch.arange(d // 2, dtype=dtype, device=device)
            omega /= d / 2.0
            omega = 1.0 / 10000 ** omega
            freq = p.to(device).unsqueeze(-1) * omega
            cs.append(freq.cos().repeat(1, 2))
            ss.append(freq.sin().repeat(1, 2))
        N = cs[0].size(0)
        if 3 * d < hd:                                                                # pass-through tail: cos 1, sin 0
            cs.append(torch.ones(N, hd - 3 * d, dtype=cs[0].dtype, device=device))
            ss.append(torch.zeros(N, hd - 3 * d, dtype=ss[0].dtype, device=device))
        return torch.cat(cs, -1), torch.cat(ss, -1)

    @staticmethod
    def rope_apply(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """t (..., N, hd) rotated with tables (..., N, hd); adjacent pairs (-y2, y1), as V-JEPA2."""
        y1, y2 = t.unflatten(-1, (-1, 2)).unbind(-1)
        return t * cos + torch.stack((-y2, y1), -1).flatten(-2) * sin

    # ------------------------------------------------------------------ window forward
    def forward(self, x: torch.Tensor, keep_kv: Optional[slice] = None, pos=None, kv_out=None):
        """Bidirectional window forward over every tubelet of `x` (frames or embedded tokens) at slots 0..T-1 -> final
        tokens (B, N, D). With `keep_kv` (a token slice) also -> the raw K and V of those tokens at every block,
        (L, B, H, len, hd) each: the cache a stream starts from; with `kv_out` = (K, V) buffers of that shape they are
        written there block by block and only the tokens are returned (no per-block projection is kept alive and no
        stacked copy is made: the streamer's cold start). `pos`: the positions `_pos` gives, precomputed on the device
        (the same values; lets the forward be recorded as a CUDA graph)."""
        h = self._embed(x)
        T = h.size(1) // self.n
        if pos is None:
            pos = self._pos(torch.arange(T), h.device)
        ks, vs = [], []
        for i, blk in enumerate(self.blocks):
            q, k, v = blk.qkv_heads(h)
            if kv_out is not None:
                kv_out[0][i].copy_(k[:, :, keep_kv])
                kv_out[1][i].copy_(v[:, :, keep_kv])
            elif keep_kv is not None:
                ks.append(k[:, :, keep_kv])
                vs.append(v[:, :, keep_kv])
            h = blk.finish(h, F.scaled_dot_product_attention(self._rope(q, pos), self._rope(k, pos), v))
        h = self.norm(h)
        if keep_kv is None or kv_out is not None:
            return h
        return h, torch.stack(ks), torch.stack(vs)

    # ------------------------------------------------------------------ weights
    def load_hf_encoder_state(self, sd: Dict[str, torch.Tensor], prefix: str = "") -> list:
        """Load a transformers VJEPA2Encoder state dict (BADAS3Model.encoder); returns the keys left missing."""
        own = {}
        w = sd[prefix + "embeddings.patch_embeddings.proj.weight"]                    # (D, C, tb, p, p)
        own["embed.weight"] = w.reshape(w.size(0), -1)
        own["embed.bias"] = sd[prefix + "embeddings.patch_embeddings.proj.bias"]
        for i in range(len(self.blocks)):
            a, b = f"{prefix}layer.{i}.", f"blocks.{i}."
            for kind in ("weight", "bias"):
                own[b + "qkv." + kind] = torch.cat([sd[a + f"attention.{n}.{kind}"] for n in ("query", "key", "value")], 0)
                own[b + "proj." + kind] = sd[a + "attention.proj." + kind]
                own[b + "fc1." + kind] = sd[a + "mlp.fc1." + kind]
                own[b + "fc2." + kind] = sd[a + "mlp.fc2." + kind]
                own[b + "norm1." + kind] = sd[a + "norm1." + kind]
                own[b + "norm2." + kind] = sd[a + "norm2." + kind]
        own["norm.weight"] = sd[prefix + "layernorm.weight"]
        own["norm.bias"] = sd[prefix + "layernorm.bias"]
        return list(self.load_state_dict(own, strict=False).missing_keys)


class LongEgoUnavailable(RuntimeError):
    """The model's release ships no long-horizon ego component (release.long_ego is null)."""


def release_spec(config, b31: Dict) -> ReleaseSpec:
    """The config's release spec (badas3.release) over BADAS-3.1's defaults, checked against the architecture."""
    defaults = badas31_defaults(int(b31["active"]))
    defaults.selector = (config.trajectory or {}).get("selector") is not None
    defaults.presentation.input_px = int(config.image_size)
    spec = ReleaseSpec.from_config(config, defaults)
    st = spec.stream
    # `phases` is how many one-frame-offset instances of this same stream a deployment runs (1: 4 Hz, 2: 8 Hz, the
    # StreamingSession interleaves them); each instance is the architecture below, so only active / kv_tubelets are
    # checked against it (StreamSpec.validate bounds phases to 1..tubelet_frames)
    if (st.active, st.kv_tubelets) != (int(b31["active"]), WINDOW_TUBELETS - int(b31["active"])):
        raise ValueError(f"release.stream {st} does not match b31 (active {b31['active']}, window cold start)")
    if spec.selector != ((config.trajectory or {}).get("selector") is not None):
        raise ValueError(f"release.selector {spec.selector}, but the config {'has no' if spec.selector else 'has a'} selector")
    if spec.long_ego.family not in (None, "motionstream"):
        raise ValueError(f"release.long_ego.family {spec.long_ego.family!r}: BADAS-3.1's long-horizon ego is MotionStream "
                         f"(family 'motionstream'); the stitcher family is badas-3-edge's and is not part of this library")
    if spec.presentation.input_px != int(config.image_size):
        raise ValueError(f"release.presentation.input_px {spec.presentation.input_px} != image_size {config.image_size}")
    return spec


def trunk_from_config(config: BADAS3Config) -> StreamingViT:
    bb = config.backbone
    if bb.get("hidden_act", "gelu") != "gelu":
        raise ValueError(f"backbone hidden_act {bb.get('hidden_act')!r}: the BADAS-3.1 trunk implements the exact GELU")
    return StreamingViT(hidden=bb["hidden_size"], layers=bb["num_hidden_layers"], heads=bb["num_attention_heads"],
                        mlp_ratio=bb["mlp_ratio"], patch=bb["patch_size"], tubelet=bb["tubelet_size"],
                        in_chans=bb["in_chans"], eps=bb["layer_norm_eps"], grid=tuple(config.token_grid))


# ============================================================================ the active-block stream (batched form)
def _cold_window(tr: StreamingViT, A: int, h8: torch.Tensor):
    """The "window" cold start: patch embeddings of tubelets 0..7 (B, 8 n, D) -> (final tokens (B, 8 n, D), raw K and V
    (L, B, H, F n, hd) of tubelets 1..F at every block: the frozen cache the next tick reads)."""
    n, Fz = tr.n, WINDOW_TUBELETS - A
    return tr(h8, keep_kv=slice(n, (Fz + 1) * n))


def _block_ticks(tr: StreamingViT, A: int, E: torch.Tensor, state: Dict) -> torch.Tensor:
    """Advance a started stream by the Nb tubelets embedded in E (B, Nb n, D), all ticks in one batched pass; returns the
    window tokens of every tick, (B, Nb, 8 n, D), and updates `state` in place.

    At block l the frozen K / V of tubelet j is the block-l projection of tubelet j at position 0 of the active block
    of tick j + A - 1 (the tick it left the block), so the Nb active blocks of a call run in parallel: block i attends to
    the contiguous tubelet sequence [carried frozen F, in-call position-0 keys][i : i + F] plus its own A tubelets."""
    n, Fz, H, D = tr.n, WINDOW_TUBELETS - A, tr.H, tr.D
    hd = D // H
    B, N, _ = E.shape
    Nb = N // n
    dev = E.device
    dt = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else E.dtype
    embseq = torch.cat([state["emb"][:, (WINDOW_TUBELETS - (A - 1)) * n:].to(E.dtype), E], 1)   # last A-1, then new
    ia = torch.arange(Nb, device=dev)[:, None] + torch.arange(A, device=dev)[None]      # (Nb, A) tubelets of block i
    h = embseq.view(B, A - 1 + Nb, n, D)[:, ia].reshape(B, Nb * A * n, D)
    jc = torch.arange(Nb, device=dev)[:, None] + torch.arange(Fz, device=dev)[None]     # (Nb, F) frozen of block i
    tabs = [tr.rope_tables(s, dt, dev) for s in range(WINDOW_TUBELETS)]
    fcos = torch.stack([c for c, _ in tabs[:Fz]]); fsin = torch.stack([s for _, s in tabs[:Fz]])   # (F, n, hd)
    acos = torch.stack([c for c, _ in tabs[Fz:]]); asin = torch.stack([s for _, s in tabs[Fz:]])   # (A, n, hd)
    ra = tr.rope_apply
    ks, vs = [], []
    for l, blk in enumerate(tr.blocks):
        q, k, v = blk.qkv_heads(h)                                                     # (B, H, Nb A n, hd)
        q, k, v = (t.view(B, H, Nb, A, n, hd) for t in (q, k, v))
        ck, cv = state["cache"]["k"][l], state["cache"]["v"][l]
        kseq = torch.cat([ck.to(k.dtype).view(B, H, Fz, n, hd), k[:, :, :, 0]], 2)     # (B, H, F + Nb, n, hd) raw
        vseq = torch.cat([cv.to(v.dtype).view(B, H, Fz, n, hd), v[:, :, :, 0]], 2)
        K = torch.cat([ra(kseq[:, :, jc], fcos, fsin), ra(k, acos, asin)], 3)           # (B, H, Nb, 8, n, hd)
        V = torch.cat([vseq[:, :, jc], v], 3)
        Q = ra(q, acos, asin).permute(0, 2, 1, 3, 4, 5).reshape(B * Nb, H, A * n, hd)
        K = K.permute(0, 2, 1, 3, 4, 5).reshape(B * Nb, H, WINDOW_TUBELETS * n, hd)
        V = V.permute(0, 2, 1, 3, 4, 5).reshape(B * Nb, H, WINDOW_TUBELETS * n, hd)
        ctx = F.scaled_dot_product_attention(Q, K, V)                                  # (B Nb, H, A n, hd)
        ctx = ctx.view(B, Nb, H, A * n, hd).permute(0, 2, 1, 3, 4).reshape(B, H, Nb * A * n, hd)
        h = blk.finish(h, ctx)
        ks.append(kseq[:, :, -Fz:].reshape(B, H, Fz * n, hd))
        vs.append(vseq[:, :, -Fz:].reshape(B, H, Fz * n, hd))
    tok = tr.norm(h).view(B, Nb, A, n, D)
    prev = state["tokens"][:, n:(Fz + 1) * n].to(tok.dtype).view(B, Fz, n, D)           # frozen at the last tick
    ftok = torch.cat([prev, tok[:, :, 0]], 1)                                           # (B, F + Nb, n, D)
    state["cache"] = {"k": torch.stack(ks), "v": torch.stack(vs)}
    state["tokens"] = torch.cat([ftok[:, Nb - 1:Nb - 1 + Fz], tok[:, -1]], 1).reshape(B, WINDOW_TUBELETS * n, D)
    state["emb"] = torch.cat([state["emb"].to(E.dtype), E], 1)[:, -WINDOW_TUBELETS * n:]
    win = torch.cat([ftok[:, jc], tok], 2)                                              # (B, Nb, 8, n, D)
    return win.reshape(B, Nb, WINDOW_TUBELETS * n, D)


# ============================================================================ model
_DELEGATED = ("stitcher", "trajectory_head", "pose_head", "speed_head", "risk_head", "pool", "heads", "select_speed",
              "rank_modes", "speed_from_head", "set_speed_factor", "speed_factor", "_speed_factor")


class BADAS31Model(nn.Module):
    """BADAS-3.1 (module docstring). `config` is a BADAS3Config with the `b31` field; `trunk` the streaming ViT-g;
    `base` BADAS-3.0's heads (a BADAS3Model without its V-JEPA2 encoder). The heads' attributes and post-processing
    (`stitcher`, `trajectory_head`, `rank_modes`, `set_speed_factor`, ...) are reachable on the model itself."""

    frames_per_step = 2                                   # one tick = one tubelet
    main_input_name = "pixel_values_videos"

    def __init__(self, config: BADAS3Config):
        super().__init__()
        if not is_badas31_config(config):
            config.b31 = dict(DEFAULT_B31)
        self.b31 = b31_settings(config)
        self.release = release_spec(config, self.b31)
        self.config = config
        self.trunk = trunk_from_config(config)
        base = BADAS3Model(config)
        base.encoder = None                               # the trunk holds the backbone weights
        base._compiled = None
        self.base = base

    # ------------------------------------------------------------------ settings
    @property
    def active(self) -> int:
        """A: tubelets recomputed per tick."""
        return int(self.b31["active"])

    @property
    def cold(self) -> str:
        return str(self.b31["cold"])

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = self.__dict__.get("_modules", {}).get("base")
            if name in _DELEGATED and base is not None:
                return getattr(base, name)
            raise

    def capabilities(self) -> dict:
        return {"streaming": True, "stitcher": self.base.stitcher is not None,
                "selector": self.base.trajectory_head.selector is not None, "tensorrt": False}

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_badas3(cls, model_or_id="empiricearth/badas-3.0", active: int = 2, revision: Optional[str] = None,
                    **kwargs) -> "BADAS31Model":
        """BADAS-3.0's weights run as a BADAS-3.1 stream (the zero-shot starting point of 3.1; also how the tests prove
        that the first output is BADAS-3.0's window). `model_or_id`: a BADAS3Model, a hub id or a local directory."""
        base = model_or_id
        if not isinstance(base, BADAS3Model):
            kw = {"revision": revision} if revision else {}
            base = BADAS3Model.from_pretrained(model_or_id, dtype=torch.float32, **kw, **kwargs)
        import copy
        config = copy.deepcopy(base.config)
        config.b31 = {**DEFAULT_B31, "active": int(active)}
        m = cls.__new__(cls)
        nn.Module.__init__(m)
        m.b31 = b31_settings(config)
        m.release = release_spec(config, m.b31)
        m.config = config
        p0 = next(base.parameters())
        m.trunk = trunk_from_config(config).to(device=p0.device, dtype=p0.dtype)
        missing = m.trunk.load_hf_encoder_state(base.encoder.state_dict())
        if missing:
            raise RuntimeError(f"encoder weights missing in the port: {missing[:5]}")
        base.encoder = None
        base._compiled = None
        base.config = config
        m.base = base
        return m

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, revision: Optional[str] = None, token=None,
                        cache_dir=None, local_files_only: bool = False, subfolder: str = "",
                        dtype=None, device_map=None, torch_dtype=None) -> "BADAS31Model":
        """Load a BADAS-3.1 checkpoint from a local directory or a Hugging Face model repo (config.json with the `b31`
        field + model.safetensors; `revision`, `token`, `cache_dir`, `local_files_only` as in transformers). The model
        comes back in eval mode, on the CPU, in its release configuration: the trunk in bf16 and the heads in the release
        spec's `heads_dtype` (the precision every published number was validated in), so every entry point (`warmup`,
        `pipeline.load` and the CLI, `AutoModel`) runs it. `dtype` (e.g. torch.float32, research and the evaluation
        harness's precision split): every tensor in that dtype instead; a torch dtype, its name ("float32") or "auto"
        (= None, the release configuration); `torch_dtype` is the same argument under transformers' older name.
        `device_map`: one device (a string, torch.device or index, or {"": device}) to load onto; several devices are
        not supported."""
        from safetensors.torch import load_file
        path = _resolve(pretrained_model_name_or_path, revision=revision, token=token, cache_dir=cache_dir,
                        local_files_only=local_files_only, subfolder=subfolder)
        with open(os.path.join(path, "config.json")) as f:
            raw = json.load(f)
        if not is_badas31_config(raw):
            raise ValueError(f"{pretrained_model_name_or_path}: config.json has no 'b31' field; a BADAS-3.0 checkpoint "
                             f"loads with BADAS3Model.from_pretrained")
        config = BADAS3Config.from_dict({k: v for k, v in raw.items() if k not in ("architectures", "auto_map")})
        config.b31 = dict(raw["b31"])
        b31_settings(config)
        with torch.device("meta"):                        # no 1 B-parameter random init: every tensor is loaded below
            m = cls(config)
        dtype = _resolve_dtype(dtype if dtype is not None else torch_dtype)
        device = _resolve_device_map(device_map)
        if dtype is None:                                 # the release configuration: the fp32 checkpoint is cast as it
            m.trunk.to(torch.bfloat16)                    # is copied in (round to nearest even, as `.to(dtype)`)
            m.base.to(m.release.torch_heads_dtype)
        m = m.to_empty(device="cpu")
        sd = load_file(os.path.join(path, "model.safetensors"))
        m.load_state_dict(sd, strict=True)
        del sd
        if dtype is not None:
            m = m.to(dtype)
        m.base._speed_factor = 1.0
        m.source_path = path                              # where the long-ego weights (release spec) live
        if device is not None:
            m = m.to(device)
        return m.eval()

    def save_pretrained(self, save_directory: str) -> None:
        """config.json (BADAS3Config + "b31") , preprocessor_config.json and model.safetensors (trunk + heads)."""
        from safetensors.torch import save_file
        from .processing_badas3 import BADAS3VideoProcessor
        os.makedirs(save_directory, exist_ok=True)
        cfg = self.config.to_dict()
        cfg.pop("auto_map", None)
        cfg["architectures"] = ["BADAS31Model"]
        cfg["b31"] = {k: v for k, v in self.b31.items()}
        cfg["release"] = self.release.to_dict()
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2, sort_keys=True)
        BADAS3VideoProcessor(self.config).save_pretrained(save_directory)
        sd = {k: v.detach().contiguous().cpu() for k, v in self.state_dict().items()}
        save_file(sd, os.path.join(save_directory, "model.safetensors"), metadata={"format": "pt", "model": "badas31"})

    # ------------------------------------------------------------------ whole window
    def _head_dtype(self) -> torch.dtype:
        return self.base.risk_head.q.dtype

    def heads_autocast(self, device_type: str):
        """The heads' precision context: with bf16 heads (the release spec's `heads_dtype`, set by `warmup`) the head
        networks run under bf16 autocast on bf16 tokens and every output is returned in fp32, as validated; with fp32
        heads, nothing."""
        import contextlib
        if self._head_dtype() == torch.bfloat16:
            return torch.autocast(device_type, dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def apply_risk_offset(self, out: BADAS3Output, mode: str) -> BADAS3Output:
        """The release spec's risk logit offset for `mode` ("pw": a per-window forward, "st": the stream), added to the
        logit before the sigmoid (risk_logit and risk_prob both carry it). The K-way selector reads the raw logit, so it
        is applied after the ranking."""
        b = self.release.risk.offset(mode)
        if b and out.risk_logit is not None:
            out["risk_logit"] = out.risk_logit + b
            out["risk_prob"] = torch.sigmoid(out.risk_logit)
        return out

    def encode(self, pixel_values_videos: torch.Tensor) -> torch.Tensor:
        """(B, 3, 16, S, S) normalised video -> (B, 2048, 1408) tokens: the cold-start window, BADAS-3.0's bidirectional
        window forward with this model's weights (the first output of a stream that starts with these 16 frames)."""
        return self.trunk(pixel_values_videos)

    def apply_risk_gate(self, out: BADAS3Output) -> BADAS3Output:
        """The release's risk gate (`release.risk_gate`; none: unchanged) on an output carrying the risk offset."""
        if self.release.risk_gate is None:
            return out
        from .multiview import apply_risk_gate
        return apply_risk_gate(out, self.release.risk_gate, float(self.config.dt))

    def from_tokens(self, tokens: torch.Tensor, mode: str = "pw", gate: bool = True, **kwargs) -> BADAS3Output:
        """BADAS-3.0's heads and post-processing (`BADAS3Model.from_tokens`) in the heads' precision (`heads_autocast`;
        outputs in fp32), then the risk offset of `mode` ("pw" per-window, "st" stream) and the release's risk gate
        (`gate=False`: not gated, e.g. one view of a wide camera before the fusion)."""
        with self.heads_autocast(tokens.device.type):
            out = self.base.from_tokens(tokens.to(self._head_dtype()), **kwargs)
        for k in list(out.keys()):
            v = out[k]
            if torch.is_tensor(v) and v.is_floating_point() and v.dtype != torch.float32:
                out[k] = v.float()
        out = self.apply_risk_offset(out, mode)
        return self.apply_risk_gate(out) if gate else out

    def forward(self, pixel_values_videos: torch.Tensor, past_pose: Optional[torch.Tensor] = None,
                speed_mps: Optional[torch.Tensor] = None, speed_source: Optional[str] = None,
                return_tokens: bool = False, **kwargs) -> BADAS3Output:
        """One window from a cold start (`encode`), every head out: BADAS3Model.forward's signature and outputs."""
        return self.from_tokens(self.encode(pixel_values_videos), past_pose=past_pose, speed_mps=speed_mps,
                                speed_source=speed_source, return_tokens=return_tokens)

    # ------------------------------------------------------------------ stream (batched form)
    def init_state(self, batch_size: int, device=None, dtype=None) -> Dict:
        """An empty stream state for `stream_windows` (every stream of the batch starts together)."""
        p = self.trunk.embed.weight
        device = device or p.device
        dtype = dtype or p.dtype
        tr, A = self.trunk, self.active
        Fz, L, hd = WINDOW_TUBELETS - A, len(tr.blocks), tr.D // tr.H
        z = torch.zeros(L, batch_size, tr.H, Fz * tr.n, hd, device=device, dtype=dtype)
        return {"cache": {"k": z, "v": z.clone()},
                "tokens": torch.zeros(batch_size, WINDOW_TUBELETS * tr.n, tr.D, device=device, dtype=dtype),
                "emb": torch.zeros(batch_size, 0, tr.D, device=device, dtype=dtype), "seen": 0}

    def stream_windows(self, frames: torch.Tensor, state: Dict) -> Optional[torch.Tensor]:
        """Advance `state` by the Nb tubelets of `frames` (B, 3, 2 Nb, S, S) in one batched pass and return the window
        tokens of every tick of this call that has an output, (B, K, 2048, 1408), or None when none has (the first 7
        tubelets of a stream only fill the cold-start window). The first output is the tick of tubelet 7. Equal, tick
        by tick, to the deployed streamer (`streamer`)."""
        tr, A, n = self.trunk, self.active, self.trunk.n
        if frames.size(2) % self.frames_per_step:
            raise ValueError(f"stream_windows takes whole {self.frames_per_step}-frame tubelets; got {frames.size(2)} frames")
        E = tr._embed(frames)
        outs = []
        seen = int(state["seen"])
        if seen < WINDOW_TUBELETS:                        # the cold-start window is still filling
            w = min(WINDOW_TUBELETS - seen, E.size(1) // n)
            state["emb"] = torch.cat([state["emb"].to(E.dtype), E[:, :w * n]], 1)
            E = E[:, w * n:]
            seen += w
            if seen == WINDOW_TUBELETS:
                tok, ck, cv = _cold_window(tr, A, state["emb"])
                state["cache"] = {"k": ck, "v": cv}
                state["tokens"] = tok
                outs.append(tok[:, None])
        if E.size(1):
            seen += E.size(1) // n
            outs.append(_block_ticks(tr, A, E, state))
        state["seen"] = seen
        if not outs:
            return None
        return torch.cat([o.to(outs[-1].dtype) for o in outs], 1)

    def iter_stream_tokens(self, video: torch.Tensor, chunk: int = 8):
        """A whole clip (B, 3, T, S, S) streamed from a cold start, `chunk` tubelets per batched pass: yields (frame
        index of the window's last frame, window tokens (B, 2048, D)) for every tick, the first at frame 15, then every
        2 frames (a trailing odd frame is not used)."""
        state = self.init_state(video.size(0), video.device)
        T = video.size(2) // 2 * 2
        step = 2 * int(chunk)
        for a in range(0, T, step):
            seen0 = int(state["seen"])
            win = self.stream_windows(video[:, :, a:min(a + step, T)], state)
            if win is None:
                continue
            first = max(seen0, WINDOW_TUBELETS - 1)
            for i in range(win.size(1)):
                yield 2 * (first + i) + 1, win[:, i]

    @torch.no_grad()
    def stream_outputs(self, video: torch.Tensor, chunk: int = 8, **kwargs):
        """`iter_stream_tokens` with the heads: yields (frame index, BADAS3Output). `kwargs` go to `from_tokens`
        (speed_source, a speed_mps constant over the clip, ...)."""
        for f, tok in self.iter_stream_tokens(video, chunk):
            yield f, self.from_tokens(tok, mode="st", **kwargs)

    # ------------------------------------------------------------------ long-horizon ego pose
    def load_long_ego(self):
        """The release spec's long-ego component: MotionStream, the members under `weights`
        (`badas3.motionstream.load_long_ego`; read out with the spec's `readout`, "commit"). BADAS-3.1's long-horizon
        ego is MotionStream only (`release_spec` refuses any other family)."""
        le = self.release.long_ego
        if le.family is None:
            note = self.release.notes.get("long_ego")
            raise LongEgoUnavailable(f"{self.release.model}: this release ships without the long-horizon ego component "
                                     f"(release.long_ego is null), so there is no past_path"
                                     + (f"; {note}" if note else "") + ". The 2 s pose track (`pose_xy`) is in every output.")
        root = getattr(self, "source_path", None)
        if root is None:
            raise ValueError("load_long_ego needs a model loaded with from_pretrained (the weights live beside it)")
        from .motionstream import MotionStreamEnsemble, load_long_ego
        ms = load_long_ego(os.path.join(root, le.weights))
        n = len(ms.members) if isinstance(ms, MotionStreamEnsemble) else 1
        if n != int(le.seeds):
            raise ValueError(f"release.long_ego.seeds {le.seeds}, {n} member(s) under {le.weights}")
        return ms

    # ------------------------------------------------------------------ deployment
    def streamer(self, batch_size: int = 1, device=None, compile: bool = False, cuda_graph: bool = False):
        """The deployed runtime for `batch_size` streams (badas3.streaming31.ActiveBlockStreamer): static buffers in the
        trunk's dtype on its device; `compile` compiles the fused block and the heads, `cuda_graph` records one tick as
        a CUDA graph (both CUDA only)."""
        from .streaming31 import ActiveBlockStreamer
        s = ActiveBlockStreamer(self, batch_size, device=device)
        if compile:
            s.compile()
        if cuda_graph:
            s.enable_cuda_graph()
        return s

    def warmup(self, device=None, dtype=torch.bfloat16) -> "BADAS31Model":
        """Prepare for streaming inference: move to `device`, the trunk in `dtype` (bf16), the heads in the release spec's
        `heads_dtype` (bf16 for BADAS-3.1, the precision its numbers were validated in), eval mode. Returns self."""
        device = torch.device(device or self.trunk.embed.weight.device)
        have = self.trunk.embed.weight.dtype
        if dtype.is_floating_point and torch.finfo(dtype).bits > torch.finfo(have).bits:
            raise ValueError(f"warmup(dtype={dtype}): the trunk weights are {have} (from_pretrained loads the release "
                             f"configuration); casting them up would not restore the checkpoint's precision. Load with "
                             f"BADAS31Model.from_pretrained(..., dtype={dtype}) for a {dtype} trunk")
        self.eval()
        # one tensor at a time: moved, then cast on the device (the cast the whole-model move-then-cast did, value for
        # value). Moving the whole fp32 model first held fp32 and the cast copy at once (4.1 GB peak and 4.2 GB left
        # reserved for a 2.0 GB model); casting on the host first left ~2 GB of freed host heap in the process.
        for module, dt in ((self.trunk, dtype), (self.base, self.release.torch_heads_dtype)):
            module._apply(lambda t, dt=dt: t.to(device).to(dt) if t.is_floating_point() else t.to(device))
        return self.to(device)

def _resolve_dtype(dtype) -> Optional[torch.dtype]:
    """None or "auto": the release configuration (None); a torch dtype or its name ("float32", "torch.bfloat16")."""
    if dtype is None or (isinstance(dtype, str) and dtype == "auto"):
        return None
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        d = getattr(torch, dtype.replace("torch.", ""), None)
        if isinstance(d, torch.dtype):
            return d
    raise ValueError(f"dtype {dtype!r}: a torch dtype, its name, or 'auto'")


def _resolve_device_map(device_map) -> Optional[torch.device]:
    """One device to load onto, from a device_map: a device (string, torch.device, index) or {"": device}."""
    if device_map is None:
        return None
    if isinstance(device_map, dict):
        if set(device_map) != {""}:
            raise ValueError("BADAS31Model: device_map over several devices is not supported; pass one device")
        device_map = device_map[""]
    if isinstance(device_map, int):
        return torch.device("cuda", device_map)
    if device_map in ("auto", "balanced", "sequential"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_map)


def _resolve(name_or_path, revision=None, token=None, cache_dir=None, local_files_only=False, subfolder="") -> str:
    """A local directory (or its subfolder), else a snapshot of the hub repo with config.json and model.safetensors."""
    p = os.path.join(str(name_or_path), subfolder) if subfolder else str(name_or_path)
    if os.path.isdir(p):
        return p
    from huggingface_hub import snapshot_download
    allow = [f"{subfolder}/*" if subfolder else "*.json", f"{subfolder}/*" if subfolder else "*.safetensors"]
    root = snapshot_download(str(name_or_path), revision=revision, token=token, cache_dir=cache_dir,
                             local_files_only=local_files_only, allow_patterns=allow)
    return os.path.join(root, subfolder) if subfolder else root


__all__ = ["BADAS31Model", "LongEgoUnavailable", "StreamingViT", "DEFAULT_B31", "b31_settings", "is_badas31_config"]
