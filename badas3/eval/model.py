"""The one predictor of every task: the packaged BADAS-3.0 model, loaded once, forwarded the way the harness did.

    runner = BADAS3Runner("nexar-ai/badas-3.0", "cuda:0", "bf16", revision=TRAJECTORY_WEIGHTS_REVISION)
    out = runner.forward(runner.pixels(windows_rgb), "head")      # BADAS3Output, fp32 heads

A BADAS-3.1 checkpoint (config.json with the `b31` field; a local directory) loads as a
BADAS31Model in the same runner. Its per-window forward is the stream's cold-start window over the window's 16 frames
(`BADAS31Model.encode`: BADAS-3.0's window forward with the 3.1 weights), so every window task runs it unchanged;
`stream_tokens` streams a whole clip (the deployed computation, used by the `motionstream` assembly of ego_pose_long).

Precision: fp32 by default; `dtype="bf16"` runs the backbone under bf16 autocast with fp32 heads, which is how every
golden BADAS row was produced except DCA's. `dtype="fp16"` is the DCA mode: the whole model cast with `.half()` (loaded
without a dtype argument, as `dca_bench_plans.py` loaded it), frames resized and normalised one by one on the GPU by
`preprocess_frame_gpu` into fp16 (`fp16_pixels`), and the plain `BADAS3Model.forward` (`forward_full`), one clip per
forward: the shipped DCA plans are 3.2.0's fp16 plans.

The speed source is the BADAS ladder: head (the model's own speed), sensor (a given v0),
fewshot (the head speed times the source's speed factor: `tasks.fewshot_factor`).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from ..modeling_badas3 import BADAS3Model, BADAS3Output, integrate_backward
from ..processing_badas3 import BADAS3VideoProcessor

PACKAGE_REPO = "nexar-ai/badas-3.0"   # the name the results were released under; redirects to empiricearth/badas-3.0
PACKAGE_REPOS = (PACKAGE_REPO, "empiricearth/badas-3.0")
# The weights every published BADAS row ran (first released as 3.2.0), pinned by the Hub tag that ships them and by
# their content: a tag can move, so a run at the pin hashes model.safetensors before it loads (`verify_pinned_weights`).
TRAJECTORY_WEIGHTS_REVISION = "3.10.0"
WEIGHTS_SHA256 = "ef0e12517cbea460e644e8aa6153f52923306b1cc7651fc74ed5551688c011c7"   # model.safetensors
_verified: dict = {}


def verify_pinned_weights(model_id: str, revision: Optional[str]) -> Optional[str]:
    """When `model_id`@`revision` is the pinned package (`PACKAGE_REPO` at `TRAJECTORY_WEIGHTS_REVISION`), fetch
    model.safetensors (from_pretrained reuses the download) and check its sha256 against WEIGHTS_SHA256; raise when it
    differs. Returns the verified sha256, or None for any other model (a local directory, another revision)."""
    if model_id not in PACKAGE_REPOS or revision != TRAJECTORY_WEIGHTS_REVISION:
        return None
    import hashlib
    import os
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(model_id, "model.safetensors", revision=revision)
    key = (os.path.realpath(path), os.path.getsize(path), os.path.getmtime(path))
    if key not in _verified:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        _verified[key] = h.hexdigest()
    if _verified[key] != WEIGHTS_SHA256:
        raise RuntimeError(f"{model_id}@{revision}: model.safetensors has sha256 {_verified[key]}, the pinned weights "
                           f"are {WEIGHTS_SHA256}; the tag no longer names the weights the published rows ran")
    import sys
    print(f"[badas3] weights verified: {model_id}@{revision} model.safetensors sha256 {_verified[key][:16]}... "
          f"equals the pin", file=sys.stderr)
    return _verified[key]


class BADAS3Runner:
    """Loads the packaged model once; forwards batches of windows the way the harness did."""

    def __init__(self, model_id: str, device: str = "cuda:0", dtype: str = "fp32", tf32: bool = False,
                 revision: Optional[str] = None):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        self.device = torch.device(device)
        self.dtype = dtype
        self.bf16 = dtype == "bf16"
        pin = {} if revision is None else {"revision": revision}     # unpinned loads stay as they were
        verify_pinned_weights(model_id, revision)
        from ..pipeline import is_badas31
        self.streaming = is_badas31(model_id, revision)
        if self.streaming:                                           # BADAS-3.1 (module docstring)
            from ..modeling_badas31 import BADAS31Model
            # fp32 weights (the trunk then runs under the runner's autocast, as every published row did)
            self.model = BADAS31Model.from_pretrained(model_id, dtype=torch.float32, **pin).to(self.device).eval()
            self.model.base.to(self.model.release.torch_heads_dtype)   # the heads in the release spec's precision
            if dtype == "fp16":
                self.proc, self.model = None, self.model.half()
            else:
                try:
                    self.proc = BADAS3VideoProcessor.from_pretrained(model_id, **pin)
                except (OSError, ValueError):                        # a checkpoint without preprocessor_config.json
                    self.proc = BADAS3VideoProcessor(self.model.config)
            self.cfg = self.model.config
            return
        if dtype == "fp16":
            self.proc = None
            self.model = BADAS3Model.from_pretrained(model_id, **pin).to(self.device).eval().half()
        else:
            self.proc = BADAS3VideoProcessor.from_pretrained(model_id, **pin)
            self.model = BADAS3Model.from_pretrained(model_id, dtype=torch.float32, **pin).to(self.device).eval()
        self.cfg = self.model.config

    def pixels(self, windows: Sequence[Sequence[np.ndarray]]) -> torch.Tensor:
        """A list of 16-frame RGB windows (any resolution) -> (B, 3, 16, 256, 256) on the device.
        In fp16 mode the frames are BGR and resized on the GPU (`fp16_pixels`), one window at a time."""
        if self.dtype == "fp16":
            return torch.cat([fp16_pixels(self.model, w) for w in windows], 0)
        return self.proc(list(windows), return_tensors="pt")["pixel_values_videos"].to(self.device)

    @torch.inference_mode()
    def forward_full(self, x: torch.Tensor) -> BADAS3Output:
        """The plain `BADAS3Model.forward` (the fp16 mode's forward: no autocast split, the model's own speed)."""
        return self.model(x)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor, speed_source: str, speed_mps: Optional[torch.Tensor] = None,
                past_pose: Optional[torch.Tensor] = None, speed_factor: float = 1.0) -> BADAS3Output:
        """BADAS3Model.forward with the harness precision split: backbone (optionally bf16 autocast),
        heads and integration in fp32. `speed_factor` multiplies the head speed under "fewshot". A BADAS-3.1 model runs
        its heads in its release spec's precision and adds the spec's per-window ("pw") risk offset (`from_tokens`)."""
        m = self.model
        if getattr(self, "streaming", False):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                tokens = m.encode(x)
            kw = {"past_pose": past_pose}
            if speed_source == "fewshot":                  # the run's factor, for this call only
                m.set_speed_factor(float(speed_factor))
            try:
                return m.from_tokens(tokens.float(), mode="pw", speed_source=speed_source,
                                     speed_mps=None if speed_mps is None else speed_mps.to(self.device), **kw)
            finally:
                m.set_speed_factor(1.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            tokens = m.encode(x)
        tokens = tokens.float()
        h = m.heads(tokens, past_pose)
        if speed_source == "fewshot":
            # the run's factor, passed per call: the runner never changes the model's own (set_speed_factor)
            v_head = m.speed_from_head(h["speed_raw"])
            v = v_head * float(speed_factor)
        else:
            v, v_head = m.select_speed(h, speed_source, None if speed_mps is None else speed_mps.to(self.device))
        # the mode ranking: the head's own classifier, or the K-way selector over the candidates as
        # integrated with `v` -- the same call deployment makes, so the scored pick is the shipped pick
        xy, logits = m.rank_modes(h, v)
        pose_xy, _ = integrate_backward(h["pose_controls"][:, 0], h["pose_controls"][:, 1], v, m.config.dt)
        return BADAS3Output(pooled_tokens=h["pooled_tokens"], trajectory_logits=logits,
                            trajectory_base_logits=h["trajectory_base_logits"],
                            trajectory_controls=h["trajectory_controls"], trajectory_xy=xy, pose_controls=h["pose_controls"],
                            pose_xy=pose_xy, speed_head_mps=v_head, speed_mps=v, risk_logit=h["risk_logit"],
                            risk_prob=torch.sigmoid(h["risk_logit"]))

    def speed_head(self, frames_rgb: Sequence[np.ndarray]) -> float:
        return float(self.forward(self.pixels([frames_rgb]), "head").speed_head_mps[0])

    # ------------------------------------------------------------------ BADAS-3.1: a whole clip as a stream
    def clip_pixels(self, frames_rgb: Sequence[np.ndarray]) -> torch.Tensor:
        """Any number of RGB frames -> (1, 3, n, S, S) on the device, each frame resized and normalised once as the
        processor does inside a window."""
        resized = np.stack([self.proc.resize_frame(f) for f in frames_rgb], 0)
        return torch.from_numpy(self.proc.normalize_np(resized))[None].to(self.device)

    @torch.inference_mode()
    def stream_tokens(self, x: torch.Tensor, chunk: int = 8):
        """BADAS-3.1 only: the clip `x` (1, 3, n, S, S) streamed from a cold start at its first frame -> yields
        (frame index of the window's last frame, window tokens in fp32), the first at frame 15, then every 2 frames.
        Backbone under the runner's autocast, as `forward`."""
        if not getattr(self, "streaming", False):
            raise NotImplementedError("stream_tokens needs a BADAS-3.1 model (a streaming model)")
        it = self.model.iter_stream_tokens(x, chunk)
        while True:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                nxt = next(it, None)
            if nxt is None:
                return
            yield nxt[0], nxt[1].float()


def fp16_pixels(model, frames_bgr: Sequence[np.ndarray]) -> torch.Tensor:
    """One window of BGR frames -> (1, 3, T, S, S) fp16 on the model's device: `preprocess_frame_gpu` per frame
    (F.interpolate area on the GPU), the DCA dump's preprocessing. `model` is a BADAS3Model or a stand-in with
    `config` and `parameters()`."""
    from ..processing_badas3 import preprocess_frame_gpu
    cfg = model.config
    device = next(model.parameters()).device
    x = torch.stack([preprocess_frame_gpu(f, device, True, int(cfg.image_size), list(cfg.image_mean),
                                          list(cfg.image_std), torch.float16) for f in frames_bgr], 0)
    return x.permute(1, 0, 2, 3)[None].contiguous()


def bgr_to_rgb(frames: Sequence[np.ndarray]) -> list:
    return [f[:, :, ::-1].copy() for f in frames]


__all__ = ["BADAS3Runner", "PACKAGE_REPO", "TRAJECTORY_WEIGHTS_REVISION", "bgr_to_rgb", "fp16_pixels"]
