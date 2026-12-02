"""ONNX / TensorRT export and a TensorRT runtime that is a drop-in for BADAS3Model.

    from badas3 import BADAS3Model
    from badas3.export import export_onnx, build_tensorrt_engine, TensorRTRuntime

    model = BADAS3Model.from_pretrained("empiricearth/badas-3.0").cuda().eval()
    export_onnx(model, "out/badas3.onnx")                       # fp32 graph, static batch 1
    build_tensorrt_engine("out/badas3.onnx", "out/badas3_fp16.plan", fp16=True)
    runtime = TensorRTRuntime("out/badas3_fp16.plan", config=model.config)
    out = runtime(pixel_values_videos)                          # BADAS3Output, same fields as model(...)

The exported graph contains the backbone and every raw head output. The unicycle
integration (trajectory_xy, pose_xy) and the speed-source switch stay in Python, in
TensorRTRuntime, so the engine output is independent of the speed source and the
PyTorch and TensorRT paths share one integration code path.
"""
from __future__ import annotations

import glob
import os
import time
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .configuration_badas3 import BADAS3Config
from .modeling_badas3 import BADAS3Model, BADAS3Output, integrate_backward, integrate_forward_stopping

ONNX_INPUT = "video"
ONNX_OUTPUTS = ["trajectory_logits", "trajectory_controls", "risk_logit", "speed_mps", "pose_a", "pose_kappa",
                "pooled_tokens", "trajectory_base_logits"]


# ============================================================================ RoPE patch
def patch_vjepa2_rope_for_onnx() -> bool:
    """Replace transformers' VJEPA2 `rotate_queries_or_keys` with a trace-friendly equivalent.

    The stock implementation squeezes and repeats the sin/cos tables in a way the legacy
    (TorchScript) ONNX exporter does not shape-infer for a 1-D position vector. This version
    is numerically identical (same omega, same interleaved pair rotation) and exports cleanly.
    Safe to call more than once, and safe to leave applied for normal PyTorch inference.
    Returns True when the patch is in place, False if transformers' VJEPA2 module is missing.
    """
    try:
        import transformers.models.vjepa2.modeling_vjepa2 as vjepa2_module
    except ImportError:
        return False

    def _onnx_compatible_rotate(x, pos):
        B, num_heads, N, D = x.size()
        omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
        omega = omega / (D / 2.0)
        omega = 1.0 / 10000 ** omega
        freq = pos.unsqueeze(-1) * omega                        # (..., N, D/2)
        emb_sin = freq.sin().repeat(1, 1, 1, 2)
        emb_cos = freq.cos().repeat(1, 1, 1, 2)
        y = x.unflatten(-1, (-1, 2))
        y1, y2 = y.unbind(dim=-1)
        y = torch.stack((-y2, y1), dim=-1).flatten(-2)
        return (x * emb_cos) + (y * emb_sin)

    _onnx_compatible_rotate.__badas3_patch__ = True
    vjepa2_module.rotate_queries_or_keys = _onnx_compatible_rotate
    return True


# ============================================================================ wrapper
class ExportWrapper(nn.Module):
    """Backbone + all heads as one graph. video (B, 3, 16, 256, 256) normalised (see BADAS3VideoProcessor).

    Returns, in ONNX_OUTPUTS order:
        trajectory_logits   (B, 6)          the ranking the car drives on: the K-way selector's when the
                                            model ships one, over the candidates integrated with the HEAD
                                            speed (the engine has no sensor input), else the head's own
        trajectory_controls (B, 6, 64, 2)   (a, kappa) per mode, 0.1 s grid
        risk_logit          (B,)
        speed_mps           (B,)            exp(head) - 0.1, clamped at 0 (the speed head's own estimate)
        pose_a              (B, 19)
        pose_kappa          (B, 19)
        pooled_tokens       (B, 128, 1408)
        trajectory_base_logits (B, 6)       the head's own linear classifier (the ablation arm)
    The trajectory head runs without ego history (past_pose=None, learned null block).
    """
    def __init__(self, model: BADAS3Model):
        super().__init__()
        self.model = model

    def forward(self, video: torch.Tensor):
        m = self.model
        x = video.permute(0, 2, 1, 3, 4).contiguous()
        tokens = m.encoder(pixel_values_videos=x).last_hidden_state
        h = m.heads(tokens, None)
        speed = m.speed_from_head(h["speed_raw"])
        _, logits = m.rank_modes(h, speed, stop=False)      # logits only; no cummin in the graph
        pose = h["pose_controls"]
        return (logits, h["trajectory_controls"], h["risk_logit"], speed,
                pose[:, 0], pose[:, 1], h["pooled_tokens"], h["trajectory_base_logits"])


def _dir_size(path: str) -> int:
    d = os.path.dirname(os.path.abspath(path))
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*")) if not f.endswith(".plan"))


# ============================================================================ ONNX
def export_onnx(model: BADAS3Model, path: str, opset: int = 17, device: str = "cuda") -> str:
    """Export the model (fp32, eval, static batch 1) to ONNX at `path`.

    Weights above the 2 GB protobuf limit are written as external data next to the .onnx
    file: keep the directory together when moving it. The model's dtype is left unchanged
    when the caller passes a bf16 model; the graph is exported in fp32 regardless.
    Returns `path`.
    """
    assert patch_vjepa2_rope_for_onnx(), "transformers VJEPA2 module not found"
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cfg = model.config
    was_training = model.training
    orig_dtype = next(model.parameters()).dtype
    wrapper = ExportWrapper(model).to(device=device, dtype=torch.float32).eval()
    x = torch.randn(1, 3, cfg.num_frames, cfg.image_size, cfg.image_size, device=device)
    t0 = time.time()
    with torch.inference_mode():
        wrapper(x)                                                  # shape sanity before tracing
    torch.onnx.export(wrapper, (x,), path, export_params=True, opset_version=opset, do_constant_folding=True,
                      input_names=[ONNX_INPUT], output_names=ONNX_OUTPUTS, dynamo=False)
    import onnx
    onnx.checker.check_model(path)                                  # path form handles external data
    graph = onnx.load(path, load_external_data=False)
    print(f"[onnx] {path}: {len(graph.graph.node)} nodes, {_dir_size(path) / 2**30:.2f} GB on disk, "
          f"exported in {time.time() - t0:.0f}s", flush=True)
    model.to(dtype=orig_dtype)
    model.train(was_training)
    return path


# ============================================================================ TensorRT
ENCODER_LAYER_PREFIX = "/encoder"


def encoder_layer(name: str) -> bool:
    """True for a network layer that belongs to the V-JEPA encoder (ONNX node names carry the module
    path: '/encoder/...' for the backbone, '/selector/...', '/risk_head/...' and so on for the heads)."""
    return str(name).startswith(ENCODER_LAYER_PREFIX)


def build_tensorrt_engine(onnx_path: str, plan_path: str, fp16: bool = True, optimization_level: int = 5,
                          workspace_gib: int = 24, fp32_heads: bool = True) -> str:
    """Parse the ONNX file and serialise a TensorRT engine to `plan_path`.

    fp16=True sets BuilderFlag.FP16 (max efficiency; about 26 ms per window on an A100).
    fp16=False clears TF32 so the engine is a strict fp32 identity check against PyTorch.
    fp32_heads=True (with fp16) pins every layer outside the encoder to float32, the split the
    PyTorch path uses (encoder under bf16 autocast, heads in float32): the selector's logits overflow
    in fp16 on some real windows (NaN mode logits on 4 of 30 windows of a dashcam clip in 3.3.3),
    and the heads are a few hundred small layers, so the cost is nil.
    The plan is bound to this GPU architecture and this TensorRT version.
    """
    import tensorrt as trt
    onnx_path, plan_path = os.path.abspath(onnx_path), os.path.abspath(plan_path)
    os.makedirs(os.path.dirname(plan_path), exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed:\n" + "\n".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib) << 30)
    config.builder_optimization_level = int(optimization_level)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        if fp32_heads:
            pinned = 0
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                if encoder_layer(layer.name) or layer.type in (trt.LayerType.CONSTANT, trt.LayerType.SHAPE):
                    continue
                outs = [layer.get_output(j).dtype for j in range(layer.num_outputs)]
                if not outs or any(d not in (trt.float32, trt.float16) for d in outs):
                    continue                                    # index/shape arithmetic: no float precision
                try:
                    layer.precision = trt.float32
                    for j in range(layer.num_outputs):
                        layer.set_output_type(j, trt.float32)
                    pinned += 1
                except Exception:
                    pass
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            print(f"[trt] {pinned} non-encoder layers pinned to float32 (heads in fp32, encoder in fp16)", flush=True)
    else:
        config.clear_flag(trt.BuilderFlag.TF32)
    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT build failed (see logger output)")
    with open(plan_path, "wb") as f:
        f.write(serialized)
    print(f"[trt] {plan_path}: {serialized.nbytes / 2**30:.2f} GB, built in {time.time() - t0:.0f}s, "
          f"opt level {optimization_level}, fp16={fp16}", flush=True)
    return plan_path


class TensorRTRuntime:
    """Run a serialised BADAS-3.0 engine and return a BADAS3Output like BADAS3Model.forward.

        runtime = TensorRTRuntime("badas3_fp16.plan", config=model.config, device="cuda:0")
        out = runtime(pixel_values_videos)            # (1, 3, 16, 256, 256) normalised, any float dtype

    Fills trajectory_logits, trajectory_controls, trajectory_xy, pose_controls, pose_xy,
    speed_head_mps, speed_mps, risk_logit, risk_prob and pooled_tokens; `tokens` is None
    (the 2048-token map is not an engine output). The unicycle integration and the speed
    switch run in PyTorch on the same functions the model uses, so an engine and the model
    are drop-in replacements for each other.

    Speed source mirrors the model: "head" (engine speed), "sensor" (pass speed_mps),
    "fewshot" (engine speed times `speed_factor`, see set_speed_factor). The default comes
    from config.speed_default_source. One difference from the model when it ships the K-way
    selector: the engine ranks the modes inside the graph with the HEAD speed, so under
    "sensor" or "fewshot" the trajectories are re-integrated with that speed but the ranking
    is the head-speed one. `trajectory_base_logits` is the head's own classifier either way.

    Engines are bound to the GPU architecture and TensorRT version they were built with;
    rebuild with build_tensorrt_engine on any other GPU model or TensorRT release. I/O
    buffers are pre-allocated torch tensors on a dedicated CUDA stream; the engine is
    static batch 1 unless exported otherwise.
    """
    def __init__(self, plan_path: str, config: BADAS3Config, device: str = "cuda:0"):
        import tensorrt as trt
        self.config = config
        self.device = torch.device(device)
        self._trt = trt
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        with open(plan_path, "rb") as f:
            self.engine = self._runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not deserialise {plan_path} (GPU architecture / TensorRT version mismatch?)")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(device=self.device)
        self.buffers: dict[str, torch.Tensor] = {}
        dtypes = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
                  trt.DataType.BF16: torch.bfloat16} if hasattr(trt.DataType, "BF16") else \
                 {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            self.buffers[name] = torch.empty(shape, dtype=dtypes[self.engine.get_tensor_dtype(name)], device=self.device)
            self.context.set_tensor_address(name, self.buffers[name].data_ptr())
        missing = [n for n in [ONNX_INPUT] + ONNX_OUTPUTS if n not in self.buffers]
        if missing:
            raise RuntimeError(f"engine lacks bindings {missing}; was it exported with badas3.export.export_onnx?")
        self.batch_size = self.buffers[ONNX_INPUT].shape[0]
        self.speed_factor = torch.ones((), device=self.device)

    def set_speed_factor(self, k: float) -> None:
        """The source's speed factor k (speed_source="fewshot": head speed x k); see badas3.profile.SourceProfile."""
        self.speed_factor.fill_(float(k))

    def raw(self, video: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the engine once; returns fp32 copies of every output binding keyed by ONNX_OUTPUTS."""
        inp = self.buffers[ONNX_INPUT]
        if tuple(video.shape) != tuple(inp.shape):
            raise ValueError(f"engine input is {tuple(inp.shape)}, got {tuple(video.shape)}")
        # The caller produced `video` on its own stream (normalisation, resize); the copy below runs on the
        # engine's stream and must wait for it, or it reads the buffer before those kernels have written
        # it and the engine answers with the previous window's output (seen as identical consecutive
        # windows on real clips in 3.3.3). The synchronize at the end keeps `video` alive until copied.
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            inp.copy_(video)
            ok = self.context.execute_async_v3(self.stream.cuda_stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed")
            out = {n: self.buffers[n].float().clone() for n in ONNX_OUTPUTS}
        self.stream.synchronize()
        return out

    @torch.inference_mode()
    def __call__(self, video: torch.Tensor, speed_mps: Optional[torch.Tensor] = None,
                 speed_source: Optional[str] = None) -> BADAS3Output:
        src = speed_source or self.config.speed_default_source
        h = self.raw(video.to(self.device))
        v_head = h["speed_mps"]
        if src == "sensor":
            if speed_mps is None:
                raise ValueError("speed_source='sensor' needs speed_mps")
            v = torch.as_tensor(speed_mps, device=self.device, dtype=v_head.dtype).reshape(-1)
        elif src == "fewshot":
            v = v_head * self.speed_factor
        elif src == "head":
            v = v_head
        else:
            raise ValueError(f"unknown speed_source {src!r}")
        controls = h["trajectory_controls"]
        B, K, T, _ = controls.shape
        dt = self.config.dt
        xy = integrate_forward_stopping(controls.reshape(B * K, T, 2), v.repeat_interleave(K), dt).view(B, K, T, 2)
        pose_controls = torch.stack([h["pose_a"], h["pose_kappa"]], 1)          # (B, 2, 19)
        pose_xy, _ = integrate_backward(h["pose_a"], h["pose_kappa"], v, dt)
        return BADAS3Output(tokens=None, pooled_tokens=h["pooled_tokens"], trajectory_logits=h["trajectory_logits"],
                            trajectory_base_logits=h["trajectory_base_logits"],
                            trajectory_controls=controls, trajectory_xy=xy, pose_controls=pose_controls,
                            pose_xy=pose_xy, speed_head_mps=v_head, speed_mps=v, risk_logit=h["risk_logit"],
                            risk_prob=torch.sigmoid(h["risk_logit"]))


# ============================================================================ checks
def _as_output(fn, x) -> BADAS3Output:
    out = fn(x)
    if not isinstance(out, BADAS3Output):
        raise TypeError("runtimes passed to compare_runtimes must return BADAS3Output")
    return out


def compare_runtimes(model, runtime, windows: Sequence[torch.Tensor], speed_source: str = "head",
                     fp32_reference: bool = True) -> dict:
    """Agreement of `runtime` (TensorRTRuntime or any callable returning BADAS3Output) against `model`
    on a list of preprocessed windows, each (1, 3, 16, 256, 256).

    Mirrors the exp005 acceptance check: future xy of the reference-selected mode is decoded
    with each side's own speed, past xy is the pose roll-out with each side's own speed.
    With fp32_reference=True, TF32 is disabled while the reference runs so it is strict fp32.
    Returns a dict of floats (metres, m/s, probabilities) plus n_windows.
    """
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    if fp32_reference:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dev = next(model.parameters()).device
    mode_agree, logit_d, prob_d, fut, fde, risk_d, speed_d, past_d, pooled_d, pooled_rel = [], [], [], [], [], [], [], [], [], []
    nonfinite = 0
    try:
        with torch.inference_mode():
            for x in windows:
                r = model(x.to(dev), speed_source=speed_source)
                q = _as_output(lambda z: runtime(z, speed_source=speed_source), x)
                if not all(bool(torch.isfinite(getattr(q, f).float()).all()) for f in
                           ("trajectory_logits", "trajectory_xy", "pose_xy", "speed_mps", "risk_prob") if getattr(q, f, None) is not None):
                    nonfinite += 1
                k0 = int(r.trajectory_logits[0].argmax())
                mode_agree.append(k0 == int(q.trajectory_logits[0].argmax()))
                lr, lq = r.trajectory_logits[0].float().cpu(), q.trajectory_logits[0].float().cpu()
                logit_d.append((lr - lq).abs().max().item())
                prob_d.append((torch.softmax(lr, -1) - torch.softmax(lq, -1)).abs().max().item())
                d = (r.trajectory_xy[0, k0].float().cpu() - q.trajectory_xy[0, k0].float().cpu()).norm(dim=-1)
                fut.append(d.mean().item()); fde.append(d[-1].item())
                risk_d.append((r.risk_prob.float().cpu() - q.risk_prob.float().cpu()).abs().max().item())
                speed_d.append((r.speed_mps.float().cpu() - q.speed_mps.float().cpu()).abs().max().item())
                past_d.append((r.pose_xy[0].float().cpu() - q.pose_xy[0].float().cpu()).norm(dim=-1).max().item())
                pr, pq = r.pooled_tokens.float().cpu(), q.pooled_tokens.float().cpu()
                pooled_d.append((pr - pq).abs().max().item())
                pooled_rel.append(((pr - pq).pow(2).mean().sqrt() / pr.pow(2).mean().sqrt().clamp_min(1e-12)).item())
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    return {"n_windows": len(windows), "nonfinite_windows": nonfinite,
            "mode_argmax_agreement": float(np.mean(mode_agree)),
            "logits_maxabs": float(max(logit_d)),
            "mode_prob_maxabs": float(max(prob_d)),
            "future_xy_mean_m": float(np.mean(fut)),
            "future_xy_max_m": float(max(fut)),
            "future_fde_max_m": float(max(fde)),
            "speed_maxabs_mps": float(max(speed_d)),
            "risk_prob_maxabs": float(max(risk_d)),
            "past_xy_max_m": float(max(past_d)),
            "pooled_tokens_maxabs": float(max(pooled_d)),
            "pooled_tokens_rel_rms": float(np.mean(pooled_rel))}


def benchmark_latency(fn: Callable, video: torch.Tensor, iters: int = 300, warmup: int = 20) -> dict:
    """Batch-1 wall-clock latency of `fn(video)` with a CUDA sync per call. Returns median_ms and p95_ms."""
    with torch.inference_mode():
        for _ in range(warmup):
            fn(video)
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            fn(video)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "iters": iters}


__all__ = ["ONNX_INPUT", "ONNX_OUTPUTS", "patch_vjepa2_rope_for_onnx", "ExportWrapper", "export_onnx",
           "build_tensorrt_engine", "TensorRTRuntime", "compare_runtimes", "benchmark_latency"]
