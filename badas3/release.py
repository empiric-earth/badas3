"""The release spec: what a shipped streaming model (BADAS-3.1, badas-3-edge) is, as one config block (`release`).

    spec = ReleaseSpec.from_config(model.config)            # the block of config.json, or the model family's defaults
    spec.risk.offset("st"), spec.heads_dtype, spec.stream.phases, spec.presentation.input_px, spec.long_ego.family

One schema for every model the 3.13 package ships (docs/SCHEMA.md lists each field with both models' values). Every field
is part of the model's spec, set by the release from that model's own validation; none is a user option:

  heads_dtype     "bfloat16" | "float32": the precision the heads were validated in (the trunk is bf16 for both).
  stream          phases (one-frame-offset streams; 3.1 deploys 2 (8 Hz; the v3.1.0 config records 1), edge = 2), tubelet_frames (2), window_frames (16),
                  kv_tubelets (cached tubelets per window; 3.1 = 6, edge = 7), active (recomputed tubelets per tick;
                  3.1 = 2, edge = 1). Streaming is the deploy default; the window forward stays a capability (run_video,
                  the per-window benchmark tables).
  risk            threshold (0.75), sustain_k (an alert needs the last k ticks above the threshold; 3.1 = 1, edge = 2),
                  logit_offset: one number, or one per mode {"pw": per-window forward, "st": the stream}; added to the risk
                  logit before the sigmoid, in every output and so in the smoother's input.
  selector        True when model.safetensors carries the K-way selector: trajectory_logits are its ranking and
                  trajectory_base_logits the head's own; without it the two are the same.
  presentation    the joint policy (badas3.presentation.plan_presentation): identity for 16:9 and any camera with
                  anisotropy in [0.75, 1.67]; above 1.67 (portrait / narrow) the bounded R1' side pad; wide cameras keep
                  the benchmark presentation; R3 output calibration only when calibration shots exist. input_px: the
                  model's input size (3.1 = 256; edge = 128, area-resized from the 256 contract).
  long_ego        family "motionstream" (readout "commit", seeds n: an n-member per-tick ensemble, weights under
                  long_ego/): BADAS-3.1's. The schema also names badas-3-edge's value, "stitcher" (kind
                  "residual_chain", default_assembly per speed source), so one schema describes both models; this
                  library loads MotionStream only and refuses a BADAS-3.1 checkpoint with any other family.
                  null: the release ships no long-ego component (`notes["long_ego"]` says when it comes).
  risk_gate       every camera: when sigmoid(risk logit + offset) > threshold, the K-way pick is the candidate with the
                  shortest integrated displacement at t_brake_s {threshold, t_brake_s, sustain_k}; null: none.
  wide_camera     cameras wider than hfov_ref (120 deg): multiview 3 overlapping crops at the reference FOV, fused (then
                  the risk gate); null: none (badas3.multiview).
  licence, weights_licence   filled per model by the release.
  notes           free text per field.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Union

SCHEMA = "badas3.release/1"
MODES = ("pw", "st")                      # per-window forward, stream
HEADS_DTYPES = ("bfloat16", "float32")


@dataclass
class StreamSpec:
    phases: int = 1
    tubelet_frames: int = 2
    window_frames: int = 16
    kv_tubelets: int = 6
    active: int = 2

    def validate(self) -> "StreamSpec":
        if self.window_frames % self.tubelet_frames:
            raise ValueError("stream.window_frames must be a whole number of tubelets")
        n = self.window_frames // self.tubelet_frames
        if not 1 <= self.phases <= self.tubelet_frames:
            raise ValueError(f"stream.phases {self.phases}: 1..{self.tubelet_frames}")
        if self.active < 1 or self.kv_tubelets < 0 or self.active + self.kv_tubelets > n:
            raise ValueError(f"stream.active {self.active} / kv_tubelets {self.kv_tubelets} do not fit a {n}-tubelet window")
        return self


@dataclass
class RiskSpec:
    threshold: float = 0.75
    sustain_k: int = 1
    logit_offset: Union[float, Dict[str, float]] = 0.0

    def offset(self, mode: str = "st") -> float:
        """The logit offset of a mode ("pw": the per-window forward, "st": the stream)."""
        if mode not in MODES:
            raise ValueError(f"risk mode {mode!r}: one of {MODES}")
        o = self.logit_offset
        return float(o[mode]) if isinstance(o, dict) else float(o)

    def validate(self) -> "RiskSpec":
        if not 0.0 < self.threshold < 1.0 or int(self.sustain_k) < 1:
            raise ValueError("risk.threshold in (0, 1) and risk.sustain_k >= 1")
        if isinstance(self.logit_offset, dict) and set(self.logit_offset) != set(MODES):
            raise ValueError(f"risk.logit_offset per mode needs exactly {MODES}, got {sorted(self.logit_offset)}")
        return self


@dataclass
class PresentationSpec:
    policy: str = "joint-v1"
    a_lo: float = 0.75
    a_hi: float = 1.67
    wide: str = "benchmark"               # a camera with anisotropy below a_lo keeps its benchmark presentation
    r3: str = "when_shots"                # R3 output calibration only when calibration shots exist
    input_px: int = 256

    def validate(self) -> "PresentationSpec":
        if self.policy != "joint-v1" or self.wide != "benchmark" or self.r3 != "when_shots":
            raise ValueError(f"presentation: the joint policy is the only one ({self.policy!r}, {self.wide!r}, {self.r3!r})")
        return self


@dataclass
class LongEgoSpec:
    family: Optional[str] = None          # "motionstream" (BADAS-3.1) | "stitcher" (badas-3-edge's) | None
    readout: str = "commit"               # motionstream
    seeds: int = 1                        # motionstream: ensemble members
    weights: str = "long_ego/"            # motionstream: the members' directory in the model repo
    kind: Optional[str] = None            # stitcher: "residual_chain"
    default_assembly: Dict[str, str] = field(default_factory=dict)   # stitcher: per speed source

    def validate(self) -> "LongEgoSpec":
        if self.family not in (None, "motionstream", "stitcher"):
            raise ValueError(f"long_ego.family {self.family!r}: motionstream or stitcher")
        if self.family == "motionstream" and (self.readout != "commit" or int(self.seeds) < 1):
            raise ValueError("long_ego motionstream: readout 'commit', seeds >= 1")
        if self.family == "stitcher" and self.kind != "residual_chain":
            raise ValueError("long_ego stitcher: kind 'residual_chain'")
        return self


@dataclass
class RiskGateSpec:
    """The risk gate, on every camera: when sigmoid(risk logit + offset) > `threshold` (for `sustain_k` consecutive ticks;
    1 = every tick above), the K-way pick is the candidate with the shortest integrated displacement at `t_brake_s` (the
    most protective); otherwise the selector's pick. The head's own (base) pick is not gated. badas3.multiview."""
    threshold: float = 0.75
    t_brake_s: float = 3.0
    sustain_k: int = 1

    def validate(self) -> "RiskGateSpec":
        if not 0 < float(self.threshold) < 1 or float(self.t_brake_s) <= 0 or int(self.sustain_k) < 1:
            raise ValueError("risk_gate: threshold in (0, 1), t_brake_s > 0, sustain_k >= 1")
        if int(self.sustain_k) != 1:
            raise ValueError("risk_gate.sustain_k > 1 is applied by the model's own session (badas-3-edge); the BADAS-3.1 "
                             "path gates every tick (sustain_k 1)")
        return self


@dataclass
class WideCameraSpec:
    """A camera wider than `hfov_ref` degrees (its horizontal FOV from the camera metadata) is seen as `multiview`
    overlapping crops at the reference FOV, streamed side by side (batch `multiview`) and fused (mean of the K-way and
    base logits, max of the risk logit, the centre view's candidates); the risk gate then applies to the fused output as
    to any camera. At or below `hfov_ref`: one view, the unchanged frame."""
    multiview: int = 3
    hfov_ref: float = 120.0

    def validate(self) -> "WideCameraSpec":
        if int(self.multiview) != 3:
            raise ValueError("wide_camera.multiview: 3 views (left, centre, right)")
        if not 0 < float(self.hfov_ref) < 180:
            raise ValueError("wide_camera.hfov_ref in (0, 180) degrees")
        return self


@dataclass
class ReleaseSpec:
    model: str = "badas-3.1"
    schema: str = SCHEMA
    heads_dtype: str = "bfloat16"
    stream: StreamSpec = field(default_factory=StreamSpec)
    risk: RiskSpec = field(default_factory=RiskSpec)
    selector: bool = True
    presentation: PresentationSpec = field(default_factory=PresentationSpec)
    long_ego: LongEgoSpec = field(default_factory=LongEgoSpec)
    risk_gate: Optional[RiskGateSpec] = None              # None: the selector's pick on every tick
    wide_camera: Optional[WideCameraSpec] = None          # None: every camera is presented by the policy alone
    licence: str = "TBD"
    weights_licence: str = "TBD"
    notes: Dict[str, str] = field(default_factory=dict)   # free text per field, e.g. {"long_ego": "a later revision"}

    def validate(self) -> "ReleaseSpec":
        if self.schema != SCHEMA:
            raise ValueError(f"release schema {self.schema!r}; this package reads {SCHEMA!r}")
        if self.heads_dtype not in HEADS_DTYPES:
            raise ValueError(f"heads_dtype {self.heads_dtype!r}: one of {HEADS_DTYPES}")
        for part in (self.stream, self.risk, self.presentation, self.long_ego):
            part.validate()
        if self.wide_camera is not None:
            self.wide_camera.validate()
        if self.risk_gate is not None:
            self.risk_gate.validate()
        return self

    @property
    def torch_heads_dtype(self):
        import torch
        return getattr(torch, self.heads_dtype)

    def to_dict(self) -> dict:
        """The `release` block; a model that ships no long-ego component writes `long_ego: null`."""
        d = asdict(self)
        if self.long_ego.family is None:
            d["long_ego"] = None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ReleaseSpec":
        d = dict(d)
        if d.get("long_ego") is None:                     # null: no long-ego component in this release
            d["long_ego"] = {}
        if d.get("wide_camera") is not None and not isinstance(d["wide_camera"], WideCameraSpec):
            d["wide_camera"] = WideCameraSpec(**d["wide_camera"])
        if d.get("risk_gate") is not None and not isinstance(d["risk_gate"], RiskGateSpec):
            d["risk_gate"] = RiskGateSpec(**d["risk_gate"])
        parts = {"stream": StreamSpec, "risk": RiskSpec, "presentation": PresentationSpec, "long_ego": LongEgoSpec}
        kw = {k: (parts[k](**v) if k in parts else v) for k, v in d.items()}
        return cls(**kw).validate()

    @classmethod
    def from_config(cls, config, defaults: Optional["ReleaseSpec"] = None) -> "ReleaseSpec":
        """The config's `release` block over `defaults` (field by field); the defaults alone when there is none."""
        base = (defaults or cls()).to_dict()
        block = config.get("release") if isinstance(config, dict) else getattr(config, "release", None)
        for k, v in (block or {}).items():
            if k in ("long_ego", "wide_camera", "risk_gate") and (v is None or base.get(k) is None):
                base[k] = v
                continue
            base[k] = {**base[k], **v} if isinstance(base.get(k), dict) and isinstance(v, dict) else v
        return cls.from_dict(base)


def badas31_defaults(active: int = 2) -> ReleaseSpec:
    """BADAS-3.1's spec when a checkpoint carries no `release` block (a research checkpoint): bf16 heads (validated), no
    risk offset (the offset is the release's, per checkpoint), no long-ego component."""
    return ReleaseSpec(model="badas-3.1", heads_dtype="bfloat16",
                       stream=StreamSpec(phases=2, kv_tubelets=8 - int(active), active=int(active)),
                       risk=RiskSpec(threshold=0.75, sustain_k=1, logit_offset=0.0), selector=True,
                       presentation=PresentationSpec(input_px=256), long_ego=LongEgoSpec())


class SustainedAlert:
    """The spec's alert rule over a stream of (offset-applied) risk probabilities: on at a tick when the minimum of the
    last `sustain_k` ticks is above `threshold`."""

    def __init__(self, risk: RiskSpec):
        self.threshold, self.k = float(risk.threshold), int(risk.sustain_k)
        self.recent = []

    def reset(self) -> None:
        self.recent = []

    def push(self, prob: float) -> bool:
        self.recent = (self.recent + [float(prob)])[-self.k:]
        return len(self.recent) == self.k and min(self.recent) > self.threshold


__all__ = ["SCHEMA", "ReleaseSpec", "RiskGateSpec", "WideCameraSpec", "StreamSpec", "RiskSpec", "PresentationSpec", "LongEgoSpec", "SustainedAlert",
           "badas31_defaults"]
