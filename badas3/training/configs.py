"""Typed training configuration for BADAS-3.0 fine-tuning.

One `TrainConfig` per run. Every task reads the shared sections (model, data,
amp, ddp) plus its own section (`trajectory`, `pose_speed`, `risk`, `stitcher`).
Defaults are the hyperparameters that produced the shipped weights where those
are recoverable from the reference runs (see docs/TRAINING.md for provenance).

    cfg = TrainConfig.from_yaml("cfg.yaml")
    cfg.trajectory.lr_head          # 5e-6
    cfg.to_yaml("resolved.yaml")
"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Optional


# ============================================================================ shared
@dataclass
class AmpConfig:
    """Autocast for the backbone forward. Heads always run in float32."""
    enabled: bool = True
    dtype: str = "bfloat16"          # bfloat16 | float16


@dataclass
class DDPConfig:
    """torch.distributed settings; the launcher (torchrun) sets RANK / WORLD_SIZE / LOCAL_RANK."""
    enabled: bool = False
    backend: str = "nccl"
    find_unused_parameters: bool = False


@dataclass
class DataConfig:
    """A V3 manifest (parquet) plus the directory that holds its 16x256x256 clips."""
    manifest: Optional[str] = None
    clips_root: Optional[str] = None
    val_frac: float = 0.05           # uuid-level random split when val_uuids_file is None
    val_uuids_file: Optional[str] = None
    max_rows: Optional[int] = None
    batch_size: int = 4              # per process; the shipped run used 4 x 8 GPUs = 32
    workers: int = 4
    seed: int = 0


# ============================================================================ per head
@dataclass
class TrajectoryConfig:
    """Two-phase recipe of the anchored K=6 trajectory head (train_from_config port)."""
    head_warmup_steps: int = 500     # phase A: backbone frozen, head only
    full_ft_steps: int = 8500        # phase B: backbone unfrozen, joint schedule
    lr_head: float = 5.0e-6
    lr_backbone: float = 5.0e-7
    weight_decay: float = 1.0e-4
    classifier_weight: float = 0.5   # mode-classifier CE weight
    huber_beta_m: float = 1.0        # Huber transition, metres, on integrated xy
    use_past_pose: bool = True       # feed the (20, 7) ego history to the head
    past_pose_drop_prob: float = 0.5 # per-sample replacement of the history by the null block
    distill_temp: Optional[float] = None   # None = hard CE on the best mode
    grad_clip: float = 1.0
    schedule: str = "cosine"         # cosine | wsd | constant
    wsd_decay_frac: float = 0.15
    val_every: int = 500
    val_subsample: int = 2000
    log_every: int = 25
    early_stop_patience: int = 10    # validations without improvement; 0 disables
    save_release_on_best: bool = True


@dataclass
class PoseSpeedConfig:
    """Pose and speed heads trained on cached pooled features (train_heads_cached port)."""
    cache_dir: Optional[str] = None
    heads: tuple = ("speed", "pose")
    epochs: int = 8
    batch_size: int = 24
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    val_frac: float = 0.02           # val = max(val_min, N * val_frac) cached windows
    val_min: int = 2000
    reinit_heads: bool = False       # False = continue from the loaded model's heads
    workers: int = 6
    log_every: int = 200


@dataclass
class RiskConfig:
    """Risk head: hard label BCE blended with an optional teacher soft target (risk_task port)."""
    windows_csv: Optional[str] = None      # columns: wid, target [, soft] [, src]
    clips_dir: Optional[str] = None        # {wid}.mp4, 16 frames 256x256 8 Hz
    teacher_glob: Optional[str] = None     # json files {wid: prob}; None = hard labels only
    lam_distill: float = 0.5               # (1 - lam) BCE(hard) + lam BCE(soft)
    lr_head: float = 1.0e-4
    lr_backbone: float = 0.0               # 0 = backbone frozen (head only)
    weight_decay: float = 1.0e-4
    batch_size: int = 8
    steps: int = 6000
    schedule: str = "constant"
    grad_clip: float = 1.0
    val_frac_groups: float = 0.01          # fraction of SOURCE VIDEOS held out
    val_windows: int = 4000
    val_every: int = 250
    log_every: int = 25
    warm_start: bool = True                # False re-initialises the risk head
    workers: int = 6


@dataclass
class StitcherConfig:
    """Trajectory-assembly stitcher on per-window npz sequences (stitcher_train port)."""
    train_globs: tuple = ()                # npz globs; see badas3.training.data.stitcher
    val_globs: tuple = ()                  # empty = hash split 1/val_hash_mod of train files
    val_hash_mod: int = 20
    context_windows: int = 8               # S
    window_stride: int = 2                 # take every n-th extracted window (0.5 s x 2 = 1 s)
    gt_y_sign: float = 1.0                 # +1: GT is (fwd, left); -1: legacy (fwd, right) corpora
    speed_factor: float = 1.0               # multiplies fused speed in the rollout (reference run: 1.077)
    epochs: int = 8
    batch_size: int = 16
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    cosine: bool = True
    ema_decay: float = 0.0                 # > 0 validates / saves the EMA weights
    warm_start: bool = True
    horizons_s: tuple = (0.5, 1.0, 2.0, 4.0, 8.0)
    turn_weight: float = 4.0               # extra weight on samples turning > 10 deg
    huber_delta_yaw: float = 0.1
    xy_weight: float = 0.3
    nll_weight: float = 0.05
    residual_reg: float = 0.01
    pitch_weight: float = 0.3
    rate_weight: float = 0.0
    turn_sample: bool = False              # oversample sharp-turn chunks instead of loss weighting
    workers: int = 4
    log_every: int = 50
    max_steps: Optional[int] = None        # cap per run (smoke tests)


# ============================================================================ data builders
@dataclass
class NexarCollisionBuildConfig:
    """Risk windows from the public Nexar Collision Prediction dataset."""
    root: Optional[str] = None             # local copy (train/{positive,negative}); None = download
    out_dir: Optional[str] = None
    horizon_s: float = 1.5                 # window end within this many seconds BEFORE the event -> 1
    negative_gap_s: float = 5.0            # window end more than this before the event -> 0
    stride_s: float = 0.5
    first_anchor_s: float = 2.0
    negative_stride_s: float = 1.0         # anchor stride inside negative videos
    event_column: str = "time_of_event"    # or time_of_alert
    limit: Optional[int] = None            # this many videos, half positive (and only those are downloaded); None = all


@dataclass
class PhysicalAIBuildConfig:
    """V3 windows from NVIDIA PhysicalAI-AV front camera + egomotion."""
    root: Optional[str] = None             # extracted clips (see data/physicalai.py layouts)
    out_dir: Optional[str] = None
    window_stride_s: float = 1.0
    first_anchor_s: float = 2.0
    hf_chunks: tuple = ()                  # chunk ids to download when root has no clips
    limit: Optional[int] = None


@dataclass
class StitcherExtractConfig:
    """Per-window stitcher training data from long videos with a GT track."""
    videos: Optional[str] = None           # glob of long mp4s
    gt_suffix: str = ".egomotion.parquet"  # beside each video; parquet (timestamp,x,y,z,q*) or npz (gt, gt_t)
    out_dir: Optional[str] = None
    stride_frames: int = 4                 # 0.5 s at 8 Hz
    limit: Optional[int] = None


# ============================================================================ root
@dataclass
class TrainConfig:
    task: str = "trajectory"               # trajectory | pose_speed | risk | stitcher | cache | build_* | extract_stitcher
    model: Optional[str] = None            # HF id or local dir for from_pretrained; None = random init
    out_dir: str = "runs/badas3_finetune"
    device: str = "cuda"
    seed: int = 0
    backbone_num_hidden_layers: Optional[int] = None   # override (smoke tests only)
    amp: AmpConfig = field(default_factory=AmpConfig)
    ddp: DDPConfig = field(default_factory=DDPConfig)
    data: DataConfig = field(default_factory=DataConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    pose_speed: PoseSpeedConfig = field(default_factory=PoseSpeedConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    stitcher: StitcherConfig = field(default_factory=StitcherConfig)
    nexar_collision: NexarCollisionBuildConfig = field(default_factory=NexarCollisionBuildConfig)
    physicalai: PhysicalAIBuildConfig = field(default_factory=PhysicalAIBuildConfig)
    stitcher_extract: StitcherExtractConfig = field(default_factory=StitcherExtractConfig)

    # ------------------------------------------------------------------ (de)serialisation
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainConfig":
        return _build(cls, d)

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        import yaml
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))

    def to_yaml(self, path: str) -> None:
        import yaml
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    def override(self, dotted: str, value: str) -> None:
        """Set `a.b.c` from a string, cast to the field's current type (CLI --set)."""
        obj, *parts = [self] + dotted.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        cur = getattr(obj, parts[-1])
        setattr(obj, parts[-1], _cast_like(cur, value))


def _build(cls, d: dict[str, Any]):
    kw = {}
    names = {f.name: f for f in fields(cls)}
    for k, v in d.items():
        if k not in names:
            raise KeyError(f"unknown config key {k!r} for {cls.__name__}")
        sub = _dataclass_for(names[k])
        if sub is not None and isinstance(v, dict):
            kw[k] = _build(sub, v)
        elif isinstance(v, list) and _is_tuple_field(names[k]):
            kw[k] = tuple(v)
        else:
            kw[k] = v
    return cls(**kw)


def _dataclass_for(f: dataclasses.Field):
    fac = f.default_factory if f.default_factory is not dataclasses.MISSING else None
    if fac is not None and is_dataclass(fac):
        return fac
    return None


def _is_tuple_field(f: dataclasses.Field) -> bool:
    return f.type in ("tuple", tuple) or (isinstance(f.default, tuple))


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def _cast_like(cur, value: str):
    if isinstance(cur, bool):
        return str(value).lower() in ("1", "true", "yes", "y")
    if isinstance(cur, int) and not isinstance(cur, bool):
        return int(value)
    if isinstance(cur, float):
        return float(value)
    if isinstance(cur, (tuple, list)):
        return tuple(_auto(v) for v in str(value).split(","))
    if cur is None:
        return None if str(value).lower() in ("none", "null", "") else _auto(value)
    return value


def _auto(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


__all__ = ["TrainConfig", "AmpConfig", "DDPConfig", "DataConfig", "TrajectoryConfig", "PoseSpeedConfig",
           "RiskConfig", "StitcherConfig", "NexarCollisionBuildConfig", "PhysicalAIBuildConfig",
           "StitcherExtractConfig"]
