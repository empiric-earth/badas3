"""BADAS-3.0 configuration.

One config describes the whole multi-task model: the video backbone, the four
task heads that read its tokens, the trajectory-assembly stitcher, the input
contract every head shares, and the geometric conventions of every output.
Conventions live here as machine-readable fields, not prose, so processors,
post-processing and exporters read them instead of re-implementing them.
"""
from __future__ import annotations

from transformers import PretrainedConfig


class BADAS3Config(PretrainedConfig):
    model_type = "badas3"

    def __init__(
        self,
        # ---- backbone: NWM v0.1 ViT-G (V-JEPA2 encoder)
        backbone: dict | None = None,
        feature_dim: int = 1408,
        # ---- shared input contract
        num_frames: int = 16,
        fps: float = 8.0,
        image_size: int = 256,
        image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        image_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        resize_mode: str = "squash_area",          # plain resize, aspect squashed, cv2 INTER_AREA
        window_anchor: str = "end",                # a window at anchor t covers [t - 1.875 s, t]
        # ---- token pooling shared by the pose, speed and stitcher heads
        token_grid: tuple[int, int, int] = (8, 16, 16),   # (T', H', W') tokens from 16x256x256
        pool: int = 4,                                     # 4x4 spatial mean -> 128 tokens
        # ---- heads
        trajectory: dict | None = None,
        pose: dict | None = None,
        speed: dict | None = None,
        risk: dict | None = None,
        stitcher: dict | None = None,
        # ---- output conventions
        dt: float = 0.1,                           # every control / trajectory grid is 10 Hz
        frame: str = "forward_left",               # x forward, y left (FLU), yaw counter-clockwise positive
        speed_transform: str = "exp_minus_0.1",    # speed_mps = exp(head_output) - 0.1, clamped at 0
        speed_default_source: str = "head",        # head | sensor | fewshot
        standstill_gate_mps: float = 0.5,          # stitcher zeroes yaw rate below this fused speed
        risk_smoothing: dict | None = None,
        # ---- lineage
        lineage: dict | None = None,
        **kwargs,
    ):
        self.backbone = backbone or {
            "hidden_size": 1408, "num_hidden_layers": 40, "num_attention_heads": 22,
            "mlp_ratio": 4.363636363636364, "crop_size": 256, "frames_per_clip": 16,
            "patch_size": 16, "tubelet_size": 2, "in_chans": 3, "qkv_bias": True,
            "layer_norm_eps": 1e-6, "hidden_act": "gelu", "attn_implementation": "sdpa",
            "name": "nwm-v0.1-vitg-256-fpc16",
        }
        self.feature_dim = feature_dim
        self.num_frames = num_frames
        self.fps = fps
        self.image_size = image_size
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.resize_mode = resize_mode
        self.window_anchor = window_anchor
        self.token_grid = list(token_grid)
        self.pool = pool
        # `trajectory["selector"]`, when present, describes the K-way selector that ranks the K candidates
        # (3.2.0): {"kind": "ensemble_residual", "n_members", "member": {"D", "num_heads", "traj_emb_dim",
        # "ffn_mult", "block_schedule"}, "slow_index", "slow_bias", "risk_mean_logit", "risk_std_logit"}.
        # The selector reads the head's own classifier and the package risk head; the 3.1.0 keys
        # "use_risk_feature" / "risk_hidden" / "risk_num_heads" (own risk head) are refused.
        # Absent: the head's own linear classifier ranks.
        self.trajectory = trajectory or {
            "num_modes": 6, "horizon_steps": 64, "control_dim": 2, "hidden": 256,
            "num_heads": 8, "num_layers": 3, "past_pose_len": 20, "past_pose_dim": 7,
            "representation": "a_kappa_unicycle",
        }
        self.pose = pose or {"depth": 3, "degree": 1, "hidden": 256, "steps": 19}
        self.speed = speed or {"depth": 3, "hidden": 256}
        self.risk = risk or {"hidden": 512, "num_heads": 8}
        self.stitcher = stitcher or {"width": 256, "num_layers": 3, "num_heads": 4,
                                     "context_windows": 8, "stride_s": 0.5}
        self.dt = dt
        self.frame = frame
        self.speed_transform = speed_transform
        self.speed_default_source = speed_default_source
        self.standstill_gate_mps = standstill_gate_mps
        self.risk_smoothing = risk_smoothing or {
            "enabled": True, "max_history": 10, "spike_threshold": 0.4, "spike_baseline": 0.3,
            "spike_dampening": 0.15, "alpha_rise": 0.7, "alpha_fall": 0.3, "alpha_normal": 0.2,
            "max_change": 0.2,
        }
        self.lineage = lineage or {}
        super().__init__(**kwargs)

    # convenience
    @property
    def num_tokens(self) -> int:
        t, h, w = self.token_grid
        return t * h * w

    @property
    def num_pooled_tokens(self) -> int:
        t, h, w = self.token_grid
        return t * (h // self.pool) * (w // self.pool)

    @property
    def window_seconds(self) -> float:
        return self.num_frames / self.fps


__all__ = ["BADAS3Config"]
