"""SimWAM adapter (H-EmbodVis/SimWAM, MIT — arXiv:2608.07468) (#263).

Wraps the released ``SimWAM`` / ``SimWAM-RL`` checkpoints so the crash bench
and (later, #267) the navtest numpy export can score them like any other
roster model. Verified against the cloned source at
https://github.com/H-EmbodVis/SimWAM (commit pinned in ``ticket263-*`` memory):

    src/simwam/models/wan22/simwam.py    — SimWAM.infer_action, encode_prompt
    src/simwam/datasets/navsim/navsim_dataset.py — ego-state + prompt + denorm

Constraints (from upstream ``pyproject.toml``): Python >= 3.10, transformers
== 4.49.0, no exotic CUDA extension at *inference* time (``deepspeed`` and
``triton`` are training-time only in practice; loading + ``infer_action`` do
not require flash-attn). This does NOT match our main env, so — same pattern
as Alpamayo-R1 (#76) — this adapter is meant to be imported from a dedicated
uv venv at ``third_party/simwam/.venv`` cloned from the upstream repo, e.g.::

    uv venv third_party/simwam/.venv --python 3.10
    uv pip install --project third_party/simwam -r requirements.txt
    uv pip install --project third_party/simwam -e navsim --no-deps
    uv pip install --project third_party/simwam -e . --no-deps
    uv run --project third_party/simwam python scripts/dump_predictions_simwam.py ...

**Why this adapter never touches the NAVSIM devkit for the crash bench.**
On ``navtest``-style single-image inference the model runs
``infer_mode="action_only"`` (no future-frame generation — the whole point
of the isolated-attention design). ``SimWAM.infer_action`` takes a plain
``[1,3,H,W]`` image tensor, an 8-D ``proprio`` vector, and either a text
``prompt`` (goes through ``encode_prompt``, which needs the T5 encoder
loaded — fine for a one-off, we are not training) or a cached
``context``/``context_mask``. The action-space denormalization
(``NavSimVideoDataset.denorm_odo``) uses **fixed hard-coded bounds**, not
per-dataset statistics — confirmed at ``navsim_dataset.py:173-176``
("NavSimVideoDataset ignores `pretrained_norm_stats`/`stats_cache_path`;
action normalization uses fixed odo bounds.") and reproduced verbatim below.
So nothing here requires staging NAVSIM's sensor blobs / nuPlan maps; those
are only needed for the ticket's acceptance-criterion-1 smoke test, which
must go through SimWAM's own eval harness (``experiments/navsim/eval_navsim.py``)
against one staged navtest log.

**Ego-state mapping (8-D), resolved from code, not the paper's prose.**
``NavSimVideoDataset._extract_ego_features`` (navsim_dataset.py:506-514)
builds ``state = cat([velocity(2), acceleration(2), driving_command(4-D
one-hot)])`` = 8-D. The paper text says "velocity, acceleration, and yaw
rate" — that is wrong/imprecise; there is no yaw rate in the actual state
vector, and the one-hot navigation command is not mentioned in the prose at
all. Nexar's frozen crash-bench windows carry no route/goal-intent signal,
so ``driving_command`` is zero-filled here — a documented approximation, not
a fabricated intent, and the reason this row is not asterisked (no camera or
frame-count contract violation, only a missing conditioning input the model
tolerates: NAVSIM's one-hot degrades gracefully to "no preference" at
all-zero, unlike an invented steering command).

**Trajectory head geometry.** ``future_action_horizon=8``, ``video_size:
[384, 672]`` for the ``navsim_uncond_front_384x672_1e-4`` task (the SFT
checkpoint's own training task), ``trajectory_mode: absolute`` — the model's
output is 8 ABSOLUTE (x, y, heading) waypoints in the t=0 ego frame at 0.5 s
spacing (2 Hz, 4 s), not adjacent-frame deltas. No SE(2) integration needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from badas_autonomy.core.models.registry import register_adapter

DEFAULT_SFT_CKPT = "SimWAM.pt"
DEFAULT_RL_CKPT = "SimWAM-RL.pt"
IMAGE_HW = (384, 672)          # (H, W), multiples of 16 as SimWAM's DiT requires
ACTION_HORIZON = 8             # 8 waypoints
ACTION_DT_S = 0.5              # 2 Hz
ACTION_DIM = 3                 # (x, y, heading)
STATE_DIM = 8                  # velocity(2) + acceleration(2) + driving_command(4)

# Fixed odo bounds, reproduced verbatim from
# simwam/src/simwam/datasets/navsim/navsim_dataset.py::norm_odo/denorm_odo
# (absolute trajectory_mode branch — NOT the `_REL_*` relative-mode constants).
_ODO_X_BIAS, _ODO_X_RANGE = 1.57, 66.74
_ODO_Y_BIAS, _ODO_Y_RANGE = 19.68, 42.0
_ODO_H_BIAS, _ODO_H_RANGE = 1.67, 3.53


def denorm_odo(normalized_trajectory: np.ndarray) -> np.ndarray:
    """Inverse of SimWAM's fixed (data-independent) action normalization.

    ``normalized_trajectory``: (..., 3) in [-1, 1]. Returns (..., 3) absolute
    (x, y, heading) in the t=0 ego frame, metres/radians.
    """
    x = (normalized_trajectory[..., 0:1] + 1) / 2 * _ODO_X_RANGE - _ODO_X_BIAS
    y = (normalized_trajectory[..., 1:2] + 1) / 2 * _ODO_Y_RANGE - _ODO_Y_BIAS
    h = (normalized_trajectory[..., 2:3] + 1) / 2 * _ODO_H_RANGE - _ODO_H_BIAS
    return np.concatenate([x, y, h], axis=-1)


def build_ego_state(velocity_xy: np.ndarray, acceleration_xy: np.ndarray,
                    driving_command: np.ndarray | None = None) -> np.ndarray:
    """The 8-D ``proprio`` vector SimWAM expects: v(2) + a(2) + cmd_onehot(4).

    ``driving_command`` defaults to an all-zero one-hot ("no route
    preference") for Nexar windows, which carry no goal/route intent —
    a documented approximation (see module docstring), not a real signal.
    """
    velocity_xy = np.asarray(velocity_xy, dtype=np.float32).reshape(2)
    acceleration_xy = np.asarray(acceleration_xy, dtype=np.float32).reshape(2)
    cmd = (np.zeros(4, dtype=np.float32) if driving_command is None
           else np.asarray(driving_command, dtype=np.float32).reshape(4))
    return np.concatenate([velocity_xy, acceleration_xy, cmd], axis=0)


def resample_to_crash_bench_horizon(
    waypoints_xy: np.ndarray, future_len: int = 64, hz: float = 10.0,
) -> np.ndarray:
    """SimWAM's native 8 waypoints @ 2 Hz / 4 s -> the crash bench's
    ``FUTURE_LEN=64`` @ 10 Hz / 6.4 s (``viz/adapters.py``).

    Documented resampling choice (record in the PR, per #262's spec):
    linear interpolation from the t=0 origin through the 8 native points
    (0.5 s ... 4.0 s) onto the 0.1 s grid up to 4.0 s (40 steps), then
    constant-velocity extrapolation of the final native segment
    (3.5 s -> 4.0 s) for the remaining 4.1 s ... 6.4 s (24 steps). This is
    the least-fabricating choice available: it never invents a maneuver,
    only continues the model's own last heading/speed past its horizon.
    """
    waypoints_xy = np.asarray(waypoints_xy, dtype=np.float64)
    if waypoints_xy.shape != (ACTION_HORIZON, 2):
        raise ValueError(f"expected ({ACTION_HORIZON}, 2), got {waypoints_xy.shape}")
    native_t = np.arange(1, ACTION_HORIZON + 1) * ACTION_DT_S       # 0.5 .. 4.0
    origin = np.zeros((1, 2), dtype=np.float64)
    pts_t = np.concatenate([[0.0], native_t])
    pts_xy = np.concatenate([origin, waypoints_xy], axis=0)

    out_t = np.arange(1, future_len + 1) / hz                       # 0.1 .. 6.4
    in_horizon = out_t <= native_t[-1] + 1e-9
    out_xy = np.empty((future_len, 2), dtype=np.float64)
    out_xy[in_horizon, 0] = np.interp(out_t[in_horizon], pts_t, pts_xy[:, 0])
    out_xy[in_horizon, 1] = np.interp(out_t[in_horizon], pts_t, pts_xy[:, 1])

    if (~in_horizon).any():
        v = (pts_xy[-1] - pts_xy[-2]) / ACTION_DT_S                  # last segment velocity
        dt_beyond = out_t[~in_horizon] - native_t[-1]
        out_xy[~in_horizon] = pts_xy[-1] + v[None, :] * dt_beyond[:, None]
    return out_xy


def image_to_model_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 RGB -> [1, 3, H, W] float in [-1, 1], resized to
    SimWAM's (384, 672) if not already that shape (a plain resize/stretch,
    the same "no un-squish fabrication" convention as the Alpamayo adapter —
    see ``v3_window_loader.py`` — extended to a different target aspect)."""
    import torch.nn.functional as F

    t = torch.from_numpy(rgb_uint8).permute(2, 0, 1).float() / 127.5 - 1.0
    t = t.unsqueeze(0)
    if t.shape[-2:] != IMAGE_HW:
        t = F.interpolate(t, size=IMAGE_HW, mode="bilinear", align_corners=False)
    return t


@register_adapter("simwam")
@dataclass
class SimWAMAdapter:
    """Inference-only adapter around a released SimWAM checkpoint.

    Attributes
    ----------
    ckpt : str
        Path to ``SimWAM.pt`` (SFT) or ``SimWAM-RL.pt`` (RL). The released
        files are full merged checkpoints (12.04 GB each), so no separate
        ``preprocess_action_dit_backbone.py`` pass is needed at inference —
        ``_load_model_checkpoint``'s ``strict=False`` overlay covers the
        whole ``mot``/``dit`` state dict.
    model_id, tokenizer_model_id : str
        The Wan2.2 backbone HF repos SimWAM's ``create_simwam`` initializes
        the video expert / T5 tokenizer from (``configs/model/simwam_navsim.yaml``).
    device : str
    num_inference_steps, seed : sampling params for the action flow-matching
        ODE (paper default 20 steps).
    """
    ckpt: str
    model_id: str = "Wan-AI/Wan2.2-TI2V-5B"
    tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B"
    device: str = "cuda:0"
    num_inference_steps: int = 20
    seed: int = 42

    def __post_init__(self) -> None:
        self._model: Any = None

    @property
    def label(self) -> str:
        import os
        base = os.path.basename(self.ckpt).lower()
        if "rl" in base:
            return "simwam_rl_argmax"
        return "simwam_sft_argmax"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from simwam.models.wan22.simwam import SimWAM
        except ImportError as e:
            raise ImportError(
                "simwam is not importable from the current Python. Run this "
                "adapter from the dedicated venv/PYTHONPATH set up per the "
                "module docstring."
            ) from e
        # Deliberately NOT importing simwam.runtime (pulls in trainer_tensorboard
        # -> omegaconf/hydra) or experiments/navsim/eval_navsim.py (hydra-decorated
        # at import time). Neither omegaconf nor hydra is otherwise needed for
        # this inference path — see ticket #263: hydra-core/omegaconf 1.x/2.x all
        # pin antlr4-python3-runtime==4.9.*, which has been pulled from PyPI, so
        # they cannot currently be installed at all. Calling SimWAM.from_wan22_pretrained
        # directly (create_simwam's own implementation, replicated here) and
        # inlining _load_model_checkpoint avoids the dependency entirely.

        video_dit_config = {
            "has_image_input": False, "patch_size": [1, 2, 2], "in_dim": 48,
            "hidden_dim": 3072, "ffn_dim": 14336, "freq_dim": 256,
            "text_dim": 4096, "out_dim": 48, "num_heads": 24,
            "attn_head_dim": 128, "num_layers": 30, "eps": 1.0e-06,
            "seperated_timestep": True, "require_clip_embedding": False,
            "require_vae_embedding": False, "fuse_vae_embedding_in_latents": True,
            "use_gradient_checkpointing": False,
            "video_attention_mask_mode": "first_frame_causal",
            "action_conditioned": False, "action_dim": ACTION_DIM,
            "action_group_causal_mask_mode": "group_diagonal",
        }
        action_dit_config = {
            "action_dim": ACTION_DIM, "hidden_dim": 1024, "ffn_dim": 4096,
            "num_heads": 24, "attn_head_dim": 128, "num_layers": 30,
            "text_dim": 4096, "freq_dim": 256, "eps": 1.0e-06,
            "use_gradient_checkpointing": False,
        }
        action_scheduler = {
            "train_shift": 5.0, "infer_shift": 5.0, "num_train_timesteps": 1000,
            "prediction_type": "velocity", "sigma_clamp_min": 0.1,
        }
        model = SimWAM.from_wan22_pretrained(
            device=self.device, torch_dtype=torch.bfloat16,
            model_id=self.model_id, tokenizer_model_id=self.tokenizer_model_id,
            tokenizer_max_len=128, load_text_encoder=True,  # need encode_prompt
            proprio_dim=STATE_DIM,
            # False: the redirected DiffSynth-Studio/Wan-Series-Converted-Safetensors
            # repo (.safetensors filenames) is a different mirror than the one we
            # staged (Wan-AI/Wan2.2-TI2V-5B's original .pth filenames); True made
            # require_downloading() true for the VAE/text-encoder configs and the
            # loader tried (and failed, offline) to pull them via modelscope.
            redirect_common_files=False,
            video_dit_config=video_dit_config, action_dit_config=action_dit_config,
            action_dit_pretrained_path=None, skip_dit_load_from_pretrain=True,
            mot_checkpoint_mixed_attn=True,
            video_train_shift=5.0, video_infer_shift=5.0, video_num_train_timesteps=1000,
            action_train_shift=action_scheduler["train_shift"],
            action_infer_shift=action_scheduler["infer_shift"],
            action_num_train_timesteps=action_scheduler["num_train_timesteps"],
            action_prediction_type=action_scheduler["prediction_type"],
            action_sigma_clamp_min=action_scheduler["sigma_clamp_min"],
        )
        self._load_model_checkpoint_impl(model, self.ckpt)
        self._model = model.to(self.device).eval()
        print(f"[simwam] loaded {self.ckpt} into {self.device}", flush=True)

    @staticmethod
    def _load_model_checkpoint_impl(model, ckpt: str) -> None:
        """Inlined from experiments/navsim/eval_navsim.py::_load_model_checkpoint
        (see module docstring for why we don't import that file directly)."""
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        if "mot" in payload and hasattr(model, "mot"):
            model.mot.load_state_dict(payload["mot"], strict=False)
        elif "dit" in payload and hasattr(model, "dit"):
            model.dit.load_state_dict(payload["dit"], strict=False)
        elif "dit" in payload and hasattr(model, "video_expert"):
            model.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing supported model weights (`mot` or `dit`): {ckpt}")
        if getattr(model, "proprio_encoder", None) is not None and "proprio_encoder" in payload:
            model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)

    @torch.no_grad()
    def predict(self, image_rgb_uint8: np.ndarray, velocity_xy: np.ndarray,
               acceleration_xy: np.ndarray,
               driving_command: np.ndarray | None = None) -> np.ndarray:
        """One clip -> (8, 2) native xy waypoints in the t=0 ego frame."""
        self._ensure_loaded()
        img = image_to_model_tensor(image_rgb_uint8)
        state = torch.from_numpy(
            build_ego_state(velocity_xy, acceleration_xy, driving_command)
        )
        prompt = (
            "A high-quality, photorealistic dashboard camera view of "
            "autonomous driving. Based on the past 2 seconds videos, predict "
            "and generate the next 4 seconds of realistic driving "
            "continuation, Maintain temporal consistency, stable camera "
            "perspective, natural motion flow without jitter or artifacts, "
            "clear details, and realistic physics. "
        )  # navsim_dataset.py::build_prompt_fixed(use_dynamic_prompt=False)
        out = self._model.infer_action(
            prompt=prompt, input_image=img, action_horizon=ACTION_HORIZON,
            proprio=state, num_inference_steps=self.num_inference_steps,
            seed=self.seed, rand_device="cpu",
        )
        action = out["action"].detach().cpu().numpy()
        if action.ndim == 3:
            action = action[0]
        abs_traj = denorm_odo(action)          # (8, 3): x, y, heading
        return abs_traj[:, :2]

    @torch.no_grad()
    def predict_pose(self, image_rgb_uint8: np.ndarray, velocity_xy: np.ndarray,
                     acceleration_xy: np.ndarray,
                     driving_command: np.ndarray | None = None) -> np.ndarray:
        """One scene -> (8, 3) [x, y, heading] in SimWAM's own native frame (#267).

        Unlike :meth:`predict` (crash bench, xy-only, our own re-anchoring
        convention), this keeps the model's own heading column and does NOT
        resample or extrapolate: SimWAM's native 8 waypoints @ 2 Hz / 4.0 s IS
        navtest's PDM scoring horizon exactly (4.0 s), so nothing here needs the
        crash bench's `resample_to_crash_bench_horizon`.

        **Why no frame conversion runs on the output (no `to_navsim_poses`,
        no `derive_heading`, no rear-axle offset).** Every other roster model on
        navtest (D2, F2, our own heads) emits xy trained on Nexar/NVIDIA poses
        in OUR frame convention and needs `evaluation.navsim_adapter` to convert
        into NavSim's [x, y, heading] rear-axle frame. SimWAM is different: its
        training TARGET is built directly from NAVSIM's own ego-pose chain
        (`navsim_dataset.py::_extract_ego_features`/target construction reads
        NAVSIM's own `Trajectory`/pose objects), so `trajectory_mode: absolute`
        already means "NavSim's own x-forward/y-left, rear-axle-at-t0 frame" —
        there is no second convention to reconcile. This is the hypothesis the
        acceptance-criterion-1 smoke test (#267) exists to falsify: if SimWAM's
        own eval harness and this method disagree beyond tolerance on the same
        real scene, the disagreement IS a wrong frame assumption here, and this
        method must change, not the smoke test's tolerance.
        """
        self._ensure_loaded()
        img = image_to_model_tensor(image_rgb_uint8)
        state = torch.from_numpy(
            build_ego_state(velocity_xy, acceleration_xy, driving_command)
        )
        prompt = (
            "A high-quality, photorealistic dashboard camera view of "
            "autonomous driving. Based on the past 2 seconds videos, predict "
            "and generate the next 4 seconds of realistic driving "
            "continuation, Maintain temporal consistency, stable camera "
            "perspective, natural motion flow without jitter or artifacts, "
            "clear details, and realistic physics. "
        )
        out = self._model.infer_action(
            prompt=prompt, input_image=img, action_horizon=ACTION_HORIZON,
            proprio=state, num_inference_steps=self.num_inference_steps,
            seed=self.seed, rand_device="cpu",
        )
        action = out["action"].detach().cpu().numpy()
        if action.ndim == 3:
            action = action[0]
        return denorm_odo(action)              # (8, 3): x, y, heading


__all__ = [
    "SimWAMAdapter", "denorm_odo", "build_ego_state",
    "resample_to_crash_bench_horizon", "image_to_model_tensor",
    "DEFAULT_SFT_CKPT", "DEFAULT_RL_CKPT", "STATE_DIM", "ACTION_HORIZON",
]
