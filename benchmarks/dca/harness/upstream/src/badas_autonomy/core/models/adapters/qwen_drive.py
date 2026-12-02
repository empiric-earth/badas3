"""Qwen-Drive-1.0-4B adapter (Qwen/Qwen-Drive-1.0-4B, Apache 2.0, arXiv:2609.00111).

Wraps the released ``qwen_drive`` package (github.com/QwenLM/Qwen-Drive-1.0,
installed as pure-python source on top of a delta env — transformers==5.14.1,
causal-conv1d, flash-linear-attention layered over the alpamayo container via
PYTHONPATH, no image rebuild; see ticket #264) so the crash bench can score
both released checkpoints (``planner-sft``, ``planner-rl``).

**Run outside the model's input contract (#264).** Qwen-Drive-1.0 expects
three camera views (FRONT, FRONT_LEFT, FRONT_RIGHT) at four timestamps
(t-1.5s, t-1.0s, t-0.5s, t-0s) plus ego history/status and a navigation
command. Every Nexar crash-bench clip is front-only. Every trajectory this
adapter produces is out-of-contract and must carry a ``*`` in any table it
appears in, with a footnote naming this violation. The fill choice (same for
both checkpoints, decided 2026-09-04, a routine engineering call per spec
#262 since neither is a judgement the reviewer needs to make):

* **FRONT_LEFT / FRONT_RIGHT** — duplicate the FRONT frames. The released
  ``docs/data.md`` documents no missing-camera / blank-image path, so
  duplication (the same choice ``V3WindowLoader.camera_fill="replicate"``
  makes for Alpamayo-R1) is the closest thing to a supported degraded input.
* **``ego_status.driving_command``** (one-hot ``[left, straight, right,
  unknown]``, feeds the planning expert only through ``ego_status``) —
  ``[0, 0, 0, 1]``, the model's own documented "unknown" class. This IS the
  model's no-command path.
* **``nav_command``** (scalar 0/1/2, feeds the expert's nav embedding AND
  the text instruction; the scene schema has no "unknown" value here) —
  ``0`` ("GO STRAIGHT"), the most neutral default absent route info. Unlike
  ``driving_command`` this is a plain default, not a documented no-input
  path — called out separately here and in the PR.

**Horizon mismatch.** The planning expert emits 5 s @ 10 Hz (50 steps); the
crash bench / ``write_prediction_dump`` contract is fixed at 6.4 s @ 10 Hz
(64 steps, ``FUTURE_LEN`` in ``viz/adapters.py``). The last 14 steps (1.4 s)
are extrapolated at the constant heading/speed of the model's own last two
predicted points — the same convention the bench's full-brake/constant-
velocity controls use to continue a plan past its end (see
``benchmarks/crash_pilot_v1/README.md``, "continuing straight past its end
along the heading of its last 2 m"). Recorded per-row via
``qwen_extrapolated_steps`` should a caller want to audit it; not carried
into the predictions parquet (its schema is fixed).

**Committed pick.** ``num_samples=1`` — the model's single output, per spec
#262 ("committed pick = the model's single output, or its first sample if it
samples"). No best-of-K oracle row is produced here.

**navtest (#268), in addition to the crash bench (#264) above.** The crash
bench runs front-only-by-necessity (Nexar clips carry one camera); navtest has
real FRONT_LEFT/FRONT_RIGHT imagery and a real navigation command, so two
scenes are built here, not one:

* **In-contract** (`qwen_navtest_scene`, ``front_only=False``): FRONT/
  FRONT_LEFT/FRONT_RIGHT are three DISTINCT real cameras (CAM_F0/CAM_L0/
  CAM_R0) at the same four timestamps used everywhere else in this module,
  and ``driving_command`` is NavSim's own real one-hot for the scene — it is
  already ``[left, straight, right, unknown]``, the same 4-way vocabulary
  Qwen-Drive documents, so it is passed straight through rather than forced
  to "unknown" as the crash bench must. ``nav_command`` has no "unknown"
  slot in its own 3-way vocabulary (``0=straight, 1=left, 2=right``), so it is
  derived from the same one-hot: argmax over the three real classes, or
  straight when NavSim itself reports "unknown" (an engineering call, same
  status as the crash bench's nav_command default — NavSim recorded 0
  "unknown" rows out of 12,146 on the 2026-09-04 build, so this path is
  rarely taken in practice).
* **Front-only** (``front_only=True``): the SAME fill choice as the crash
  bench, deliberately, so the two rows differ by exactly one lever (cameras) —
  FRONT_LEFT/FRONT_RIGHT duplicate FRONT, ``driving_command`` is forced to the
  model's own "unknown" class, ``nav_command`` is forced to "straight",
  regardless of what NavSim's real annotation says. This is what makes the
  in-contract-vs-front-only gap a clean measurement of the camera-count cost
  alone (spec #262, ticket #268's scope comment).

**History and ego state** come from ``navsim_egostate.py``'s ``past_pose_ego``
(20, 7) SE(3)-agent-frame array (#129) rather than being recomputed here:
that side-car already handles the quaternion reorder, the rear-axle-adjacent
frame convention and the 23-scene short-history hold the same way every other
navtest row does. Qwen's own 4-frame/1.5 s grid is a strict sub-sample of it
at indices ``[4, 9, 14, 19]`` (t-1.5s, t-1.0s, t-0.5s, t0) — see
``NAVTEST_HISTORY_INDICES`` below; this is the SAME 0.5 s grid the 2 Hz clip
arm's own history already uses (``navsim_cutter.py``'s ``N_HISTORY_2HZ``), so
no new pose-timing derivation happens here, only a re-index.

**Horizon: truncate, do not extrapolate (#268).** The crash
bench's 64-step (6.4 s) contract needs the 50-step (5 s) output EXTENDED (see
above); navtest's PDM scorer needs only 4.0 s of future (40 poses at 10 Hz —
NAVSIM's own ``AbstractAgent`` trajectory contract, and the appendix of
arXiv:2609.00111 confirms the RL reward's own PDM read is over "the 4 s
scoring horizon"). Qwen's 50-step output already covers this, so navtest
truncates the first 40 steps and drops the rest — no extrapolation, no
invented motion past what the model itself predicted.

API used (verified against QwenLM/Qwen-Drive-1.0 src/qwen_drive @ latest,
2026-09-04):

    from qwen_drive import QwenDriveForPlanning, InferenceMode
    from qwen_drive.scene import DrivingScene, CameraFrame

    model = QwenDriveForPlanning.from_pretrained(
        "Qwen-Drive-1.0-4B", planner="Qwen-Drive-1.0-4B/planner-sft",
        dtype=torch.bfloat16, attn_implementation="flash_attention_2",
    ).to("cuda").eval()
    out = model.run(InferenceMode.DIRECT_PLANNING, scene=scene, num_samples=1)
    out.trajectories   # (1, 50, 3) x, y, heading; ego frame at t0; metres/radians
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import time

import numpy as np
import torch

from badas_autonomy.core.models.registry import register_adapter

DEFAULT_CKPT = "Qwen/Qwen-Drive-1.0-4B"
QWEN_FUTURE_LEN = 50          # 5.0 s @ 10 Hz — the model's own output horizon
BENCH_FUTURE_LEN = 64         # 6.4 s @ 10 Hz — write_prediction_dump's FUTURE_LEN
N_HISTORY = 16                # 1.5 s @ 10 Hz, model.config.num_history_points
N_CAM_FRAMES = 4              # t-1.5s, t-1.0s, t-0.5s, t-0s

# Which of our 16 decoded clip frames (8 fps, last frame at t0-0.125s, 0.125s
# stride) land on Qwen's t-1.5/-1.0/-0.5/-0 grid. Exact on three of four —
# 0.125 divides 0.5 evenly — the "current" slot is t0-0.125s, the same
# ~0.125s approximation every front-only adapter in this repo makes for our
# 8 fps clip contract (see v3_window_loader.py's frame-timing note).
_FRONT_FRAME_INDICES = (4, 8, 12, 15)

# Fill choice (documented above and in the PR/ticket #264); same for both checkpoints.
DRIVING_COMMAND_UNKNOWN = (0.0, 0.0, 0.0, 1.0)
NAV_COMMAND_STRAIGHT = 0

# navtest (#268). `past_pose_ego` (navsim_egostate.py) is (20, 7) SE(3)-agent
# poses at 10 Hz, index 19 = t0. These four indices are Qwen's own t-1.5/-1.0/
# -0.5/-0 grid, and they are exactly the 2 Hz clip arm's own history frames
# (navsim_cutter.py's N_HISTORY_2HZ grid) re-indexed into the 20-slot chain,
# not a new pose-timing derivation.
NAVTEST_HISTORY_INDICES = (4, 9, 14, 19)
NAVTEST_FUTURE_LEN = 40  # 4.0 s @ 10 Hz — NavSim's own scoring horizon (#268)


def _yaw_from_sincos(sin_yaw: np.ndarray, cos_yaw: np.ndarray) -> np.ndarray:
    return np.arctan2(sin_yaw, cos_yaw)


def _yaw_from_rotmat(rot: np.ndarray) -> np.ndarray:
    """(N, 3, 3) ego-frame rotation matrices -> (N,) heading (rad), x-forward/y-left."""
    return np.arctan2(rot[:, 1, 0], rot[:, 0, 0])


def _finite_diff(xy: np.ndarray, dt: float) -> np.ndarray:
    """(N, 2) positions -> (N, 2) velocity by central differences, edges one-sided."""
    v = np.empty_like(xy)
    v[1:-1] = (xy[2:] - xy[:-2]) / (2 * dt)
    v[0] = (xy[1] - xy[0]) / dt
    v[-1] = (xy[-1] - xy[-2]) / dt
    return v


def _extend_to_bench_horizon(xy50: np.ndarray) -> np.ndarray:
    """(50, 2) model output -> (64, 2) at the constant heading/speed of the last step.

    See the module docstring's "Horizon mismatch" note.
    """
    assert xy50.shape == (QWEN_FUTURE_LEN, 2), xy50.shape
    step = xy50[-1] - xy50[-2]
    extra = xy50[-1] + step * np.arange(1, BENCH_FUTURE_LEN - QWEN_FUTURE_LEN + 1)[:, None]
    return np.concatenate([xy50, extra], axis=0)


@register_adapter("qwen_drive")
@dataclass
class QwenDriveAdapter:
    """Inference-only adapter around the released Qwen-Drive-1.0-4B checkpoints.

    Attributes
    ----------
    planner : "sft" | "rl"
        Which released Planning Expert head to attach (``planner-sft`` /
        ``planner-rl``). RL only supports ``mode="reasoning_planning"``
        (the model card's requirement); SFT defaults to direct planning.
    mode : "direct_planning" | "reasoning_planning" | None
        Overrides the per-planner default above when set.
    data_root : str
        Eval-set directory (manifest.parquet + clips/) read via the same
        window contract as ``V3WindowLoader`` (#76).
    ckpt : str
        HF repo id or local directory holding the base VLM + both planner
        subdirectories.
    """
    ckpt: str = DEFAULT_CKPT
    planner: str = "sft"
    mode: str | None = None
    device: str = "cuda:0"
    seed: int = 42
    num_steps: int | None = None
    data_root: str | None = None
    # The model card loads with flash_attention_2. Where flash-attn is not
    # installed (the L4 box's qwen_env, #397) "sdpa" is the drop-in: same
    # attention, different kernel, so it costs speed and memory rather than
    # changing the plan. Whichever is used is recorded on the row.
    attn_implementation: str = "flash_attention_2"

    def __post_init__(self):
        if self.planner not in ("sft", "rl"):
            raise ValueError(f"planner {self.planner!r}; use 'sft' | 'rl'")
        self._model: Any = None
        self._loader: Any = None
        self._InferenceMode: Any = None
        self._DrivingScene: Any = None
        self._CameraFrame: Any = None

    @property
    def default_mode(self) -> str:
        # RL's card requires reasoning mode; SFT plans direct by default.
        return "reasoning_planning" if self.planner == "rl" else "direct_planning"

    @property
    def effective_mode(self) -> str:
        return self.mode or self.default_mode

    @property
    def label(self) -> str:
        return f"qwen_drive_{self.planner}_argmax"

    # ────────────────────────── public API ──────────────────────────

    def sample_trajectories_for_clip(self, uuid: str) -> dict:
        """Run the model once on ``uuid``. Returns a dict with:

            pred_xy    : np.ndarray (64, 2)  — ego-frame xy, extrapolated past 5 s
            reasoning  : str | None          — the RL/reasoning-mode CoT, if any
            elapsed_s  : float                — wall time for this clip
        """
        self._ensure_loaded()
        t0 = time.time()
        scene = self._build_scene(uuid)
        out = self._model.run(
            self._InferenceMode(self.effective_mode),
            scene=scene,
            num_samples=1,
            num_steps=self.num_steps,
            seed=self.seed,
        )
        traj = out.trajectories[0]                      # (50, 3) x, y, heading
        pred_xy = _extend_to_bench_horizon(traj[:, :2].astype(np.float64))
        return {
            "uuid": uuid,
            "pred_xy": pred_xy,
            "reasoning": out.reasoning,
            "elapsed_s": time.time() - t0,
        }

    # ───────────────────────── internals ───────────────────────────

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from qwen_drive import QwenDriveForPlanning, InferenceMode
            from qwen_drive.scene import DrivingScene, CameraFrame
        except ImportError as e:
            raise ImportError(
                "qwen_drive is not importable. This adapter needs the delta env "
                "from ticket #264 (transformers==5.14.1, causal-conv1d, "
                "flash-linear-attention layered over badas-mn5-alpamayo.sif via "
                "PYTHONPATH) plus the qwen_drive source package on PYTHONPATH."
            ) from e
        self._InferenceMode = InferenceMode
        self._DrivingScene = DrivingScene
        self._CameraFrame = CameraFrame

        planner_dir = str(Path(self.ckpt) / f"planner-{self.planner}") \
            if Path(self.ckpt).exists() else f"{self.ckpt.split('/')[-1]}/planner-{self.planner}"
        print(f"[qwen_drive] loading {self.ckpt} (planner={self.planner}, "
              f"mode={self.effective_mode}) into {self.device}...", flush=True)
        self._model = QwenDriveForPlanning.from_pretrained(
            self.ckpt, planner=planner_dir,
            dtype=torch.bfloat16, attn_implementation=self.attn_implementation,
        ).to(self.device).eval()

        if self.data_root is not None:
            from badas_autonomy.core.models.adapters.v3_window_loader import V3WindowLoader
            # front-only fill: FRONT_LEFT/FRONT_RIGHT are duplicated in
            # _build_scene, not by this loader (it decodes one physical view).
            self._loader = V3WindowLoader(self.data_root, camera_fill="front-only",
                                          num_frames=16)
        print(f"[qwen_drive] model loaded ({sum(p.numel() for p in self._model.parameters())/1e9:.2f}B params)",
              flush=True)

    def _build_scene(self, uuid: str):
        """Our V3 window (front-only, manifest poses) -> a Qwen-Drive DrivingScene.

        Reuses ``V3WindowLoader``'s decode + rebase utilities directly (same
        rebasing math Alpamayo's adapter relies on) rather than duplicating
        them, then reshapes into Qwen-Drive's schema: FRONT/FRONT_LEFT/
        FRONT_RIGHT camera views (4 timestamps each, FRONT duplicated into
        the two side views per the fill choice above), (16, 3) x/y/heading
        history at 10 Hz, and finite-differenced velocity/acceleration.
        """
        from badas_autonomy.core.models.adapters.v3_window_loader import (
            rebase_window_poses_to_t0, _read_clip_frames,
        )
        import pyarrow.parquet as pq
        from PIL import Image

        manifest = Path(self.data_root) / "manifest.parquet"
        t = pq.read_table(manifest, columns=["uuid", "mp4_path", "present_pose_ego",
                                             "future_pose_ego"],
                          filters=[("uuid", "==", uuid)])
        if t.num_rows != 1:
            raise KeyError(f"uuid {uuid!r}: {t.num_rows} manifest rows, expected 1")
        mp4_rel = t["mp4_path"][0].as_py()
        present = np.asarray(t["present_pose_ego"][0].as_py(), dtype=np.float64)  # (20, 7)
        future = np.asarray(t["future_pose_ego"][0].as_py(), dtype=np.float64)    # (64, 7)

        hist_xyz, hist_rot, _fut_xyz, _fut_rot = rebase_window_poses_to_t0(
            present, future, n_history=N_HISTORY)
        yaw = _yaw_from_rotmat(hist_rot)
        history = np.stack([hist_xyz[:, 0], hist_xyz[:, 1], yaw], axis=1)  # (16, 3)
        history_velocity = _finite_diff(history[:, :2], dt=0.1)            # (16, 2)
        history_acceleration = _finite_diff(history_velocity, dt=0.1)       # (16, 2)

        frames16 = _read_clip_frames(Path(self.data_root) / mp4_rel, 16)   # (16, H, W, 3)
        front_frames = [Image.fromarray(frames16[i]) for i in _FRONT_FRAME_INDICES]

        CameraFrame, DrivingScene = self._CameraFrame, self._DrivingScene
        views = {
            "<FRONT VIEW>": [CameraFrame(image=im) for im in front_frames],
            # Fill choice: duplicate the front view (documented above).
            "<FRONT LEFT VIEW>": [CameraFrame(image=im) for im in front_frames],
            "<FRONT RIGHT VIEW>": [CameraFrame(image=im) for im in front_frames],
        }
        return DrivingScene(
            views=views,
            history=history,
            history_velocity=history_velocity,
            history_acceleration=history_acceleration,
            ego_velocity=history_velocity[-1].tolist(),
            ego_acceleration=history_acceleration[-1].tolist(),
            driving_command=list(DRIVING_COMMAND_UNKNOWN),
            nav_command=NAV_COMMAND_STRAIGHT,
            token=uuid,
        )

    # ────────────────────────── navtest (#268) ──────────────────────────

    def sample_trajectory_navtest(
        self, token: str, front_frames, left_frames, right_frames,
        past_pose_ego: np.ndarray, driving_command_real, front_only: bool,
    ) -> dict:
        """Run the model once on one navtest scene. Returns a dict with:

            pred_xyh   : np.ndarray (40, 3)  — ego-frame x, y, heading (the
                         model's OWN heading, truncated to 4.0 s; unlike the
                         crash bench this is never re-derived by
                         ``navsim_adapter.derive_heading`` — Qwen predicts a
                         real heading channel, so using it directly is more
                         information than throwing it away and re-deriving
                         one from the position tangent alone would be)
            reasoning  : str | None
            elapsed_s  : float

        ``front_frames``/``left_frames``/``right_frames`` are each a 4-length
        sequence of PIL images at the ``NAVTEST_HISTORY_INDICES`` timestamps.
        ``front_only=True`` duplicates ``front_frames`` into the two side
        views and forces the crash-bench fill (see module docstring); passing
        real ``left_frames``/``right_frames`` with ``front_only=True`` would
        silently defeat the one-lever comparison, so this ignores them in
        that branch rather than accepting inconsistent inputs quietly.
        """
        self._ensure_loaded()
        t0 = time.time()
        scene = self._build_navtest_scene(
            token, front_frames, left_frames, right_frames,
            past_pose_ego, driving_command_real, front_only,
        )
        out = self._model.run(
            self._InferenceMode(self.effective_mode),
            scene=scene, num_samples=1, num_steps=self.num_steps, seed=self.seed,
        )
        traj = out.trajectories[0]  # (50, 3) x, y, heading
        pred_xyh = traj[:NAVTEST_FUTURE_LEN, :3].astype(np.float64)
        return {
            "token": token, "pred_xyh": pred_xyh,
            "reasoning": out.reasoning, "elapsed_s": time.time() - t0,
        }

    def _build_navtest_scene(
        self, token, front_frames, left_frames, right_frames,
        past_pose_ego: np.ndarray, driving_command_real, front_only: bool,
    ):
        """navsim_egostate.py's (20, 7) SE(3) past_pose_ego -> a DrivingScene.

        `past_pose_ego` columns are (x, y, z, roll, pitch, sin_yaw, cos_yaw),
        agent frame anchored at t0 (representations.repr_G_se3). Qwen wants
        (x, y, yaw); z/roll/pitch are dropped, same as every other 2-D planner
        on this roster.

        Two DIFFERENT sampling densities feed the model, and this is not a
        navtest-specific choice — it mirrors the crash-bench adapter above
        exactly: the four CAMERA views sit at Qwen's own sparse 0.5 s grid
        (`NAVTEST_HISTORY_INDICES`), but the POSE history channel
        (`model.config.num_history_points = N_HISTORY = 16`) is DENSE, the
        last 16 of the 20 available 10 Hz samples — the same "last N_HISTORY
        of a 20-length present chain" the crash bench takes from
        `rebase_window_poses_to_t0`. Conflating the two (feeding the sparse
        4-point grid into the dense 16-slot pose channel) would starve the
        model of nine-tenths of its own history input.
        """
        past_pose_ego = np.asarray(past_pose_ego, dtype=np.float64)
        if past_pose_ego.shape[0] < N_HISTORY:
            raise ValueError(
                f"past_pose_ego has {past_pose_ego.shape[0]} rows, need at "
                f"least {N_HISTORY} for Qwen's dense pose-history channel"
            )
        dense = past_pose_ego[-N_HISTORY:]  # (16, 7), last row = t0
        hist_xy = dense[:, 0:2]
        hist_yaw = _yaw_from_sincos(dense[:, 5], dense[:, 6])
        history = np.concatenate([hist_xy, hist_yaw[:, None]], axis=1)  # (16, 3)
        history_velocity = _finite_diff(history[:, :2], dt=0.1)
        history_acceleration = _finite_diff(history_velocity, dt=0.1)

        if front_only:
            left_frames = right_frames = front_frames
            driving_command = list(DRIVING_COMMAND_UNKNOWN)
            nav_command = NAV_COMMAND_STRAIGHT
        else:
            driving_command = [float(x) for x in driving_command_real]
            if len(driving_command) != 4:
                raise ValueError(f"driving_command must be 4-way one-hot, got {driving_command}")
            left, straight, right, unknown = driving_command
            if unknown >= max(left, straight, right):
                nav_command = NAV_COMMAND_STRAIGHT
            else:
                nav_command = int(np.argmax([left, straight, right]))  # 0=straight? see below
                # Qwen's own 3-way vocabulary is (0=straight, 1=left, 2=right);
                # NavSim's one-hot order is (left, straight, right). Re-map
                # rather than assume the orders coincide.
                nav_command = {0: 1, 1: 0, 2: 2}[nav_command]

        CameraFrame, DrivingScene = self._CameraFrame, self._DrivingScene
        views = {
            "<FRONT VIEW>": [CameraFrame(image=im) for im in front_frames],
            "<FRONT LEFT VIEW>": [CameraFrame(image=im) for im in left_frames],
            "<FRONT RIGHT VIEW>": [CameraFrame(image=im) for im in right_frames],
        }
        return DrivingScene(
            views=views,
            history=history,
            history_velocity=history_velocity,
            history_acceleration=history_acceleration,
            ego_velocity=history_velocity[-1].tolist(),
            ego_acceleration=history_acceleration[-1].tolist(),
            driving_command=driving_command,
            nav_command=nav_command,
            token=token,
        )
