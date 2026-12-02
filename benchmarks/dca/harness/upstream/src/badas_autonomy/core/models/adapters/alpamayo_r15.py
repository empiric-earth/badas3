"""Alpamayo 1.5 adapter (NVlabs/alpamayo1.5) — #109.

Sibling of :mod:`alpamayo_r1`. Wraps NVIDIA's ``Alpamayo1_5`` 10B
vision-language-action model so ``Chunk99Bench`` scores it apples-to-apples
against our own models, on the same window IDs as our rows.

Why a second Alpamayo adapter at all: **1.5 accepts a variable camera count**
(upstream ``notebooks/inference_cam_num.ipynb``), where R1 always wants four
slots. That is the whole point of #109 — R1's Waymo row had to synthesise a
fourth camera from a cropped front view (#104), so it was never a clean
head-to-head with our single-camera models. 1.5 can read exactly the one front
camera we read.

Upstream API (verified against NVlabs/alpamayo1.5 @ main, ``notebooks/
inference_cam_num.ipynb`` + ``src/alpamayo1_5/{helper,load_physical_aiavdataset}.py``)::

    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
    from alpamayo1_5 import helper

    model = Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B",
                                        dtype=torch.bfloat16).to("cuda")
    processor = helper.get_processor(model.tokenizer)

    data = load_physical_aiavdataset(clip_id, avdi=avdi,
                                     camera_features=[...])   # <-- camera count
    messages = helper.create_message(data["image_frames"].flatten(0, 1),
                                     camera_indices=data["camera_indices"])
    ...
    pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
        data=model_inputs, top_p=0.98, temperature=0.6,
        num_traj_samples=K, max_generation_length=256, return_extra=True)

Two differences from the R1 call site, both handled here:

1. ``load_physical_aiavdataset`` takes ``camera_features`` — a list of
   ``avdi.features.CAMERA.*`` members. :attr:`n_cameras` selects it.
2. ``helper.create_message`` takes ``camera_indices``, and **1.5 was trained
   with those labels present** ("Front camera: frame 0 …"). Omitting the
   argument silently drops the camera naming the model expects, so it is
   always passed. Our :class:`V3WindowLoader` already emits the tensor.

Constraints (upstream ``pyproject.toml``) do not match our main env, so this
adapter runs inside a dedicated uv venv at ``third_party/alpamayo1_5/.venv``,
separate from R1's — the two pin different upstream trees. The runner
``scripts/bench_alpamayo.py --model r15`` shells into it.

Licence (Gate 0 of #109, recorded here per the CISO note in
``adapters/__init__.py``): weights are **OpenMDW-1.1**, which grants permission
"to deal in the Model Materials without restriction" — no field-of-use or
non-commercial clause — with source under Apache 2.0. NVIDIA's model card also
carries the sentence "This model is ready for non-commercial use. Commercial
licensing available upon request." The **identical pair** appears on
``nvidia/Alpamayo-R1-10B``, whose weights we already pulled and benched under
#76 and #104 with no CISO filing. Same vendor, same licence, same clause, same
use (internal benchmarking with intent to publish the comparison) — so the #93
precedent applies and no new filing is raised. Local-only, inference-only, no
Nexar data leaves the box.
"""
from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from badas_autonomy.core.models.registry import register_adapter

DEFAULT_CKPT = "nvidia/Alpamayo-1.5-10B"
HORIZON_FRAMES = 64       # 6.4 s @ 10 Hz — exact match to our horizon
TRAJ_DIM = 3              # xyz in ego frame

# Upstream hardcodes ``do_sample=True`` in the VLM rollout, so "greedy" is
# approached by temperature, not by a flag. Small enough that softmax is
# one-hot for any well-separated logits, large enough to stay well inside
# bf16 range after the logits/T divide.
GREEDY_VLM_TEMPERATURE = 1e-3

# Upstream camera_name_to_index (load_physical_aiavdataset.py). The published
# 4-camera default is [cross_left=0, front_wide=1, cross_right=2,
# front_tele=6]; upstream sorts by index, so these tuples are already in the
# order the model sees them.
CAMERA_SETS: dict[int, tuple[str, ...]] = {
    1: ("CAMERA_FRONT_WIDE_120FOV",),
    2: ("CAMERA_FRONT_WIDE_120FOV", "CAMERA_FRONT_TELE_30FOV"),
    4: ("CAMERA_CROSS_LEFT_120FOV", "CAMERA_FRONT_WIDE_120FOV",
        "CAMERA_CROSS_RIGHT_120FOV", "CAMERA_FRONT_TELE_30FOV"),
}


def pretrained_location(
    checkpoint: str, revision: str | None, local_files_only: bool,
) -> tuple[str, dict[str, object]]:
    """Resolve a pinned local snapshot without consulting Hugging Face."""
    path = Path(checkpoint)
    if path.is_dir():
        return str(path), {"local_files_only": True}
    return checkpoint, {"revision": revision, "local_files_only": local_files_only}


def local_vlm_config(model_class: Any, checkpoint: Path, vlm_checkpoint: Path) -> Any:
    """Replace the gated nested VLM while preserving trajectory token IDs."""
    config_data = json.loads((checkpoint / "config.json").read_text())
    expected = {
        "vocab_size": config_data["vocab_size"],
        "traj_token_start_idx": config_data["traj_token_start_idx"],
        "traj_token_ids": config_data["traj_token_ids"],
    }
    config_data["vlm_name_or_path"] = str(vlm_checkpoint)
    config = model_class.config_class(**config_data)
    actual = {name: getattr(config, name) for name in expected}
    if actual != expected:
        raise ValueError("local VLM processor token IDs do not match Alpamayo")
    return config


@register_adapter("alpamayo_r15")
@dataclass
class AlpamayoR15Adapter:
    """Inference-only adapter around the published Alpamayo 1.5 checkpoint.

    Constructed once per process; ``sample_trajectories_for_clip`` is callable
    once per window. The heavy model load happens lazily in
    :meth:`_ensure_loaded` so import is cheap.

    Attributes
    ----------
    ckpt : str
        Hugging Face repo id. Defaults to ``nvidia/Alpamayo-1.5-10B``.
    K : int
        ``num_traj_samples`` upstream. 6 mirrors our minADE6 convention.
    n_cameras : int
        How many PhysicalAI camera slots to feed, keying :data:`CAMERA_SETS`.
        This applies both to the upstream PhysicalAI-AV path and to a local
        ``data_format="4cam"`` render. 4 = the published
        configuration (run 1 of #109); 1 = the single-camera control (run 2).
        Run 1 minus run 2 IS the single-camera penalty, and every
        cross-dataset row is uninterpretable without it.
        A local ``data_format="v3"`` eval set remains single-front-camera by
        construction and ignores this setting.
    top_p, temperature, max_generation_length :
        Pass-through to ``sample_trajectories_from_data_with_vlm_rollout``.
        ``temperature`` must be reported with any min6 number — 1.5's min6 is
        synthetic (6 stochastic draws) and is not reproducible without T.
    min1_mode : "first-draw" | "greedy"
        How the single-trajectory (min1) number is obtained. 1.5 emits one
        trajectory natively, so min1 needs no classifier the way ours does —
        but "one trajectory" is still a *draw* at temperature T.
        ``"first-draw"`` (default, free) reports the first of the K samples.
        ``"greedy"`` spends a second forward pass per window at T→0, K=1,
        which is what a deployed single-output system would actually emit.
        Note there are **two** noise sources: the VLM token rollout and the
        flow-matching decoder's ``randn`` initialisation. ``"first-draw"``
        pins neither (only the seed), so it is a sample, not a mode;
        ``"greedy"`` pins both.
    device :
        CUDA device for the model and tensors.
    data_root :
        None (default) loads clips through NVIDIA's PhysicalAI-AV reader.
        Set to an eval-set directory (manifest.parquet + clips/) to read OUR
        window format via :class:`V3WindowLoader` — e.g.
        ``/mnt/data/waymo_perception_val_v1``.
    external_inputs :
        True when every window dict is handed in by the caller through
        :meth:`sample_trajectories_from_inputs` (the ncap_bench_v3 commit-grid
        loader, #429). No dataset interface or loader is built, so nothing
        touches the PhysicalAI-AV hub.
    camera_fill :
        Only with ``data_root`` + ``data_format="v3"``. Leave at
        ``"front-only"`` for #109: 1.5 supports a genuine one-camera input, so
        the ``"replicate"`` fill R1 needed is a distortion here, not a fix.
    data_format :
        Only with ``data_root``: "v3" (manifest + clips/, via
        :class:`V3WindowLoader`) or "4cam" (manifest + frames/, via
        :class:`R1FourCamLoader` — the #104 layout, reusable as-is because 1.5
        consumes the same dict contract).
    """
    ckpt: str = DEFAULT_CKPT
    revision: str | None = None
    vlm_checkpoint: str | None = None
    vlm_revision: str | None = None
    processor_checkpoint: str | None = None
    processor_revision: str | None = None
    local_files_only: bool = False
    K: int = 6
    n_cameras: int = 4
    top_p: float = 0.98
    temperature: float = 0.6
    max_generation_length: int = 256
    min1_mode: str = "first-draw"
    device: str = "cuda:0"
    seed: int = 42
    data_root: str | None = None
    external_inputs: bool = False
    camera_fill: str = "front-only"
    data_format: str = "v3"

    def __post_init__(self):
        if self.n_cameras not in CAMERA_SETS:
            raise ValueError(f"n_cameras {self.n_cameras}; "
                             f"use one of {sorted(CAMERA_SETS)}")
        if self.min1_mode not in ("first-draw", "greedy"):
            raise ValueError(f"min1_mode {self.min1_mode!r}; "
                             f"use 'first-draw' | 'greedy'")
        if (self.revision is not None and Path(self.ckpt).is_dir()
                and Path(self.ckpt).name != self.revision):
            raise ValueError("local Alpamayo checkpoint does not match revision")
        if self.vlm_checkpoint is not None:
            vlm = Path(self.vlm_checkpoint)
            if not vlm.is_dir():
                raise ValueError("local VLM checkpoint directory does not exist")
            if self.vlm_revision is not None and vlm.name != self.vlm_revision:
                raise ValueError("local VLM checkpoint does not match revision")
        if self.processor_checkpoint is not None:
            processor = Path(self.processor_checkpoint)
            if not processor.is_dir():
                raise ValueError("local processor checkpoint directory does not exist")
            if (self.processor_revision is not None
                    and processor.name != self.processor_revision):
                raise ValueError("local processor checkpoint does not match revision")
        self._model: Any = None
        self._processor: Any = None
        self._loader: Any = None
        self._create_message: Any = None
        self._to_device: Any = None
        self._avdi: Any = None
        self._camera_features: list | None = None

    # ────────────────────────── public API ──────────────────────────

    @property
    def n_modes(self) -> int:
        return self.K

    def sample_trajectories_for_clip(self, clip_id: str,
                                     t0_us: int | None = None) -> dict:
        """Run the model once on ``clip_id``. Returns a dict with:

            pred_xy    : np.ndarray (K, 64, 2)  — predicted trajectories, ego xy
            greedy_xy  : np.ndarray (64, 2) | None — T→0 single output, if
                         ``min1_mode="greedy"``
            gt_xy      : np.ndarray (64, 2)     — ground truth
            n_cameras  : int                    — cameras actually fed
            cot        : list[str]              — chain-of-thought traces
            elapsed_s  : float
        """
        self._ensure_loaded()
        t0 = time.time()
        data = self._load_window(clip_id, t0_us)
        out = self.sample_trajectories_from_inputs(data)
        pred_xy, gt_xy, cot = out["pred_xy"], out["gt_xy"], out["cot"]

        greedy_xy = None
        if self.min1_mode == "greedy":
            import torch as _torch
            model_inputs = self._build_inputs(data)
            # Two independent noise sources have to be pinned, not one.
            # Upstream hardcodes ``do_sample=True``, so the only lever on the
            # VLM rollout is a near-zero temperature; and the flow-matching
            # decoder starts from ``randn(...) * temperature``, so the
            # diffusion temperature has to go to 0 as well or the "single
            # output" is still a draw. With both pinned this is the model's
            # mode trajectory: deterministic Euler integration from x=0.
            _torch.cuda.manual_seed_all(self.seed)
            with _torch.autocast("cuda", dtype=_torch.bfloat16):
                g_xyz, _g_rot = (
                    self._model.sample_trajectories_from_data_with_vlm_rollout(
                        data=copy.deepcopy(model_inputs),
                        top_p=1.0,
                        temperature=GREEDY_VLM_TEMPERATURE,
                        num_traj_samples=1,
                        max_generation_length=self.max_generation_length,
                        diffusion_kwargs={"temperature": 0.0},
                        return_extra=False,
                    )
                )
            greedy_xy = g_xyz.detach().cpu().numpy()[0, 0, 0, :, :2]

        return {
            "clip_id": clip_id,
            "pred_xy": pred_xy,
            "greedy_xy": greedy_xy,
            "gt_xy": gt_xy,
            "n_cameras": int(data["camera_indices"].shape[0]),
            "cot": cot,
            "elapsed_s": time.time() - t0,
        }

    def min_ade_k(self, clip_id: str, t0_us: int | None = None) -> dict:
        """Run the clip and return per-horizon min6 **and** min1 metrics.

        Both metrics, every cell (#108 / #109). Note the asymmetry vs our own
        models: for us min6 is native (oracle over K modes) and min1 is the
        synthetic one (argmax of the classifier); for 1.5 it is the mirror
        image — min1 is native (it emits one trajectory) and min6 is the
        synthetic one, six draws at ``temperature``.

        Keys
        ----
        ``minade{K}_{h}s`` / ``minfde{K}_{h}s``
            Oracle over the K draws — the synthetic column for 1.5.
        ``minade1_{h}s`` / ``minfde1_{h}s``
            The single-trajectory number: the first draw, or the T→0 output
            when ``min1_mode="greedy"``. This is what a deployment gets.
        ``ade_{h}s`` / ``fde_{h}s``
            First draw, kept under the R1 adapter's key names for continuity.
        """
        out = self.sample_trajectories_for_clip(clip_id, t0_us=t0_us)
        pred = out["pred_xy"]                                 # (K, 64, 2)
        gt = out["gt_xy"]                                      # (64, 2)
        diff = np.linalg.norm(pred - gt[None, ...], axis=-1)   # (K, 64)
        single = (out["greedy_xy"] if out["greedy_xy"] is not None
                  else pred[0])                                # (64, 2)
        diff1 = np.linalg.norm(single - gt, axis=-1)            # (64,)

        horizons = [(1.0, 10), (3.0, 30), (5.0, 50), (6.4, 64)]
        metrics: dict[str, float] = {}
        for sec, t in horizons:
            ade_per_k = diff[:, :t].mean(axis=-1)              # (K,)
            fde_per_k = diff[:, t - 1]                         # (K,)
            metrics[f"minade{self.K}_{sec}s"] = float(ade_per_k.min())
            metrics[f"minfde{self.K}_{sec}s"] = float(fde_per_k.min())
            metrics[f"minade1_{sec}s"]        = float(diff1[:t].mean())
            metrics[f"minfde1_{sec}s"]        = float(diff1[t - 1])
            metrics[f"ade_{sec}s"]            = float(diff[0, :t].mean())
            metrics[f"fde_{sec}s"]            = float(diff[0, t - 1])
        metrics["clip_id"]   = clip_id
        metrics["n_cameras"] = out["n_cameras"]
        metrics["elapsed_s"] = out["elapsed_s"]
        metrics["cot"]       = out["cot"]
        return metrics

    # ───────────────────────── internals ───────────────────────────

    def _load_window(self, clip_id: str, t0_us: int | None) -> dict:
        if self.data_root is not None:
            # Pre-cut windows: t0 is inherent to the window.
            if t0_us is not None:
                raise ValueError("t0_us only applies to the PhysicalAI-AV "
                                 "reader (omit --metadb with --data-root)")
            return self._loader(clip_id)
        kwargs: dict[str, Any] = {"avdi": self._avdi,
                                  "camera_features": self._camera_features}
        if t0_us is not None:
            kwargs["t0_us"] = int(t0_us)
        return self._loader(clip_id, **kwargs)

    def sample_trajectories_from_inputs(self, data: dict) -> dict:
        """Run the model on an already-built window dict (#429).

        The same split R1 has: callers that assemble the dict themselves --
        the ncap_bench_v3 commit-grid loader, whose frames and poses come from
        two different manifests -- go through the same sampling call as every
        other row. ``data`` must carry ``image_frames``, ``camera_indices``,
        ``ego_history_xyz``, ``ego_history_rot`` and ``ego_future_xyz``.
        Returns ``pred_xy`` (K, 64, 2), ``gt_xy`` (64, 2), ``cot`` and
        ``n_cameras``.
        """
        self._ensure_loaded()
        import torch as _torch

        model_inputs = self._build_inputs(data)
        _torch.cuda.manual_seed_all(self.seed)
        with _torch.autocast("cuda", dtype=_torch.bfloat16):
            pred_xyz, _pred_rot, extra = (
                self._model.sample_trajectories_from_data_with_vlm_rollout(
                    data=copy.deepcopy(model_inputs),
                    top_p=self.top_p,
                    temperature=self.temperature,
                    num_traj_samples=self.K,
                    max_generation_length=self.max_generation_length,
                    return_extra=True,
                )
            )
        # pred_xyz: (B=1, num_traj_sets=1, K, 64, 3) -> (K, 64, 2)
        pred_xy = pred_xyz.detach().cpu().numpy()[0, 0, :, :, :2]
        gt_xy = data["ego_future_xyz"].detach().cpu().numpy()[0, 0, :, :2]
        cot = list(extra.get("cot", [[]])[0])
        return {"pred_xy": pred_xy, "gt_xy": gt_xy, "cot": cot,
                "n_cameras": int(data["camera_indices"].shape[0])}

    def _build_inputs(self, data: dict) -> dict:
        # camera_indices is NOT optional for 1.5: the model was trained with
        # per-camera name labels in the prompt, so dropping them changes the
        # input contract silently. Both data paths emit the tensor.
        messages = self._create_message(
            data["image_frames"].flatten(0, 1),
            camera_indices=data["camera_indices"],
        )
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )
        model_inputs = {
            "tokenized_data": inputs,
            "ego_history_xyz": data["ego_history_xyz"],
            "ego_history_rot": data["ego_history_rot"],
        }
        return self._to_device(model_inputs, self.device)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from alpamayo1_5 import helper
            from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
            from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
        except ImportError as e:
            raise ImportError(
                "alpamayo1_5 is not importable from the current Python. "
                "This adapter must be invoked from the dedicated venv at "
                "third_party/alpamayo1_5/.venv (see docs/architecture/alpamayo.md). "
                "Use `uv run --project third_party/alpamayo1_5 python "
                "scripts/bench_alpamayo.py --model r15 ...`"
            ) from e

        if self.data_root is None and not self.external_inputs:
            self._avdi = self._make_avdi()
            cams = CAMERA_SETS[self.n_cameras]
            self._camera_features = [
                getattr(self._avdi.features.CAMERA, name) for name in cams
            ]
            print(f"[alpamayo1.5] {self.n_cameras}-camera config: "
                  f"{', '.join(cams)}", flush=True)

        print(f"[alpamayo1.5] loading {self.ckpt} into {self.device}...", flush=True)
        checkpoint, source_args = pretrained_location(
            self.ckpt, self.revision, self.local_files_only)
        config = None
        if self.vlm_checkpoint is not None:
            config = local_vlm_config(
                Alpamayo1_5, Path(checkpoint), Path(self.vlm_checkpoint))
        self._model = Alpamayo1_5.from_pretrained(
            checkpoint, config=config, dtype=torch.bfloat16, **source_args).to(self.device)
        if self.processor_checkpoint is not None:
            helper.BASE_PROCESSOR_NAME = self.processor_checkpoint
        self._processor = helper.get_processor(self._model.tokenizer)

        if self.external_inputs:
            self._loader = None
        elif self.data_root is not None:
            self._loader = self._make_badas_loader()
        else:
            self._loader = load_physical_aiavdataset
        self._create_message = helper.create_message
        self._to_device = helper.to_device
        n_params = sum(p.numel() for p in self._model.parameters()) / 1e9
        print(f"[alpamayo1.5] model loaded ({n_params:.2f}B params)", flush=True)

    def _make_badas_loader(self):
        if self.data_format == "v3":
            from badas_autonomy.core.models.adapters.v3_window_loader import (
                V3WindowLoader,
            )
            loader = V3WindowLoader(self.data_root, camera_fill=self.camera_fill)
            print(f"[alpamayo1.5] badas loader: {self.data_root} "
                  f"({len(loader)} windows, fill={self.camera_fill})", flush=True)
            return loader
        if self.data_format == "4cam":
            from badas_autonomy.core.models.adapters.r1_fourcam_loader import (
                R1FourCamLoader,
            )
            loader = R1FourCamLoader(self.data_root, n_cameras=self.n_cameras)
            print(f"[alpamayo1.5] 4cam loader: {self.data_root} "
                  f"({len(loader)} windows, {self.n_cameras} native slot(s))", flush=True)
            return loader
        raise ValueError(f"data_format {self.data_format!r}; use 'v3' | '4cam'")

    def _make_avdi(self):
        """PhysicalAI-AV interface, offline-safe on MN5 compute nodes (#90).

        Identical treatment to the R1 adapter: with ``HF_HUB_OFFLINE`` set,
        ``PhysicalAIAVDatasetInterface.__init__`` still makes two live calls (a
        ``/refs`` revision lookup and an unconditional ``file_exists`` HEAD), so
        pin the revision to the cached snapshot and stub ``file_exists``.
        """
        import physical_ai_av

        if not os.environ.get("HF_HUB_OFFLINE"):
            return physical_ai_av.PhysicalAIAVDatasetInterface()

        from huggingface_hub import HfApi
        cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) \
            / "hub/datasets--nvidia--PhysicalAI-Autonomous-Vehicles"
        snaps = sorted((cache / "snapshots").iterdir())
        assert len(snaps) == 1, \
            f"expected one cached snapshot under {cache}/snapshots, found {len(snaps)}"
        # PROCESS-GLOBAL patch: every HfApi instance in this process now answers
        # True to file_exists. Fine for the single-purpose bench container; do
        # NOT import this adapter with HF_HUB_OFFLINE set in a process that also
        # needs real file_exists answers.
        HfApi.file_exists = lambda self, *a, **k: True
        print(f"[alpamayo1.5] offline mode: pinned dataset revision "
              f"{snaps[0].name[:12]}", flush=True)
        return physical_ai_av.PhysicalAIAVDatasetInterface(
            revision=snaps[0].name,
            confirm_download_threshold_gb=float("inf"))


__all__ = [
    "CAMERA_SETS",
    "DEFAULT_CKPT",
    "AlpamayoR15Adapter",
    "local_vlm_config",
    "pretrained_location",
]
