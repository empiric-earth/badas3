"""Alpamayo-R1 adapter (NVlabs/alpamayo, Apache 2.0).

Wraps NVIDIA's ``AlpamayoR1`` 10B vision-language-action model so the new
``Chunk99Bench`` can score it apples-to-apples against our own models.

Constraints (from upstream ``pyproject.toml``):
    Python == 3.12
    torch == 2.8.0
    transformers == 4.57.1
    flash-attn >= 2.8.3

These do NOT match our main env (Python 3.13 + torch 2.9 + transformers 5.1),
so the adapter lives behind a dedicated uv venv at
``third_party/alpamayo/.venv``. The runner script
``scripts/bench_alpamayo.py`` shells out to ``uv run --project
third_party/alpamayo`` to enter that venv, then imports this module.

Apache 2.0 + local-only — no CISO gate (same legal class as CARLA and
OmniDreams).

API used (verified against NVlabs/alpamayo/notebooks/inference.ipynb):

    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset
    from alpamayo_r1 import helper

    model = AlpamayoR1.from_pretrained("nvidia/Alpamayo-R1-10B",
                                       dtype=torch.bfloat16).to("cuda")
    processor = helper.get_processor(model.tokenizer)

    data = load_physical_aiavdataset(clip_id)
    messages = helper.create_message(data["image_frames"].flatten(0, 1))
    inputs = processor.apply_chat_template(messages, ...)
    model_inputs = {
        "tokenized_data": inputs,
        "ego_history_xyz": data["ego_history_xyz"],
        "ego_history_rot": data["ego_history_rot"],
    }
    pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
        data=model_inputs,
        top_p=0.98, temperature=0.6,
        num_traj_samples=K,
        max_generation_length=256,
        return_extra=True,
    )
    # pred_xyz: (B, num_traj_sets, K, 64, 3) — xyz in ego frame, 10 Hz, 6.4 s
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import copy
import os
import time

import numpy as np
import torch

from badas_autonomy.core.models.registry import register_adapter


DEFAULT_CKPT = "nvidia/Alpamayo-R1-10B"
HORIZON_FRAMES = 64       # 6.4 s @ 10 Hz
TRAJ_DIM = 3               # xyz in ego frame


@register_adapter("alpamayo_r1")
@dataclass
class AlpamayoR1Adapter:
    """Inference-only adapter around the published Alpamayo-R1 checkpoint.

    Constructed once per process; ``sample_trajectories_for_clip`` is callable
    1200 times for the chunk-99 bench. The heavy model load happens lazily in
    :meth:`_ensure_loaded` so import is cheap.

    Attributes
    ----------
    ckpt : str
        Hugging Face repo id of the model. Defaults to ``nvidia/Alpamayo-R1-10B``.
    K : int
        Number of trajectory samples per clip (``num_traj_samples`` upstream).
        Set to 6 to mirror our chunk-99 minADE6 convention.
    top_p, temperature, max_generation_length :
        Pass-through to ``sample_trajectories_from_data_with_vlm_rollout``.
    device :
        CUDA device for the model and tensors.
    data_root :
        None (default) loads clips through NVIDIA's PhysicalAI-AV reader.
        Set to an eval-set directory (manifest.parquet + clips/) to read OUR
        window format instead via :class:`V3WindowLoader` (#76) — e.g.
        ``/mnt/data/waymo_perception_val_v1``.
    camera_fill :
        Only with ``data_root`` + ``data_format="v3"``: how the single front
        view fills R1's four camera slots ("front-only" | "replicate"). The
        chunk-99 degraded control must use the same value as the headline run.
    data_format :
        Only with ``data_root``: which eval-set layout to read. "v3"
        (default) = manifest + clips/ via :class:`V3WindowLoader`; "4cam" =
        manifest + frames/ via :class:`R1FourCamLoader` (#104, all four
        camera slots fed natively — ``camera_fill`` does not apply).
    """
    ckpt: str = DEFAULT_CKPT
    K: int = 6
    top_p: float = 0.98
    temperature: float = 0.6
    max_generation_length: int = 256
    device: str = "cuda:0"
    seed: int = 42
    data_root: str | None = None
    camera_fill: str = "front-only"
    data_format: str = "v3"

    def __post_init__(self):
        self._model: Any = None
        self._processor: Any = None
        self._loader: Any = None
        self._create_message: Any = None
        self._to_device: Any = None
        self._avdi: Any = None

    # ────────────────────────── public API ──────────────────────────

    @property
    def n_modes(self) -> int:
        return self.K

    def sample_trajectories_for_clip(self, clip_id: str,
                                     t0_us: int | None = None) -> dict:
        """Run the model once on ``clip_id``. Returns a dict with:

            pred_xy   : np.ndarray (K, 64, 2)   — predicted trajectories in ego xy
            gt_xy     : np.ndarray (64, 2)      — ground-truth from PhysicalAI-AV
            cot       : list[str]               — chain-of-causation traces per sample
            elapsed_s : float
        """
        self._ensure_loaded()
        t0 = time.time()
        if self.data_root is not None:
            # V3WindowLoader path (#76): windows are pre-cut, t0 is inherent.
            if t0_us is not None:
                raise ValueError("t0_us only applies to the PhysicalAI-AV "
                                 "reader (omit --metadb with --data-root)")
            data = self._loader(clip_id)
        else:
            kwargs = {} if t0_us is None else {"t0_us": int(t0_us)}
            data = self._loader(clip_id, avdi=self._avdi, **kwargs)
        out = self.sample_trajectories_from_inputs(data)
        out["clip_id"] = clip_id
        out["elapsed_s"] = time.time() - t0
        return out

    def sample_trajectories_from_inputs(self, data: dict) -> dict:
        """Run the model on an already-built ``load_physical_aiavdataset`` dict.

        Split out of :meth:`sample_trajectories_for_clip` (#411) so callers
        that assemble the dict themselves -- the ncap_bench commit-grid loader,
        whose frames and poses come from two different manifests -- run through
        the same sampling call as every other row rather than a copy of it.

        Returns ``pred_xy`` (K, 64, 2), ``gt_xy`` (64, 2) and ``cot``.
        """
        self._ensure_loaded()
        import torch as _torch

        messages = self._create_message(data["image_frames"].flatten(0, 1))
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
        model_inputs = self._to_device(model_inputs, self.device)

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
        # pred_xyz: (B=1, num_traj_sets=1, K, 64, 3) → reduce to (K, 64, 2)
        pred_xy = pred_xyz.detach().cpu().numpy()[0, 0, :, :, :2]
        gt_xy = data["ego_future_xyz"].detach().cpu().numpy()[0, 0, :, :2]
        cot = list(extra.get("cot", [[]])[0])

        return {"pred_xy": pred_xy, "gt_xy": gt_xy, "cot": cot}

    def min_ade_k(self, clip_id: str, t0_us: int | None = None) -> dict:
        """Convenience: run the clip and return per-horizon minADE_K + minFDE_K."""
        out = self.sample_trajectories_for_clip(clip_id, t0_us=t0_us)
        pred = out["pred_xy"]                                 # (K, 64, 2)
        gt = out["gt_xy"]                                     # (64, 2)
        diff = np.linalg.norm(pred - gt[None, ...], axis=-1)  # (K, 64)
        horizons = [(1.0, 10), (3.0, 30), (5.0, 50), (6.4, 64)]
        metrics: dict[str, float] = {}
        for sec, t in horizons:
            ade_per_k = diff[:, :t].mean(axis=-1)             # (K,)
            fde_per_k = diff[:, t - 1]                        # (K,)
            metrics[f"minade{self.K}_{sec}s"] = float(ade_per_k.min())
            metrics[f"minfde{self.K}_{sec}s"] = float(fde_per_k.min())
            metrics[f"ade_{sec}s"]            = float(diff[0, :t].mean())   # first sample
            metrics[f"fde_{sec}s"]            = float(diff[0, t - 1])
        metrics["clip_id"]   = clip_id
        metrics["elapsed_s"] = out["elapsed_s"]
        metrics["cot"]       = out["cot"]
        return metrics

    # ───────────────────────── internals ───────────────────────────

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
            from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset
            from alpamayo_r1 import helper
        except ImportError as e:
            raise ImportError(
                "alpamayo_r1 is not importable from the current Python. "
                "This adapter must be invoked from the dedicated venv at "
                "third_party/alpamayo/.venv (Python 3.12, torch 2.8, transformers 4.57.1). "
                "Use `uv run --project third_party/alpamayo python scripts/bench_alpamayo.py ...`"
            ) from e

        # Offline clusters (#90): PhysicalAIAVDatasetInterface.__init__ makes
        # two live API calls even with a warm cache — a /refs revision lookup
        # (revision=None) and an unconditional file_exists() HEAD. With
        # HF_HUB_OFFLINE set, pin the revision to the cached snapshot and stub
        # file_exists (feature_presence.parquet is prefetched with the rest of
        # the cache); every subsequent read then resolves from HF_HOME.
        if os.environ.get("HF_HUB_OFFLINE") and self.data_root is None:
            import physical_ai_av
            from huggingface_hub import HfApi
            cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) \
                / "hub/datasets--nvidia--PhysicalAI-Autonomous-Vehicles"
            snaps = sorted((cache / "snapshots").iterdir())
            assert len(snaps) == 1, \
                f"expected one cached snapshot under {cache}/snapshots, found {len(snaps)}"
            # PROCESS-GLOBAL patch: every HfApi instance in this process now
            # answers True to file_exists. Fine for the single-purpose bench
            # container; do NOT import this adapter with HF_HUB_OFFLINE set
            # in a process that also needs real file_exists answers.
            HfApi.file_exists = lambda self, *a, **k: True
            self._avdi = physical_ai_av.PhysicalAIAVDatasetInterface(
                revision=snaps[0].name,
                confirm_download_threshold_gb=float("inf"))
            print(f"[alpamayo] offline mode: pinned dataset revision "
                  f"{snaps[0].name[:12]}", flush=True)

        print(f"[alpamayo] loading {self.ckpt} into {self.device}...", flush=True)
        self._model = AlpamayoR1.from_pretrained(self.ckpt,
                                                 dtype=torch.bfloat16).to(self.device)
        self._processor = helper.get_processor(self._model.tokenizer)
        if self.data_root is not None:
            if self.data_format == "v3":
                from badas_autonomy.core.models.adapters.v3_window_loader import (
                    V3WindowLoader,
                )
                self._loader = V3WindowLoader(self.data_root,
                                              camera_fill=self.camera_fill)
                print(f"[alpamayo] badas loader: {self.data_root} "
                      f"({len(self._loader)} windows, fill={self.camera_fill})",
                      flush=True)
            elif self.data_format == "4cam":
                from badas_autonomy.core.models.adapters.r1_fourcam_loader import (
                    R1FourCamLoader,
                )
                self._loader = R1FourCamLoader(self.data_root)
                print(f"[alpamayo] 4cam loader: {self.data_root} "
                      f"({len(self._loader)} windows, native 4-slot)", flush=True)
            else:
                raise ValueError(f"data_format {self.data_format!r}; use 'v3' | '4cam'")
        else:
            self._loader = load_physical_aiavdataset
        self._create_message = helper.create_message
        self._to_device = helper.to_device
        print(f"[alpamayo] model loaded ({sum(p.numel() for p in self._model.parameters())/1e9:.2f}B params)",
              flush=True)
