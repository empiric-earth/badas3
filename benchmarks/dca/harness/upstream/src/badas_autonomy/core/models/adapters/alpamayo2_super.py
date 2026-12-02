"""Alpamayo-2 Super on the ncap_bench_v3 commit grid (#431).

Inference-only, external-inputs adapter around the published
``nvidia/Alpamayo2-Super`` checkpoint (34B). The window dict arrives from
``R1NcapCommitLoader`` with ``n_cameras=6`` -- the model's validated trajectory
profile, camera IDs [0, 1, 2, 3, 5, 6] (model card; NVlabs/alpamayo2 README).
Everything model-side goes through upstream's own ``helper.prepare_model_inputs``
and ``Alpamayo2Super.sample_trajectories_from_data``, exactly as
``alpamayo2_super.inference_smoke`` does, so the row is the vendor's inference
path on our frames, not a re-implementation of it.

Why not ``badas_autonomy.evaluation.adapters.a2super``: that one is the crash
bench's four-camera adapter with a two-GPU layer-mirrored device map for 40 GB
A100s. This row runs the six-camera profile on one 80 GB GPU per worker
(the configuration the model card memory-profiles), so ``device_map`` is a
single device and no sharding is involved.

Sampling defaults are the upstream smoke script's (top-p 0.98, T 0.6,
10 diffusion steps); K and seed follow #357 (vendor default K, seed reset per
window like the R1/1.5 rows).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

DEFAULT_CKPT = "nvidia/Alpamayo2-Super"
_N_FUTURE = 64
_SPLIT_SEED_OFFSET = 100_003   # second half of an OOM-split window; any fixed, distinct seed
# Camera IDs per supported rig: the validated six-camera trajectory profile, and
# front only (camera 1) for benches with one dashcam (DCA-Bench, #459).
CAMERA_PROFILES = {6: [0, 1, 2, 3, 5, 6], 1: [1]}


@dataclass
class Alpamayo2SuperNcapAdapter:
    """Constructed once per process; the model load is lazy (:meth:`_ensure_loaded`).

    Attributes
    ----------
    ckpt : str
        Hugging Face repo id or a local snapshot directory (the SageMaker
        entrypoint resolves the pinned revision to a directory first).
    revision : str | None
        Checkpoint commit SHA when ``ckpt`` is a repo id.
    local_files_only : bool
        Refuse any Hub download; with a resolved snapshot this is the
        offline guarantee.
    K, top_p, temperature, max_generation_length, diffusion_steps :
        Pass-through to ``sample_trajectories_from_data``.
    device : str
        One CUDA device; the 34B bf16 weights need ~72 GB, so an 80 GB card.
    seed : int
        ``torch.cuda.manual_seed_all`` before every window's sample.
    n_cameras : int
        6 (the validated profile) or 1 (front only, #459). Upstream builds
        the prompt from whatever camera IDs it is given; front only is outside
        the validated profile and the row says so.
    """

    ckpt: str = DEFAULT_CKPT
    revision: str | None = None
    local_files_only: bool = False
    K: int = 6
    top_p: float = 0.98
    temperature: float = 0.6
    max_generation_length: int = 256
    diffusion_steps: int = 10
    device: str = "cuda:0"
    seed: int = 42
    n_cameras: int = 6
    _model: object = field(default=None, init=False, repr=False)
    _helper: object = field(default=None, init=False, repr=False)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from alpamayo2_super import helper
            from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
        except ImportError as e:
            raise ImportError(
                "alpamayo2_super is not importable from the current Python. Run "
                "from the upstream project's uv environment (sagemaker/bootstrap_a2s.sh "
                "builds it from the source bundle)."
            ) from e
        import torch

        print(f"[alpamayo2-super] loading {self.ckpt} (revision {self.revision}) "
              f"into {self.device}...", flush=True)
        kwargs = dict(dtype=torch.bfloat16, device_map=self.device,
                      local_files_only=self.local_files_only)
        if self.revision:
            kwargs["revision"] = self.revision
        model = Alpamayo2Super.from_pretrained(self.ckpt, **kwargs)
        model.eval()
        self._model = model
        self._helper = helper
        n_params = sum(p.numel() for p in model.parameters()) / 1e9
        print(f"[alpamayo2-super] loaded {n_params:.2f}B params, "
              f"diffusion_steps={self.diffusion_steps}", flush=True)

    def sample_trajectories_from_inputs(self, data: dict) -> dict:
        """Run the model on an already-built window dict.

        ``data`` carries ``image_frames`` (n_cameras, 4, 3, H, W) uint8,
        ``camera_indices`` per ``CAMERA_PROFILES[n_cameras]``, ``ego_history_xyz`` /
        ``ego_history_rot`` (1, 1, 16, ...) in the t0 frame and
        ``ego_future_xyz`` (1, 1, 64, 3) -- the same contract
        ``build_r1_inputs`` emits for R1 and 1.5. Returns ``pred_xy``
        (K, 64, 2), ``gt_xy`` (64, 2), ``cot`` and ``n_cameras``.
        """
        self._ensure_loaded()
        import torch

        cams = data["camera_indices"].tolist()
        want = CAMERA_PROFILES[self.n_cameras]
        if cams != want:
            raise ValueError(f"Alpamayo-2 Super with {self.n_cameras} camera(s) takes "
                             f"camera IDs {want}; got {cams}")
        if data["image_frames"].shape[:2] != (self.n_cameras, 4):
            raise ValueError(f"image_frames {tuple(data['image_frames'].shape)}, "
                             f"expected ({self.n_cameras} cameras, 4 frames, 3, H, W)")

        prepared = self._helper.prepare_model_inputs(
            data, self._model.config, self._model.tokenizer)
        model_inputs = self._helper.to_device(prepared, self.device)

        # One generate call for all K draws, as every Alpamayo row does. The
        # 34B weights leave ~7 GB of an 80 GB card for the K-sample context, and
        # the first full-grid run (#431) lost five of eight shards to CUDA OOM in
        # the diffusion expert's attention on junction windows -- the ones with
        # the longest reasoning traces. So: retry once after freeing the cache,
        # then fall back to two half-K calls under two seeds for THAT window
        # only, and say so in the result (``split``) so the row can report how
        # many windows took that path. The draws stay K independent samples of
        # the same distribution; only their noise realisation differs from a
        # single-call window's.
        # The retry must run OUTSIDE the except block: while the handler is
        # active the exception's traceback pins every frame of the failed
        # attempt, KV cache included, so gc + empty_cache free nothing. The
        # second full-grid run proved it: the half-K fallback OOMed at the same
        # 77.6 GiB as the K call it was rescuing.
        pred_xy = cot = None
        for attempt in range(2):
            oom = self._try_sample(model_inputs, self.K, self.seed)
            if oom is None:
                continue
            pred_xy, cot = oom
            break
        split = False
        if pred_xy is None:
            if self.K < 2:
                raise torch.OutOfMemoryError(
                    f"{data.get('clip_id')}: OOM at K={self.K}; nothing left to split")
            k1 = self.K // 2
            first = self._try_sample(model_inputs, k1, self.seed)
            if first is None:
                raise torch.OutOfMemoryError(
                    f"{data.get('clip_id')}: OOM even at K={k1} after freeing the cache")
            second = self._try_sample(model_inputs, self.K - k1, self.seed + _SPLIT_SEED_OFFSET)
            if second is None:
                raise torch.OutOfMemoryError(
                    f"{data.get('clip_id')}: OOM on the second half (K={self.K - k1})")
            pred_xy, cot, split = (np.concatenate([first[0], second[0]], axis=0),
                                   first[1] + second[1], True)
            print(f"[alpamayo2-super] {data.get('clip_id')}: OOM at K={self.K}, "
                  f"sampled as {k1}+{self.K - k1} under two seeds", flush=True)
        if pred_xy.shape != (self.K, _N_FUTURE, 2):
            raise AssertionError(f"pred_xy {pred_xy.shape}, expected ({self.K}, {_N_FUTURE}, 2)")
        gt_xy = np.asarray(data["ego_future_xyz"])[0, 0, :, :2]
        return {"pred_xy": pred_xy, "gt_xy": gt_xy, "cot": cot, "n_cameras": len(cams),
                "split": split}

    def _try_sample(self, model_inputs: dict, k: int, seed: int):
        """One sampling attempt; ``None`` on CUDA OOM, after the handler has
        exited and the cache has been freed (see sample_trajectories_from_inputs)."""
        import torch

        try:
            return self._sample(model_inputs, k, seed)
        except torch.OutOfMemoryError:
            oom = True
        if oom:
            self._free()
            print(f"[alpamayo2-super] OOM at K={k}; freed, "
                  f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB now allocated", flush=True)
        return None

    def _sample(self, model_inputs: dict, k: int, seed: int):
        import torch

        torch.cuda.manual_seed_all(seed)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred_xyz, _pred_rot, _logprob, extra = (
                self._model.sample_trajectories_from_data(
                    data=copy.deepcopy(model_inputs),
                    top_p=self.top_p,
                    temperature=self.temperature,
                    num_traj_samples=k,
                    max_generation_length=self.max_generation_length,
                    diffusion_kwargs={"inference_step": self.diffusion_steps},
                    return_extra=True,
                )
            )
        # pred_xyz: (B=1, num_traj_sets=1, k, 64, 3) -> (k, 64, 2)
        pred_xy = pred_xyz.detach().float().cpu().numpy()[0, 0, :, :, :2]
        cot = list(extra.get("cot", [[]])[0]) if isinstance(extra, dict) else []
        return pred_xy, cot

    @staticmethod
    def _free() -> None:
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()


__all__ = ["Alpamayo2SuperNcapAdapter", "DEFAULT_CKPT"]
