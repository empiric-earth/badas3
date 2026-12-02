"""Frozen-backbone feature cache for the pose and speed heads.

The pose and speed heads read the 4x4 spatially pooled tokens (128 x 1408 per
window). Running the 1B backbone once over a manifest and caching those tokens
makes a head sweep a matter of minutes (the reference cached 2048 tokens first,
1.38 TB per epoch of random reads, then moved to the 128-token cache: 0.36 MB
per window).

Layout of a cache directory:

    feats128.npy   (N, 128, 1408) float16 memmap, row i = dataset item i (split "all" order)
    v0.npy         (N,)           float32  anchor speed, m/s
    past_xy.npy    (N, 20, 2)     float32  past track in the anchor frame (row 19 = 0, 0)
    past_pose.npy  (N, 20, 7)     float32  (x, y, z, roll, pitch, sin yaw, cos yaw)
    done.npy       (N,)           bool     row written (a partial cache is usable)
    index.json     manifest path, uuids, clip paths, pooled-token grid, model lineage
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class FeatureCache:
    FEATS, V0, PAST_XY, PAST_POSE, DONE, INDEX = ("feats128.npy", "v0.npy", "past_xy.npy", "past_pose.npy",
                                                   "done.npy", "index.json")

    def __init__(self, cache_dir: str):
        self.dir = cache_dir
        with open(os.path.join(cache_dir, self.INDEX)) as f:
            self.index = json.load(f)
        self.n = int(self.index["n"])
        self._f = self._v0 = self._pxy = self._pp = None

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, model, dataset: Dataset, cache_dir: str, batch_size: int = 8, workers: int = 4,
              device: str = "cuda", amp: bool = True, overwrite: bool = False, log_every: int = 50) -> "FeatureCache":
        """Encode + pool every item of `dataset` (a V3ManifestDataset, normally split="all")."""
        os.makedirs(cache_dir, exist_ok=True)
        n = len(dataset)
        ntok, dim = model.config.num_pooled_tokens, model.config.feature_dim
        mode = "w+" if overwrite or not os.path.exists(os.path.join(cache_dir, cls.FEATS)) else "r+"
        feats = np.lib.format.open_memmap(os.path.join(cache_dir, cls.FEATS), mode=mode, dtype=np.float16,
                                          shape=(n, ntok, dim))
        v0 = np.lib.format.open_memmap(os.path.join(cache_dir, cls.V0), mode=mode, dtype=np.float32, shape=(n,))
        pxy = np.lib.format.open_memmap(os.path.join(cache_dir, cls.PAST_XY), mode=mode, dtype=np.float32, shape=(n, 20, 2))
        pp = np.lib.format.open_memmap(os.path.join(cache_dir, cls.PAST_POSE), mode=mode, dtype=np.float32, shape=(n, 20, 7))
        done_path = os.path.join(cache_dir, cls.DONE)
        done = np.load(done_path) if (mode == "r+" and os.path.exists(done_path)) else np.zeros(n, bool)
        todo = np.nonzero(~done)[0]
        loader = DataLoader(torch.utils.data.Subset(dataset, todo.tolist()), batch_size=batch_size,
                            num_workers=workers, shuffle=False)
        model.eval()
        dtype = torch.bfloat16 if amp else torch.float32
        t0 = time.time()
        with torch.inference_mode():
            for bi, batch in enumerate(loader):
                video = batch["video"].to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=dtype, enabled=amp and str(device).startswith("cuda")):
                    pooled = model.pool(model.encode(video))
                idx = batch["idx"].numpy()
                feats[idx] = pooled.half().cpu().numpy()
                v0[idx] = batch["v0"].numpy()
                pxy[idx] = batch["past_xy"].numpy()
                pp[idx] = batch["past_pose_ego"].numpy()
                done[idx] = True
                if (bi + 1) % log_every == 0:
                    print(f"[cache] {int(done.sum())}/{n} windows, {time.time() - t0:.0f}s", flush=True)
        for m in (feats, v0, pxy, pp):
            m.flush()
        np.save(done_path, done)
        index = {"n": n, "pooled_tokens": ntok, "feature_dim": dim, "manifest": getattr(dataset, "manifest", None),
                 "uuids": list(getattr(dataset, "uuids", [])), "clips": list(getattr(dataset, "paths", [])),
                 "lineage": getattr(model.config, "lineage", {}), "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with open(os.path.join(cache_dir, cls.INDEX), "w") as f:
            json.dump(index, f)
        return cls(cache_dir)

    # ------------------------------------------------------------------ read
    def _open(self) -> None:
        if self._f is None:                              # lazy per-process open: memmaps do not fork well
            self._f = np.load(os.path.join(self.dir, self.FEATS), mmap_mode="r")
            self._v0 = np.load(os.path.join(self.dir, self.V0), mmap_mode="r")
            self._pxy = np.load(os.path.join(self.dir, self.PAST_XY), mmap_mode="r")
            self._pp = np.load(os.path.join(self.dir, self.PAST_POSE), mmap_mode="r")

    def done_indices(self) -> np.ndarray:
        return np.nonzero(np.load(os.path.join(self.dir, self.DONE)))[0]

    def __len__(self) -> int:
        return self.n

    def row(self, j: int):
        self._open()
        return (torch.from_numpy(np.asarray(self._f[j], dtype=np.float32)), torch.tensor(float(self._v0[j])),
                torch.from_numpy(np.asarray(self._pxy[j])), torch.from_numpy(np.asarray(self._pp[j])))


class CachedFeatureDataset(Dataset):
    """Rows of a FeatureCache: (feats (128,1408) f32, v0, past_xy (20,2), past_pose (20,7))."""

    def __init__(self, cache: FeatureCache, indices: Optional[Sequence[int]] = None):
        self.cache = cache
        self.idx = np.asarray(indices if indices is not None else cache.done_indices())

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        return self.cache.row(int(self.idx[i]))


__all__ = ["FeatureCache", "CachedFeatureDataset"]
