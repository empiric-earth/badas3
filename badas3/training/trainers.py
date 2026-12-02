"""Training loops for BADAS-3.0: one function per task, plain torch.

    train_trajectory(cfg)   two-phase fine-tune of the anchored trajectory head (+ backbone in phase B)
    train_pose_speed(cfg)   pose and speed heads on a frozen-backbone feature cache
    train_risk(cfg)         risk head (optionally with the backbone) on labelled 2 s windows
    train_stitcher(cfg)     trajectory-assembly stitcher on per-window npz sequences
    build_feature_cache(cfg)
    save_for_release(model, out_dir)   -> loadable with BADAS3Model.from_pretrained(out_dir)

Every loop touches only the parameters of the head it trains (plus the backbone
where the recipe says so); the other heads keep their shipped weights, so a
fine-tuned release stays a complete four-head model.

DDP: launch with torchrun and set ddp.enabled; the trainable modules are wrapped,
samplers are distributed, metrics are all-reduced, rank 0 writes files.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset, WeightedRandomSampler

from ..configuration_badas3 import BADAS3Config
from ..modeling_badas3 import BADAS3Model
from ..processing_badas3 import BADAS3VideoProcessor
from .configs import TrainConfig
from .data.manifest import RiskClipDataset, V3ManifestDataset, read_risk_windows
from .data.stitcher import StitcherClips, collate_stitcher
from .features import CachedFeatureDataset, FeatureCache
from .losses import (anchored_multimodal_loss, average_precision, pose_loss, pose_track_error, risk_loss,
                     speed_loss, stitcher_loss, trajectory_metrics)


# ============================================================================ plumbing
@dataclass
class Dist:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    device: str = "cuda"

    @property
    def main(self) -> bool:
        return self.rank == 0


def dist_setup(cfg: TrainConfig) -> Dist:
    """Initialise torch.distributed when cfg.ddp.enabled and WORLD_SIZE > 1; otherwise single process."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if cfg.ddp.enabled and world > 1:
        if not dist.is_initialized():
            dist.init_process_group(backend=cfg.ddp.backend)
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        return Dist(dist.get_rank(), world, local, f"cuda:{local}")
    return Dist(device=cfg.device)


def log(d: Dist, *a) -> None:
    if d.main:
        print(*a, flush=True)


def unwrap(m: nn.Module) -> nn.Module:
    return m.module if isinstance(m, DDP) else m


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))


def build_model(cfg: TrainConfig, device: str) -> BADAS3Model:
    """from_pretrained(cfg.model) or a random model; backbone depth override for tests."""
    if cfg.model:
        model = BADAS3Model.from_pretrained(cfg.model)
        if cfg.backbone_num_hidden_layers is not None:
            raise ValueError("backbone_num_hidden_layers only applies to a randomly initialised model")
    else:
        c = BADAS3Config()
        if cfg.backbone_num_hidden_layers is not None:
            c.backbone = dict(c.backbone, num_hidden_layers=int(cfg.backbone_num_hidden_layers))
        model = BADAS3Model(c)
    return model.to(device).float()


def save_for_release(model: nn.Module, out_dir: str, processor: Optional[BADAS3VideoProcessor] = None,
                     lineage: Optional[dict] = None) -> str:
    """save_pretrained of model + processor into out_dir; `lineage` is recorded under config.lineage["finetune"]."""
    model = unwrap(model)
    os.makedirs(out_dir, exist_ok=True)
    if lineage:
        model.config.lineage = dict(model.config.lineage or {}, finetune=lineage)
    model.save_pretrained(out_dir, safe_serialization=True)
    (processor or BADAS3VideoProcessor(model.config)).save_pretrained(out_dir)
    return out_dir


def make_schedule(opt, kind: str, total_steps: int, wsd_decay_frac: float = 0.15):
    total_steps = max(1, int(total_steps))
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    if kind == "wsd":
        stable = int(total_steps * (1.0 - wsd_decay_frac))
        return torch.optim.lr_scheduler.LambdaLR(
            opt, lambda t: 1.0 if t <= stable else max(0.0, (total_steps - t) / max(1, total_steps - stable)))
    if kind == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 1.0)
    raise ValueError(f"unknown schedule {kind!r}")


def _amp(cfg: TrainConfig, device: str):
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.amp.dtype]
    return torch.autocast("cuda", dtype=dt, enabled=cfg.amp.enabled and str(device).startswith("cuda"))


def _encode(encoder: nn.Module, video: torch.Tensor) -> torch.Tensor:
    """(B, 3, 16, 256, 256) -> (B, 2048, 1408) through a (possibly DDP-wrapped) VJEPA2Encoder."""
    return encoder(pixel_values_videos=video.permute(0, 2, 1, 3, 4).contiguous()).last_hidden_state


def _loader(ds, batch_size: int, d: Dist, shuffle: bool, workers: int, drop_last: bool, collate=None, sampler=None):
    if d.world > 1 and sampler is None:
        sampler = DistributedSampler(ds, d.world, d.rank, shuffle=shuffle, drop_last=drop_last)
        shuffle = False
    elif sampler is not None:
        shuffle = False
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler, num_workers=workers,
                      pin_memory=True, drop_last=drop_last and len(ds) >= batch_size, collate_fn=collate)


def _cycle(loader, sampler_epoch_setter=None):
    epoch = 0
    while True:
        if sampler_epoch_setter is not None:
            sampler_epoch_setter(epoch)
        for b in loader:
            yield b
        epoch += 1


def _reduce_sum(t: torch.Tensor, d: Dist) -> torch.Tensor:
    if d.world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def _freeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def _trainable(module: nn.Module, flag: bool = True) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def _finetune_lineage(cfg: TrainConfig, task: str, extra: Optional[dict] = None) -> dict:
    return {"task": task, "base_model": cfg.model, "config": cfg.to_dict(),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **(extra or {})}


# ============================================================================ trajectory
class TrajectoryTrainable(nn.Module):
    """TrajectoryHead forward with the reference's per-sample history dropout.

    Mirrors TrajectoryHead.forward (kept in sync by hand: the shipped module has no dropout path)
    and replaces the projected history of a random `drop_prob` share of the batch by the learned
    null block, so the same weights serve video-only and video+history inference."""

    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head

    def forward(self, tokens: torch.Tensor, past_pose: Optional[torch.Tensor], drop_prob: float = 0.0):
        h = self.head
        B = tokens.size(0)
        m = h.in_proj(tokens)
        null = h.past_pose_null.unsqueeze(0).expand(B, -1, -1)
        if past_pose is None:
            pp = null
        else:
            pp = h.past_pose_proj(past_pose) + h.past_pose_pos
            if self.training and drop_prob > 0.0:
                keep = (torch.rand(B, 1, 1, device=pp.device) >= drop_prob).to(pp.dtype)
                pp = keep * pp + (1.0 - keep) * null
        dec = h.decoder(tgt=h.mode_queries.unsqueeze(0).expand(B, -1, -1), memory=torch.cat([pp, m], 1))
        logits = h.cls_head(dec).squeeze(-1)
        delta = h.delta_head(dec).view(B, h.n_modes, h.T, h.out_dim)
        return logits, h.anchors.unsqueeze(0) + delta


def train_trajectory(cfg: TrainConfig) -> dict:
    d = dist_setup(cfg)
    set_seed(cfg.seed + d.rank)
    tc, dc = cfg.trajectory, cfg.data
    out_dir = cfg.out_dir
    if d.main:
        os.makedirs(out_dir, exist_ok=True)
        cfg.to_yaml(os.path.join(out_dir, "config.yaml"))
    model = build_model(cfg, d.device)
    dt = model.config.dt

    train_ds = V3ManifestDataset(dc.manifest, dc.clips_root, "train", dc.val_frac, dc.seed, dc.val_uuids_file, dc.max_rows)
    val_ds = V3ManifestDataset(dc.manifest, dc.clips_root, "val", dc.val_frac, dc.seed, dc.val_uuids_file, dc.max_rows)
    if len(val_ds) == 0:
        log(d, "[trajectory] WARNING: empty validation split, validating on train")
        val_ds = train_ds
    rng = np.random.default_rng(cfg.seed)
    val_sub = Subset(val_ds, rng.choice(len(val_ds), size=min(tc.val_subsample, len(val_ds)), replace=False).tolist())
    train_loader = _loader(train_ds, dc.batch_size, d, True, dc.workers, True)
    val_loader = _loader(val_sub, dc.batch_size, d, False, max(1, dc.workers // 2), False)
    log(d, f"[trajectory] train={len(train_ds)} val={len(val_sub)} bs/proc={dc.batch_size} world={d.world} "
           f"phaseA={tc.head_warmup_steps} phaseB={tc.full_ft_steps} lr_head={tc.lr_head} lr_backbone={tc.lr_backbone}")

    _freeze_all(model)
    _trainable(model.trajectory_head)
    model.eval()                                            # backbone frozen and in eval during phase A
    head = TrajectoryTrainable(model.trajectory_head).to(d.device)
    head_run = DDP(head, device_ids=[d.local_rank], find_unused_parameters=cfg.ddp.find_unused_parameters) if d.world > 1 else head
    encoder_run: nn.Module = model.encoder
    total = tc.head_warmup_steps + tc.full_ft_steps
    opt = torch.optim.AdamW([{"params": [p for p in head.parameters() if p.requires_grad], "lr": tc.lr_head,
                              "weight_decay": tc.weight_decay}])
    sched = make_schedule(opt, tc.schedule, total, tc.wsd_decay_frac)
    backbone_trainable = False

    def step_once(batch, train: bool):
        video = batch["video"].to(d.device, non_blocking=True)
        if backbone_trainable and train:
            with _amp(cfg, d.device):
                tokens = _encode(encoder_run, video).float()
        else:
            with torch.no_grad(), _amp(cfg, d.device):
                tokens = _encode(encoder_run, video).float()
        past = batch["past_pose_ego"].to(d.device, non_blocking=True).float() if tc.use_past_pose else None
        gt_xy = batch["gt_xy_future"].to(d.device, non_blocking=True)
        v0 = batch["v0"].to(d.device, non_blocking=True)
        weight = batch["weight"].to(d.device, non_blocking=True)
        logits, controls = head_run(tokens, past, tc.past_pose_drop_prob if train else 0.0)
        loss, parts = anchored_multimodal_loss(logits.float(), controls.float(), gt_xy, v0, dt, tc.classifier_weight,
                                               weight, tc.huber_beta_m, tc.distill_temp)
        return loss, parts, (logits, controls, gt_xy, v0)

    history: list = []
    best = {"ade": float("inf"), "step": 0}
    since_best = 0

    def run_val(step: int, phase: str) -> float:
        head_run.eval(); model.encoder.eval()
        sums = {k: torch.zeros((), device=d.device) for k in ("min_ade_sum", "top1_ade_sum", "min_fde_sum", "n")}
        with torch.no_grad():
            for vb in val_loader:
                _, _, (lg, ctl, gxy, v0) = step_once(vb, train=False)
                m = trajectory_metrics(lg, ctl, gxy, v0, dt)
                for k in sums:
                    sums[k] += m[k]
        for k in sums:
            _reduce_sum(sums[k], d)
        n = sums["n"].clamp_min(1)
        rec = {"step": step, "phase": phase, "min_ade": float(sums["min_ade_sum"] / n),
               "top1_ade": float(sums["top1_ade_sum"] / n), "min_fde": float(sums["min_fde_sum"] / n), "n": int(n)}
        history.append(rec)
        log(d, f"  [val] step={step} phase={phase} minADE={rec['min_ade']:.4f} top1ADE={rec['top1_ade']:.4f} "
               f"minFDE={rec['min_fde']:.4f} n={rec['n']}")
        if d.main:
            state = {"trajectory_head": model.trajectory_head.state_dict(), "step": step, "phase": phase, "min_ade": rec["min_ade"]}
            torch.save(state, os.path.join(out_dir, "trajectory_head_last.pt"))
            if rec["min_ade"] < best["ade"]:
                torch.save(state, os.path.join(out_dir, "trajectory_head_best.pt"))
                if tc.save_release_on_best:
                    save_for_release(model, os.path.join(out_dir, "best"), lineage=_finetune_lineage(cfg, "trajectory", rec))
            with open(os.path.join(out_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=2)
        head_run.train()
        if backbone_trainable:
            model.encoder.train()
        if d.world > 1:
            dist.barrier()
        return rec["min_ade"]

    train_iter = _cycle(train_loader, train_loader.sampler.set_epoch if isinstance(train_loader.sampler, DistributedSampler) else None)
    head_run.train()
    t0 = time.time()
    stopped = False
    for s in range(1, total + 1):
        if s == tc.head_warmup_steps + 1 and tc.full_ft_steps > 0:
            log(d, f"  ==> phase B: unfreezing the backbone at step {s}")
            _trainable(model.encoder)
            model.encoder.train()
            backbone_trainable = True
            encoder_run = DDP(model.encoder, device_ids=[d.local_rank], find_unused_parameters=True,
                              gradient_as_bucket_view=True) if d.world > 1 else model.encoder
            opt = torch.optim.AdamW([
                {"params": [p for p in head.parameters() if p.requires_grad], "lr": tc.lr_head, "weight_decay": tc.weight_decay},
                {"params": list(model.encoder.parameters()), "lr": tc.lr_backbone, "weight_decay": tc.weight_decay}])
            sched = make_schedule(opt, tc.schedule, tc.full_ft_steps, tc.wsd_decay_frac)
        batch = next(train_iter)
        loss, parts, _ = step_once(batch, train=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for g in opt.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
        opt.step(); sched.step()
        phase = "A" if s <= tc.head_warmup_steps else "B"
        if s % tc.log_every == 0 or s == 1:
            rate = s / max(time.time() - t0, 1e-6)
            log(d, f"  step {s}/{total} phase={phase} loss={loss.item():.4f} reg={float(parts['reg_loss']):.4f} "
                   f"cls={float(parts['cls_loss']):.4f} lr={opt.param_groups[0]['lr']:.2e} eta={(total - s) / rate / 3600:.2f}h")
        if s % tc.val_every == 0 or s == total:
            ade = run_val(s, phase)
            if ade < best["ade"] - 1e-6:
                best, since_best = {"ade": ade, "step": s}, 0
            else:
                since_best += 1
            if tc.early_stop_patience > 0 and since_best >= tc.early_stop_patience:
                log(d, f"  [early-stop] {since_best} validations without improvement (best {best['ade']:.4f})")
                stopped = True
                break
    if d.main:
        save_for_release(model, os.path.join(out_dir, "last"), lineage=_finetune_lineage(cfg, "trajectory", {"best": best}))
    if d.world > 1:
        dist.barrier()
    return {"best_min_ade": best["ade"], "best_step": best["step"], "history": history, "out_dir": out_dir,
            "early_stopped": stopped}


# ============================================================================ feature cache
def build_feature_cache(cfg: TrainConfig) -> str:
    """Encode + pool every window of cfg.data.manifest into cfg.pose_speed.cache_dir."""
    device = cfg.device
    model = build_model(cfg, device)
    ds = V3ManifestDataset(cfg.data.manifest, cfg.data.clips_root, "all", max_rows=cfg.data.max_rows)
    ds.manifest = cfg.data.manifest
    cache_dir = cfg.pose_speed.cache_dir or os.path.join(cfg.out_dir, "feature_cache")
    FeatureCache.build(model, ds, cache_dir, cfg.data.batch_size, cfg.data.workers, device, cfg.amp.enabled)
    print(f"[cache] {len(ds)} windows -> {cache_dir}", flush=True)
    return cache_dir


# ============================================================================ pose + speed on the cache
def train_pose_speed(cfg: TrainConfig) -> dict:
    device = cfg.device
    set_seed(cfg.seed)
    pc = cfg.pose_speed
    os.makedirs(cfg.out_dir, exist_ok=True)
    cfg.to_yaml(os.path.join(cfg.out_dir, "config.yaml"))
    model = build_model(cfg, device)
    dt = model.config.dt
    cache = FeatureCache(pc.cache_dir)
    ok = cache.done_indices()
    rs = np.random.RandomState(cfg.seed)
    rs.shuffle(ok)
    n_val = min(max(pc.val_min, int(len(ok) * pc.val_frac)), max(1, len(ok) // 2)) if len(ok) > 1 else 0
    val_idx, tr_idx = ok[:n_val], ok[n_val:]
    print(f"[pose_speed] cached {len(ok)} windows -> train {len(tr_idx)} val {len(val_idx)}", flush=True)
    tr_dl = DataLoader(CachedFeatureDataset(cache, tr_idx), batch_size=pc.batch_size, shuffle=True,
                       num_workers=pc.workers, drop_last=len(tr_idx) >= pc.batch_size)
    va_dl = DataLoader(CachedFeatureDataset(cache, val_idx), batch_size=pc.batch_size, num_workers=pc.workers)
    _freeze_all(model)
    results: dict = {}

    def fit(head: nn.Module, loss_fn, name: str) -> None:
        if pc.reinit_heads:
            head.apply(model._init_weights)
            if name == "pose":                              # reference: zero-init output = straight constant speed
                nn.init.zeros_(head.out.weight); nn.init.zeros_(head.out.bias)
        _trainable(head)
        head.train()
        opt = torch.optim.AdamW(head.parameters(), lr=pc.lr, weight_decay=pc.weight_decay)
        step = 0
        for ep in range(pc.epochs):
            for f, v0, pxy, _ in tr_dl:
                f, v0, pxy = f.to(device), v0.to(device), pxy.to(device)
                loss = loss_fn(head(f), v0, pxy)
                opt.zero_grad(); loss.backward(); opt.step()
                step += 1
                if step % pc.log_every == 0:
                    print(f"  [{name}] ep {ep} step {step} loss {loss.item():.4f}", flush=True)
        results[name + "_final_loss"] = loss.item()
        head.eval()
        _trainable(head, False)

    if "speed" in pc.heads:
        fit(model.speed_head, lambda out, v0, pxy: speed_loss(out, v0), "speed")
        errs = []
        with torch.no_grad():
            for f, v0, _, _ in va_dl:
                p = model.speed_from_head(model.speed_head(f.to(device)))
                errs.append(((p - v0.to(device)).abs() / v0.to(device).clamp_min(1.0)).cpu())
        if errs:
            e = torch.cat(errs)
            results["speed"] = {"median_rel_err": float(e.median()), "p90_rel_err": float(e.quantile(0.9)), "n": int(e.numel())}
            print(f"[speed] median rel err {e.median():.4f} p90 {e.quantile(0.9):.4f}", flush=True)
    if "pose" in pc.heads:
        fit(model.pose_head, lambda out, v0, pxy: pose_loss(out, v0, pxy, dt), "pose")
        errs, jit = [], []
        with torch.no_grad():
            for f, v0, pxy, _ in va_dl:
                e, j = pose_track_error(model.pose_head(f.to(device)), v0.to(device), pxy.to(device), dt)
                errs.append(e.cpu()); jit.append(j.cpu())
        if errs:
            e, j = torch.cat(errs), torch.cat(jit)
            results["pose"] = {"track_err_median_m": float(e.median()), "track_err_mean_m": float(e.mean()),
                               "jitter_rms_median_mps": float(j.median()), "n": int(e.numel())}
            print(f"[pose] track err median {e.median():.3f} m  jitter RMS {j.median():.3f} m/s", flush=True)
    rel = save_for_release(model, os.path.join(cfg.out_dir, "release"), lineage=_finetune_lineage(cfg, "pose_speed", results))
    with open(os.path.join(cfg.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    results["out_dir"] = rel
    return results


# ============================================================================ risk
def train_risk(cfg: TrainConfig) -> dict:
    d = dist_setup(cfg)
    set_seed(cfg.seed + d.rank)
    rc = cfg.risk
    if d.main:
        os.makedirs(cfg.out_dir, exist_ok=True)
        cfg.to_yaml(os.path.join(cfg.out_dir, "config.yaml"))
    model = build_model(cfg, d.device)
    tr_rows, va_rows, info = read_risk_windows(rc.windows_csv, rc.clips_dir, rc.teacher_glob, rc.val_frac_groups, cfg.seed)
    va_rows = va_rows[:rc.val_windows]
    log(d, f"[risk] train {info['n_train']} val {len(va_rows)} windows from {info['n_sources']} source videos, "
           f"pos rate {info['pos_rate']:.3f}, lam={rc.lam_distill}, teacher={'yes' if rc.teacher_glob else 'no'}, "
           f"backbone={'trainable' if rc.lr_backbone > 0 else 'frozen'}")
    _freeze_all(model)
    if not rc.warm_start:
        model.risk_head.apply(model._init_weights)
        nn.init.normal_(model.risk_head.q, std=0.02)
    _trainable(model.risk_head)
    head_run = DDP(model.risk_head, device_ids=[d.local_rank]) if d.world > 1 else model.risk_head
    groups = [{"params": list(model.risk_head.parameters()), "lr": rc.lr_head, "weight_decay": rc.weight_decay}]
    backbone_trainable = rc.lr_backbone > 0
    encoder_run: nn.Module = model.encoder
    model.eval()
    if backbone_trainable:
        _trainable(model.encoder)
        model.encoder.train()
        encoder_run = DDP(model.encoder, device_ids=[d.local_rank], find_unused_parameters=True) if d.world > 1 else model.encoder
        groups.append({"params": list(model.encoder.parameters()), "lr": rc.lr_backbone, "weight_decay": rc.weight_decay})
    opt = torch.optim.AdamW(groups)
    sched = make_schedule(opt, rc.schedule, rc.steps)
    tr_dl = _loader(RiskClipDataset(tr_rows), rc.batch_size, d, True, rc.workers, True)
    va_dl = _loader(RiskClipDataset(va_rows), rc.batch_size, d, False, rc.workers, False) if va_rows else None

    def forward(v):
        if backbone_trainable:
            with _amp(cfg, d.device):
                tok = _encode(encoder_run, v).float()
        else:
            with torch.no_grad(), _amp(cfg, d.device):
                tok = _encode(encoder_run, v).float()
        return head_run(tok).float()

    def evaluate() -> float:
        if va_dl is None:
            return float("nan")
        head_run.eval()
        scores, labels = [], []
        with torch.no_grad():
            for v, y, _, ok, _ in va_dl:
                p = torch.sigmoid(forward(v.to(d.device, non_blocking=True)))
                keep = ok.to(d.device) > 0
                scores.append(p[keep]); labels.append(y.to(d.device)[keep].float())
        s = torch.cat(scores) if scores else torch.zeros(0, device=d.device)
        y = torch.cat(labels) if labels else torch.zeros(0, device=d.device)
        if d.world > 1:                                     # gather variable-length shards
            n = torch.tensor([s.numel()], device=d.device)
            ns = [torch.zeros_like(n) for _ in range(d.world)]
            dist.all_gather(ns, n)
            mx = int(max(int(x) for x in ns))
            pad = lambda t: torch.cat([t, torch.full((mx - t.numel(),), -1.0, device=d.device)])
            gs = [torch.zeros(mx, device=d.device) for _ in range(d.world)]
            gy = [torch.zeros(mx, device=d.device) for _ in range(d.world)]
            dist.all_gather(gs, pad(s)); dist.all_gather(gy, pad(y))
            s = torch.cat([g[:int(k)] for g, k in zip(gs, ns)]); y = torch.cat([g[:int(k)] for g, k in zip(gy, ns)])
        head_run.train()
        return average_precision(s.cpu().numpy(), y.cpu().numpy())

    history: list = []
    best_ap, best_step = -1.0, 0
    it = _cycle(tr_dl, tr_dl.sampler.set_epoch if isinstance(tr_dl.sampler, DistributedSampler) else None)
    head_run.train()
    t0 = time.time()
    for s in range(1, rc.steps + 1):
        v, hard, soft, ok, _ = next(it)
        logit = forward(v.to(d.device, non_blocking=True))
        loss = risk_loss(logit, hard.to(d.device).float(), soft.to(d.device).float(), ok.to(d.device).float(), rc.lam_distill)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], rc.grad_clip)
        opt.step(); sched.step()
        if s % rc.log_every == 0 or s == 1:
            log(d, f"  step {s}/{rc.steps} loss={loss.item():.4f} lr={opt.param_groups[0]['lr']:.2e} "
                   f"{s / max(time.time() - t0, 1e-6):.2f} it/s")
        if s % rc.val_every == 0 or s == rc.steps:
            ap = evaluate()
            history.append({"step": s, "ap": ap, "loss": loss.item()})
            log(d, f"  [val] step={s} AP={ap:.4f} (n={len(va_rows)})")
            if d.main:
                torch.save({"risk_head": model.risk_head.state_dict(), "step": s, "ap": ap},
                           os.path.join(cfg.out_dir, "risk_head_last.pt"))
                if ap == ap and ap > best_ap:
                    best_ap, best_step = ap, s
                    torch.save({"risk_head": model.risk_head.state_dict(), "step": s, "ap": ap},
                               os.path.join(cfg.out_dir, "risk_head_best.pt"))
                with open(os.path.join(cfg.out_dir, "history.json"), "w") as f:
                    json.dump(history, f, indent=2)
    if d.main:
        save_for_release(model, os.path.join(cfg.out_dir, "release"),
                         lineage=_finetune_lineage(cfg, "risk", {"best_ap": best_ap, "best_step": best_step, "data": info}))
    if d.world > 1:
        dist.barrier()
    return {"best_ap": best_ap, "best_step": best_step, "history": history, "out_dir": cfg.out_dir}


# ============================================================================ stitcher
def _split_files(sc) -> tuple:
    import glob
    tr = sorted({f for g in sc.train_globs for f in glob.glob(g)})
    if sc.val_globs:
        va = sorted({f for g in sc.val_globs for f in glob.glob(g)})
    else:                                                    # deterministic hash split of the train files
        va = [f for f in tr if int(hashlib.md5(os.path.basename(f).encode()).hexdigest(), 16) % sc.val_hash_mod == 0]
        tr = [f for f in tr if f not in set(va)]
    if not tr:
        raise FileNotFoundError(f"no stitcher training npz files for {sc.train_globs}")
    return tr, va


def train_stitcher(cfg: TrainConfig) -> dict:
    device = cfg.device
    set_seed(cfg.seed)
    sc = cfg.stitcher
    os.makedirs(cfg.out_dir, exist_ok=True)
    cfg.to_yaml(os.path.join(cfg.out_dir, "config.yaml"))
    model = build_model(cfg, device)
    st = model.stitcher
    _freeze_all(model)
    if not sc.warm_start:
        st.apply(model._init_weights)
        nn.init.zeros_(st.out.weight); nn.init.zeros_(st.out.bias)
        nn.init.normal_(st.fq, std=0.02)
    _trainable(st)
    tr_files, va_files = _split_files(sc)
    ds = StitcherClips(tr_files, sc.context_windows, sc.window_stride, y_sign=sc.gt_y_sign)
    print(f"[stitcher] train clips {len(tr_files)} ({len(ds)} chunks) val clips {len(va_files)}", flush=True)
    sampler = None
    if sc.turn_sample:
        w = 1.0 + 8.0 * np.minimum(np.asarray(ds.turn_mag), 1.6)
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(ds), replacement=True)
    dl = DataLoader(ds, batch_size=sc.batch_size, shuffle=sampler is None, sampler=sampler, num_workers=sc.workers,
                    collate_fn=collate_stitcher)
    opt = torch.optim.AdamW(st.parameters(), lr=sc.lr, weight_decay=sc.weight_decay)
    total = max(1, sc.epochs * max(1, len(ds) // sc.batch_size))
    sched = None
    if sc.cosine:
        warm = max(1, total // 50)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda t: t / warm if t < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min((t - warm) / max(1, total - warm), 1.0))))
    ema = {k: v.detach().clone() for k, v in st.state_dict().items()} if sc.ema_decay > 0 else None
    hor = int(round(sc.horizons_s[-1] / model.config.dt))
    best = (float("inf"), -1)
    best_state = None
    step = 0
    history: list = []
    for ep in range(sc.epochs):
        st.train()
        for batch in dl:
            L, _, _ = stitcher_loss(st, batch, sc, model.config.dt)
            opt.zero_grad(); L.backward(); opt.step()
            if sched is not None:
                sched.step()
            if ema is not None:
                with torch.no_grad():
                    for k, v in st.state_dict().items():
                        ema[k].mul_(sc.ema_decay).add_(v, alpha=1 - sc.ema_decay) if v.dtype.is_floating_point else ema[k].copy_(v)
            step += 1
            if step % sc.log_every == 0 or step == 1:
                print(f"  ep {ep} step {step}/{total} loss {L.item():.4f}", flush=True)
            if sc.max_steps and step >= sc.max_steps:
                break
        live = None
        if ema is not None:
            live = {k: v.detach().clone() for k, v in st.state_dict().items()}
            st.load_state_dict(ema)
        st.eval()
        errs = []
        with torch.no_grad():
            for f in va_files:
                vds = StitcherClips([f], sc.context_windows, sc.window_stride, y_sign=sc.gt_y_sign)
                if not len(vds):
                    continue
                b = collate_stitcher([vds[i] for i in range(0, len(vds), 2)])
                _, psi, dg = stitcher_loss(st, b, sc, model.config.dt)
                h = min(hor, psi.shape[1] - 1)
                errs.append(float(torch.rad2deg((psi[:, h] - dg[:, h]).abs()).mean()))
        mae = float(np.mean(errs)) if errs else L.item()
        history.append({"epoch": ep, "val_yaw_mae_deg": mae if errs else None, "train_loss": L.item()})
        print(f"[stitcher] ep {ep} val {sc.horizons_s[-1]:.0f}s-yaw MAE {mae:.3f}" + ("" if errs else " (no val clips: train loss)"), flush=True)
        if mae < best[0]:
            best = (mae, ep)
            best_state = {k: v.detach().clone() for k, v in st.state_dict().items()}
            torch.save(best_state, os.path.join(cfg.out_dir, "stitcher_best.pt"))
        if live is not None:
            st.load_state_dict(live)
        if sc.max_steps and step >= sc.max_steps:
            break
    if best_state is not None:
        st.load_state_dict(best_state)
    rel = save_for_release(model, os.path.join(cfg.out_dir, "release"),
                           lineage=_finetune_lineage(cfg, "stitcher", {"best_val_yaw_mae_deg": best[0], "best_epoch": best[1]}))
    with open(os.path.join(cfg.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    return {"best_val_yaw_mae_deg": best[0], "best_epoch": best[1], "history": history, "out_dir": rel}


# ============================================================================ dispatch
TASKS = {"trajectory": train_trajectory, "pose_speed": train_pose_speed, "risk": train_risk,
         "stitcher": train_stitcher, "cache": build_feature_cache}


def run_task(cfg: TrainConfig):
    if cfg.task in TASKS:
        return TASKS[cfg.task](cfg)
    if cfg.task == "build_nexar_risk":
        from .data.nexar_collision import build_nexar_risk_windows, download_nexar_collision
        n = cfg.nexar_collision
        root = n.root or download_nexar_collision(os.path.join(cfg.out_dir, "nexar_collision_prediction"), limit=n.limit)
        return build_nexar_risk_windows(root, n.out_dir or os.path.join(cfg.out_dir, "nexar_risk_windows"),
                                        n.horizon_s, n.negative_gap_s, n.stride_s, n.first_anchor_s,
                                        n.negative_stride_s, n.event_column, n.limit)
    if cfg.task == "build_physicalai":
        from .data.physicalai import build_physicalai_windows, download_physicalai_chunk, find_clips
        p = cfg.physicalai
        root = p.root or os.path.join(cfg.out_dir, "physicalai_raw")
        if not find_clips(root) and p.hf_chunks:
            for c in p.hf_chunks:
                download_physicalai_chunk(root, int(c))
        return build_physicalai_windows(root, p.out_dir or os.path.join(cfg.out_dir, "physicalai_v3"),
                                        p.window_stride_s, p.first_anchor_s, p.limit)
    if cfg.task == "extract_stitcher":
        import glob
        from .data.stitcher import extract_stitcher_clip, load_gt_track
        e = cfg.stitcher_extract
        model = build_model(cfg, cfg.device).eval()
        vids = sorted(glob.glob(e.videos))[: e.limit]
        out_dir = e.out_dir or os.path.join(cfg.out_dir, "stitcher_data")
        written = []
        for v in vids:
            gt = os.path.splitext(v)[0] + e.gt_suffix
            if not os.path.exists(gt):
                continue
            xyz, t = load_gt_track(gt)
            r = extract_stitcher_clip(model, v, xyz, t, os.path.join(out_dir, os.path.splitext(os.path.basename(v))[0] + ".npz"),
                                      e.stride_frames, cfg.device, amp=cfg.amp.enabled)
            if r:
                written.append(r)
        print(f"[extract_stitcher] {len(written)} clips -> {out_dir}", flush=True)
        return written
    raise ValueError(f"unknown task {cfg.task!r}; choose from {sorted(TASKS)} + build_nexar_risk, build_physicalai, extract_stitcher")


__all__ = ["train_trajectory", "train_pose_speed", "train_risk", "train_stitcher", "build_feature_cache",
           "save_for_release", "build_model", "run_task", "TrajectoryTrainable", "TASKS"]
