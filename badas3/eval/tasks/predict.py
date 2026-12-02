"""Per-window model outputs on any prepared window set, no ground truth needed (your own videos, `datasets/video.py`).

    python -m badas3.eval predict --root OUT --set video --out preds.jsonl [--profile cam.profile.json] [--dtype bf16]

One JSON line per manifest window, in manifest order: uuid, window_idx, clip_id and t0_s (when the set carries them),
risk_prob (sigmoid of the risk head), speed_mps (the speed the trajectory was integrated with) and speed_head_mps,
and the K = 6 candidate futures ranked as the model ranks them (`modes_xy`, (6, 64, 2) metres in the anchor ego frame:
x forward, y left, 10 Hz from t0 + 0.1 s; `mode_logits` beside them). The forward is the trajectory task's
(`BADAS3Runner.forward`, backbone under `--dtype`, heads in fp32); `--speed-source sensor` reads v0 from the set's GT
poses and so needs a set prepared with poses. With `--profile` (a saved source profile holding a `speed` factor) or
`--speed-factor K` the speed and the futures are the few-shot ones, head speed x the factor, unless `--speed-source`
says head or sensor; a profile's presentation must be the one the set was prepared with (`prepare --profile`).

Beside `--out`, `<out stem>.risk.jsonl` holds the same windows in the risk task's prediction format (clip_id,
window_index = the window's first model frame, timestamp = its last frame in s, probability to 4 decimals), so
`python -m badas3.eval risk score --set video --predictions <out stem>.risk.jsonl --data <root>` scores labelled videos.
With `prepare video --stride 0.125` the windows are exactly the risk task's sliding windows; the pixels are the prepared
256x256 clips (one H.264 re-encode) rather than the risk task's direct decode, so `risk run --set video` is the
published protocol and this path a close approximation of it.

Device: `--device` defaults to cuda:0 when a GPU is visible, else cpu; on cpu the backbone runs in fp32 (bf16 autocast
is a CUDA path), about 40 s per window on a 32-core CPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import batched, resolve_set, source_profile

K_MODES = 6


def run_predict(root, set_name: str, out, model: str = "nexar-ai/badas-3.0", revision=None, device=None,
                dtype: str = "bf16", speed_source=None, batch_size: int = 8, limit=None, runner=None,
                profile=None, speed_factor=None) -> dict:
    """`profile`: the path of a saved source profile; `speed_factor`: a known factor instead (SourceProfile.with_fixed).
    `speed_source` None: fewshot when either gives a `speed` factor, else head."""
    from types import SimpleNamespace
    import torch
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if not str(device).startswith("cuda") and dtype == "bf16":
        print("[predict] cpu: fp32 (bf16 autocast is the CUDA path)", flush=True)
        dtype = "fp32"
    from ..formats import V3Manifest
    from ..model import BADAS3Runner
    set_dir = resolve_set(root, set_name)
    prof = source_profile(SimpleNamespace(profile=profile, revision=revision, set_name=set_name), set_dir)
    if speed_factor is not None:
        prof.with_fixed(speed_factor)
    k = prof.k("speed")
    speed_source = speed_source or ("head" if k is None else "fewshot")
    if speed_source == "fewshot" and k is None:
        raise ValueError("speed_source 'fewshot' needs a speed factor: a profile holding one, or speed_factor")
    man = V3Manifest(set_dir, limit=limit)
    rows = man.rows()
    runner = runner or BADAS3Runner(model, device, dtype, revision=revision)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    risk_out = out.with_name(out.name.split(".")[0] + ".risk.jsonl")
    with open(out, "w") as f, open(risk_out, "w") as fr:
        for idx in batched(list(range(len(man))), batch_size):
            wins = [man[i] for i in idx]
            x = runner.pixels([w.frames(rgb=True) for w in wins])
            speed = torch.tensor([w.v0_sensor for w in wins], dtype=torch.float32) if speed_source == "sensor" else None
            o = runner.forward(x, speed_source, speed, None, 1.0 if k is None else k)
            logits, xy = o.trajectory_logits.cpu().numpy(), o.trajectory_xy.cpu().numpy()
            for b, (i, w) in enumerate(zip(idx, wins)):
                order = logits[b].argsort()[::-1][:K_MODES]
                rec = {"uuid": w.uuid, "window_idx": w.window_idx,
                       **{k: rows[i][k] for k in ("clip_id", "t0_s") if k in rows[i]},
                       "risk_prob": round(float(o.risk_prob[b]), 6), "speed_mps": round(float(o.speed_mps[b]), 4),
                       "speed_head_mps": round(float(o.speed_head_mps[b]), 4),
                       "mode_logits": [round(float(v), 5) for v in logits[b][order]],
                       "modes_xy": np.round(xy[b][order].astype(np.float64), 3).tolist()}
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                if "t0_s" in rec:                    # the risk task's window: first model frame, last frame's time
                    k_last = int(round(rec["t0_s"] * 8)) - 1
                    fr.write(json.dumps({"clip_id": rec.get("clip_id", w.uuid), "window_index": k_last - 15,
                                         "timestamp": round(k_last / 8, 3), "probability": round(rec["risk_prob"], 4)},
                                        separators=(",", ":")) + "\n")
                n += 1
    print(f"[predict] {n} windows of {set_dir} -> {out} (risk format: {risk_out})", flush=True)
    return {"n_windows": n, "out": str(out), "risk_out": str(risk_out)}


__all__ = ["run_predict"]
