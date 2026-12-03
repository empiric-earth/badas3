"""Where the risk comes from: a heatmap over the picture, and the hazardous road user segmented out of it.

BADAS-3.0 reports one collision risk per 2 s window. Its risk head is a single learned query that attends over the
window's 2048 backbone tokens (8 tubelets x a 16 x 16 grid of patches) before it scores the risk, so the tokens that
drive the score can be read off the head:

    from badas3 import BADAS3Model, BADAS3VideoProcessor
    from badas3.hazard import hazard_map, segment_hazard, draw_hazard

    hmap = hazard_map(model, inputs["pixel_values_videos"])[0]        # HazardMap: risk, a 16 x 16 map of the newest step
    obj = segment_hazard(frame_rgb, hmap)                              # HazardObject (mask, box, label) or None
    image = draw_hazard(frame_rgb, hmap, obj)                          # heatmap + outline over the picture

On a stream of consecutive windows, smooth the risk first with the production smoother (the one StreamingSession and
`python -m badas3` use), so a single noisy window does not flash a hazard on and off:

    maps = smooth_risk(maps, RiskSmoother(model.config.risk_smoothing, rate_hz=model.config.fps))

`segment_hazard` and `draw_hazard` then gate on the smoothed risk (`HazardMap.gate_risk`).

`hazard_map` methods (all read the newest of the 8 tubelets, the most recent 2 frames, which carries about half of the
head's attention):

  attention_x_gradient  (default) the head's attention, each token weighted by how much it moves the risk logit
                        (gradient x token, positive part). Its peak lands on the hazard most often.
  gradient_x_token      the positive part of gradient x token alone.
  attention             the head's attention alone (heads averaged): no gradient; its peak often sits just under the
                        hazard, on the road between the ego and it.

The gradient runs through the risk head only, from the backbone tokens, so it costs a few milliseconds.

A heatmap is good at saying which road user is dangerous and poor at drawing its edges: at 1 to 2 s before contact a
hazard covers a few of the 256 cells, and any threshold of the map spills onto road and sky or cuts the object short.
`segment_hazard` therefore lets the map choose and a segmentation model outline: it segments the road users in the
picture and returns the one holding the largest share of the map. Measured on 80 DCA-Bench incidents (risk >= 0.5),
that picks the collision partner far more often than the nearest-vehicle or image-centre heuristics (docs/INFERENCE.md,
"Where the risk comes from").

The default segmenter is torchvision's Mask R-CNN (ResNet-50 FPN v2, COCO), loaded on first use; it needs
torchvision built for the installed torch (badas3 does not depend on it: a mismatched build breaks transformers). Any other segmenter can be passed as a callable: frame (HxWx3 uint8 RGB) -> list of
(mask HxW bool, label str, score float).

The map is defined on the model's 256 x 256 input, which is the whole frame squashed (or, with a source profile, the
frame on its presentation canvas: pass the same `profile` to the functions that map back to pixels).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

GRID = 16
TUBELETS = 8
METHODS = ("attention_x_gradient", "gradient_x_token", "attention")
ROAD_USERS = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
# torchvision COCO category ids of ROAD_USERS
_COCO_IDS = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


@dataclass
class HazardMap:
    """One window: the risk and a 16 x 16 map of the newest tubelet (rows top to bottom), normalised to sum 1."""
    risk: float
    cells: np.ndarray
    method: str
    all_steps: Optional[np.ndarray] = field(default=None, repr=False)   # (8, 16, 16), oldest first, each step summed to its share
    risk_smoothed: Optional[float] = None    # set by smooth_risk: the production RiskSmoother over consecutive windows

    @property
    def gate_risk(self) -> float:
        """The risk the thresholds compare against: the smoothed risk when smooth_risk set it, else the window's raw risk."""
        return self.risk if self.risk_smoothed is None else self.risk_smoothed

    def peak(self) -> Tuple[int, int]:
        """(row, col) of the strongest cell."""
        return tuple(int(i) for i in np.unravel_index(int(np.argmax(self.cells)), self.cells.shape))

    def to_frame(self, height: int, width: int, profile=None) -> np.ndarray:
        """The map over a frame of height x width pixels, float32 in [0, 1] (1 = the strongest cell), bilinear."""
        canvas_h, canvas_w, top, left = _canvas(height, width, profile)
        m = self.cells / max(float(self.cells.max()), 1e-12)
        up = cv2.resize(m.astype(np.float32), (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)
        out = np.zeros((height, width), np.float32)
        ys, xs = max(0, top), max(0, left)
        ye, xe = min(height, top + canvas_h), min(width, left + canvas_w)
        out[ys:ye, xs:xe] = up[ys - top:ye - top, xs - left:xe - left]
        return np.clip(out, 0.0, 1.0)

    def share_in(self, mask: np.ndarray, profile=None) -> float:
        """The share of the map that falls inside a boolean mask of the frame."""
        return float((self.cells * cell_coverage(mask, profile)).sum() / max(float(self.cells.sum()), 1e-12))


@dataclass
class HazardObject:
    """The road user that holds the largest share of the map."""
    mask: np.ndarray            # HxW bool
    box: Tuple[int, int, int, int]   # x0, y0, x1, y1 in pixels
    label: str
    share: float                # share of the map inside the mask
    segmenter_score: float
    risk: float                 # the risk the pick was gated on (HazardMap.gate_risk)


def _canvas(height: int, width: int, profile=None):
    """(canvas_h, canvas_w, top, left): the model input's canvas over the frame, centred (the processor's presentation)."""
    sx = sy = 1.0
    if profile is not None:
        pres = profile.presenter() if hasattr(profile, "presenter") else profile
        if pres is not None:
            sx, sy = float(getattr(pres, "sx", 1.0)), float(getattr(pres, "sy", 1.0))
    cw, ch = int(round(width * sx)), int(round(height * sy))
    return ch, cw, (height - ch) // 2, (width - cw) // 2


def cell_coverage(mask: np.ndarray, profile=None) -> np.ndarray:
    """(16, 16): the fraction of each map cell covered by a boolean mask of the frame."""
    h, w = mask.shape[:2]
    ch, cw, top, left = _canvas(h, w, profile)
    canvas = np.zeros((ch, cw), np.float32)
    ys, xs = max(0, top), max(0, left)
    ye, xe = min(h, top + ch), min(w, left + cw)
    canvas[ys - top:ye - top, xs - left:xe - left] = mask[ys:ye, xs:xe]
    return cv2.resize(canvas, (GRID, GRID), interpolation=cv2.INTER_AREA)


def _head_maps(model, tokens: torch.Tensor):
    """(attention (B, 8, 16, 16), positive gradient x token (B, 8, 16, 16), risk (B,)) from the risk head."""
    head = model.risk_head
    dtype = next(head.parameters()).dtype
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(tokens.device.type, enabled=False):
        tok = tokens.detach().clone().to(dtype).requires_grad_(True)
        q = head.q.expand(tok.size(0), -1, -1)
        pooled, w = head.attn(q, tok, tok, need_weights=True, average_attn_weights=True)
        logit = head.mlp(head.norm(pooled.squeeze(1))).squeeze(-1)
        grad, = torch.autograd.grad(logit.sum(), tok)
    att = w.detach()[:, 0].float()                                   # (B, 2048)
    gxt = torch.relu((grad.float() * tok.detach().float()).sum(-1))  # (B, 2048)
    risk = torch.sigmoid(logit.detach().float())
    b = att.shape[0]
    return att.reshape(b, TUBELETS, GRID, GRID), gxt.reshape(b, TUBELETS, GRID, GRID), risk


def hazard_map(model, pixel_values_videos: Optional[torch.Tensor] = None, *, tokens: Optional[torch.Tensor] = None,
               method: str = "attention_x_gradient") -> List[HazardMap]:
    """One HazardMap per window of a batch. Give the processor's `pixel_values_videos` (B, 3, 16, 256, 256), or the
    backbone `tokens` (B, 2048, 1408) of a forward run with `return_tokens=True`. The model can be eager or warmed up."""
    if method not in METHODS:
        raise ValueError(f"method {method!r}: one of {', '.join(METHODS)}")
    if tokens is None:
        if pixel_values_videos is None:
            raise ValueError("give pixel_values_videos or tokens")
        x = pixel_values_videos.to(next(model.parameters()).device)
        with torch.inference_mode():
            tokens = model(pixel_values_videos=x, return_tokens=True).tokens
    if tokens.shape[1] != TUBELETS * GRID * GRID:
        raise ValueError(f"tokens of shape {tuple(tokens.shape)}: the risk-head map needs the {TUBELETS * GRID * GRID} "
                         "tokens of a BADAS-3.0 window")
    att, gxt, risk = _head_maps(model, tokens)
    m = {"attention_x_gradient": att * gxt, "gradient_x_token": gxt, "attention": att}[method].cpu().numpy()
    out = []
    for i in range(m.shape[0]):
        steps = m[i] / max(float(m[i].sum()), 1e-12)
        newest = steps[-1] / max(float(steps[-1].sum()), 1e-12)
        out.append(HazardMap(risk=float(risk[i]), cells=newest.astype(np.float32), method=method, all_steps=steps.astype(np.float32)))
    return out


_SEGMENTERS = {}


def _dedupe(instances, iou_max: float):
    """Mask non-maximum suppression: drop an instance overlapping a higher-scored one by more than `iou_max` (Mask
    R-CNN often returns a vehicle twice, whole and as a fragment or merged with its neighbour)."""
    kept = []
    for m, lab, sc in sorted(instances, key=lambda x: -x[2]):
        ok = True
        for km, _, _ in kept:
            inter = float((m & km).sum())
            if inter and (inter / float((m | km).sum()) > iou_max or inter / max(float(m.sum()), 1.0) > 0.8):
                ok = False
                break
        if ok:
            kept.append((m, lab, sc))
    return kept


def torchvision_segmenter(device: Optional[str] = None, min_score: float = 0.5, iou_max: float = 0.5) -> Callable:
    """Mask R-CNN (ResNet-50 FPN v2, COCO) from torchvision as a segmenter callable, cached per device: road users
    scored at least `min_score`, duplicate masks suppressed (`iou_max`)."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (dev, min_score, iou_max)
    if key not in _SEGMENTERS:
        try:
            from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
        except ImportError as e:      # pragma: no cover
            raise ImportError("the default segmenter needs torchvision built for your torch (install it from the same index as "
                              "torch), or pass segmenter=") from e
        net = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1).to(dev).eval()

        def run(frame_rgb: np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(frame_rgb)).permute(2, 0, 1).float().div(255).to(dev)
            with torch.inference_mode():
                r = net([t])[0]
            out = []
            for m, lab, sc in zip(r["masks"][:, 0], r["labels"].tolist(), r["scores"].tolist()):
                if sc >= min_score and lab in _COCO_IDS:
                    out.append(((m > 0.5).cpu().numpy(), _COCO_IDS[lab], float(sc)))
            return _dedupe(out, iou_max)
        _SEGMENTERS[key] = run
    return _SEGMENTERS[key]


def segment_hazard(frame_rgb: np.ndarray, hmap: HazardMap, segmenter: Optional[Callable] = None, *,
                   min_risk: float = 0.5, labels: Sequence[str] = ROAD_USERS, profile=None,
                   min_area: int = 50, min_share: float = 0.05) -> Optional[HazardObject]:
    """The road user (among `labels`) holding the largest share of the map, or None when the window's risk is below
    `min_risk` (`hmap.gate_risk`: the smoothed risk after smooth_risk, else the raw one; at low risk the head's attention rests on neutral places and names no hazard), when no road user holds
    at least `min_share` of the map (the map points at something the segmenter does not see), or nothing is found.
    `frame_rgb` is the window's last frame (HxWx3 uint8 RGB), the one `hmap` describes."""
    if hmap.gate_risk < min_risk:
        return None
    seg = segmenter if segmenter is not None else torchvision_segmenter()
    best = None
    for mask, label, score in seg(frame_rgb):
        if label not in labels or mask.sum() < min_area:
            continue
        share = hmap.share_in(mask, profile)
        if best is None or share > best[0]:
            best = (share, mask, label, score)
    if best is None or best[0] < min_share:
        return None
    share, mask, label, score = best
    ys, xs = np.nonzero(mask)
    return HazardObject(mask=mask.astype(bool), box=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                        label=label, share=float(share), segmenter_score=float(score), risk=hmap.gate_risk)


def smooth_risk(maps: Sequence[HazardMap], smoother, start_index: int = 0) -> List[HazardMap]:
    """Run `smoother` (a badas3.RiskSmoother, stepped at the window rate) over consecutive windows, oldest first, and set
    each map's `risk_smoothed`. The smoother keeps its state, so a long video can be passed batch by batch with the same
    smoother; `start_index` is the first map's window index. Returns the same maps."""
    for i, m in enumerate(maps):
        m.risk_smoothed = float(smoother.smooth(start_index + i, m.risk))
    return list(maps)


def draw_hazard(frame_rgb: np.ndarray, hmap: HazardMap, obj: Optional[HazardObject] = None, *, profile=None,
                heat: bool = True, min_risk: float = 0.5, label: bool = True) -> np.ndarray:
    """The frame (HxWx3 uint8 RGB) with the heatmap (where the map is strong, at risk >= `min_risk`) and the hazard's
    outline and a short label in Fired Earth. Returns a new RGB image."""
    img = frame_rgb.astype(np.float32).copy()
    h, w = img.shape[:2]
    if heat and hmap.gate_risk >= min_risk:
        m = hmap.to_frame(h, w, profile)
        col = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].astype(np.float32)
        alpha = (np.clip((m - 0.15) / 0.85, 0, 1) ** 0.8 * 0.7)[..., None]
        img = img * (1 - alpha) + col * alpha
    out = np.clip(img, 0, 255).astype(np.uint8)
    if obj is not None:
        accent = (216, 111, 61)                                     # Fired Earth #D86F3D, RGB
        tint = out.astype(np.float32)
        tint[obj.mask] = tint[obj.mask] * 0.75 + np.array(accent, np.float32) * 0.25
        out = tint.astype(np.uint8)
        th = max(2, int(round(min(h, w) / 240)))
        cnts, _ = cv2.findContours(obj.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, accent, th, cv2.LINE_AA)
        if label:
            text = f"{obj.label}  risk {obj.risk:.2f}"
            scale = max(0.5, min(h, w) / 900)
            (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, th // 2))
            x0 = int(np.clip(obj.box[0], 0, max(0, w - tw - 2 * th)))     # keep the label inside the frame
            y0 = max(tht + 2 * th, obj.box[1] - th)
            cv2.rectangle(out, (x0, y0 - tht - th), (x0 + tw + 2 * th, y0 + base), (21, 20, 17), -1)
            cv2.putText(out, text, (x0 + th, y0), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 243, 240), max(1, th // 2), cv2.LINE_AA)
    return out


__all__ = ["HazardMap", "HazardObject", "METHODS", "ROAD_USERS", "hazard_map", "smooth_risk", "segment_hazard", "draw_hazard",
           "cell_coverage", "torchvision_segmenter", "read_8hz"]


def read_8hz(path: str, fps: float = 8.0):
    """(frames RGB at `fps`, times s): the source frame nearest each point of the model's clock."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit(f"no frames in {path}")
    ticks = np.arange(0.0, len(frames) / src_fps, 1.0 / fps)
    idx = np.minimum(np.round(ticks * src_fps).astype(int), len(frames) - 1)
    return [frames[i][..., ::-1].copy() for i in idx], ticks


def main(argv=None) -> int:
    import argparse, json
    ap = argparse.ArgumentParser(prog="python -m badas3.hazard",
                                 description="Where the risk comes from, window by window: an 8 Hz video with the heatmap "
                                             "and the hazardous road user outlined, and one JSON line per window.")
    ap.add_argument("video")
    ap.add_argument("--out", required=True, help="output video (.mp4), 8 Hz, one frame per window")
    ap.add_argument("--jsonl", help="one line per window: t, risk, risk_smoothed, map peak, the hazard (label, box, share)")
    ap.add_argument("--model", default="empiricearth/badas-3.0")
    ap.add_argument("--method", choices=METHODS, default="attention_x_gradient")
    ap.add_argument("--min-risk", type=float, default=0.5, help="draw and segment only at or above this (smoothed) risk")
    ap.add_argument("--no-smoothing", action="store_true", help="gate on each window's raw risk, not the smoothed one")
    ap.add_argument("--no-segment", action="store_true", help="heatmap only (no segmentation model)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args(argv)
    from .modeling_badas3 import BADAS3Model
    from .processing_badas3 import BADAS3VideoProcessor
    proc = BADAS3VideoProcessor.from_pretrained(a.model)
    dtype = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    model = BADAS3Model.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
    frames, ticks = read_8hz(a.video, float(model.config.fps))
    n = int(model.config.num_frames)
    if len(frames) < n:
        raise SystemExit(f"{a.video}: {len(frames)} frames at the model rate, a window needs {n}")
    seg = None if a.no_segment else torchvision_segmenter(a.device)
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), float(model.config.fps), (w, h))
    log = open(a.jsonl, "w") if a.jsonl else None
    ends = list(range(n - 1, len(frames)))                      # stride 1: every model frame ends a window
    from .smoothing import RiskSmoother
    smoother = None if a.no_smoothing else RiskSmoother(model.config.risk_smoothing, rate_hz=float(model.config.fps))
    for s in range(0, len(ends), a.batch_size):
        chunk = ends[s:s + a.batch_size]
        x = proc([frames[e - n + 1:e + 1] for e in chunk], return_tensors="pt")["pixel_values_videos"].to(a.device, dtype)
        maps = hazard_map(model, x, method=a.method)
        if smoother is not None:
            smooth_risk(maps, smoother, start_index=chunk[0])
        for e, hm in zip(chunk, maps):
            obj = segment_hazard(frames[e], hm, seg, min_risk=a.min_risk) if seg is not None else None
            out.write(draw_hazard(frames[e], hm, obj, min_risk=a.min_risk)[..., ::-1])
            if log:
                rec = {"t": round(float(ticks[e]), 3), "risk": round(hm.risk, 4), "risk_smoothed": round(hm.gate_risk, 4), "peak": list(hm.peak()), "method": hm.method}
                if obj is not None:
                    rec["hazard"] = {"label": obj.label, "box": list(obj.box), "share": round(obj.share, 4)}
                log.write(json.dumps(rec) + "\n")
    out.release()
    if log:
        log.close()
    print(f"[hazard] {len(ends)} windows of {a.video} -> {a.out}" + (f", {a.jsonl}" if a.jsonl else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
