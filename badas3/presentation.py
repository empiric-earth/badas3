"""Presentation: bring a front camera into the geometry BADAS-3 was trained on before the square resize.

BADAS-3 was trained on two cameras, both 16:9 with the full frame squashed to 256x256: the Nexar dashcam (focal length
0.60 of the frame width) and the PhysicalAI-AV front wide camera (0.48). A camera with a narrower lens reaches the model
zoomed in. The rules, in order, with no fitted parameter (`resolve`):

  P1  the frame is placed on a 16:9 canvas with square pixels (never squashed from another aspect directly);
  P2  a lens inside the training range [0.48, target] keeps its width (no padding, no cropping): `in-envelope`;
  P3  a narrower lens (fx / W > target) gets a canvas of width fx / target: black bars where the canvas exceeds the
      frame, a centre crop where the frame exceeds the canvas (tall or portrait sensors): `lens-matched`;
  P4  a lens wider than the training range keeps its width too: `wider` (not validated: no such camera was measured);
  generic  no intrinsics: P1 alone, the frame's own width on a 16:9 canvas, pixels taken as square.

`target` is the Nexar value, 0.60. The benchmark sets' camera constants ship in eval/datasets/data/lens_match.json (each
dataset's own calibration); nothing is read from benchmark results. A camera is given as focal lengths in pixels with the
image size, or as a horizontal field of view (`camera`). The resolved presentation of a source is held, saved and reused
by `badas3.profile.SourceProfile`; see docs/INFERENCE.md, "The source profile".
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

TRAIN_ASPECT = 16 / 9
TRAIN_WIDE = 0.48      # PhysicalAI-AV front wide (f-theta, 120 deg), focal / width at the image centre
TRAIN_NEXAR = 0.60     # Nexar dashcam, focal / width: the default target
DATA = Path(__file__).parent / "eval" / "datasets" / "data" / "lens_match.json"


@dataclass(frozen=True)
class Presentation:
    """Canvas size relative to the frame: `sx` times its width, `sy` times its height (a factor below 1 crops)."""
    sx: float
    sy: float
    target: float
    camera: str = ""

    @property
    def identity(self) -> bool:
        return self.sx == 1.0 and self.sy == 1.0

    def apply(self, frame):
        """An HxWxC numpy frame, or a (C, H, W) torch tensor (a GPU-decoded frame), on its canvas."""
        return canvas(frame, self.sx, self.sy)

    def describe(self) -> dict:
        return {**asdict(self), "rule": "16:9 canvas, focal / canvas width = target; black fill; centre crop where the frame exceeds it"}


def factors(fx_over_w: float, fy_over_h: float, target: float = TRAIN_NEXAR) -> tuple:
    """(sx, sy) for a camera with the given focal lengths over image size. Rounded to 3 decimals: the canvas is the
    same on every machine."""
    if not TRAIN_WIDE <= target <= TRAIN_NEXAR + 1e-9:
        raise ValueError(f"target {target} is outside the training range [{TRAIN_WIDE}, {TRAIN_NEXAR}]")
    sx = max(fx_over_w / target, 1.0)                 # a lens inside the range, or wider, keeps its width
    sy = fy_over_h / (fx_over_w / sx * TRAIN_ASPECT)  # 16:9 canvas with square pixels
    return round(sx, 3), round(sy, 3)


def camera(fx: Optional[float] = None, fy: Optional[float] = None, width: Optional[int] = None, height: Optional[int] = None,
           hfov_deg: Optional[float] = None, source: str = "") -> dict:
    """What is known about a camera, as a profile records it: {"fx_over_w", "fy_over_h", "width", "height", "source"}
    (+ the inputs given). `fx`, `fy` in pixels of a `width` x `height` image (fy defaults to fx: square pixels), or
    `hfov_deg`, the horizontal field of view of a pinhole (fx / W = 0.5 / tan(hfov / 2)); neither: {"source": "none"}
    with the size when given, the generic case."""
    import math
    cam = {k: v for k, v in (("width", width), ("height", height)) if v}
    if fx is None and hfov_deg is None:
        return {**cam, "source": "none"}
    if not (width and height):
        raise ValueError("a camera needs the image width and height next to fx or the field of view")
    if fx is not None:
        cam.update(fx=float(fx), fy=float(fy if fy is not None else fx))
    else:
        if not 1.0 < hfov_deg < 179.0:
            raise ValueError(f"horizontal field of view {hfov_deg} deg is not a pinhole camera's")
        cam.update(hfov_deg=float(hfov_deg), fx=0.5 * width / math.tan(math.radians(hfov_deg) / 2.0))
        cam["fy"] = cam["fx"]
    return {**cam, "fx_over_w": round(cam["fx"] / width, 4), "fy_over_h": round(cam["fy"] / height, 4), "source": source or "user"}


def resolve(cam: dict, target: float = TRAIN_NEXAR) -> dict:
    """The presentation of a camera (`camera`, or a lens_match.json entry): {"rule", "sx", "sy", "target"} with rule
    in-envelope | lens-matched | wider | generic (module docstring). Generic needs the image size."""
    f = cam.get("fx_over_w")
    if f is None:
        if not (cam.get("width") and cam.get("height")):
            raise ValueError("the generic presentation needs the image width and height")
        return {"rule": "generic", "sx": 1.0, "sy": round(cam["width"] / cam["height"] / TRAIN_ASPECT, 3), "target": None}
    sx, sy = factors(f, cam["fy_over_h"], float(target))
    rule = "lens-matched" if sx > 1.0 else ("wider" if f < TRAIN_WIDE - 0.02 else "in-envelope")
    return {"rule": rule, "sx": sx, "sy": sy, "target": float(target)}


def canvas(frame_bgr, sx: float, sy: float):
    """The frame centred on a black canvas of round(W * sx) x round(H * sy); an axis with a factor below 1 is centre-cropped."""
    if not isinstance(frame_bgr, np.ndarray):         # a (C, H, W) torch tensor: the same canvas, on its device
        import torch.nn.functional as F
        H, W = frame_bgr.shape[-2:]
        w, h = int(round(W * sx)), int(round(H * sy))
        x, y = max(W - w, 0) // 2, max(H - h, 0) // 2
        f = frame_bgr[..., y:y + min(h, H), x:x + min(w, W)]
        left, top = (w - f.shape[-1]) // 2, (h - f.shape[-2]) // 2
        return f if (left, top) == (0, 0) and f.shape[-2:] == (h, w) else F.pad(f, (left, w - f.shape[-1] - left, top, h - f.shape[-2] - top))
    import cv2
    H, W = frame_bgr.shape[:2]
    w, h = int(round(W * sx)), int(round(H * sy))
    if w < W:
        x = (W - w) // 2
        frame_bgr, W = frame_bgr[:, x:x + w], w
    if h < H:
        y = (H - h) // 2
        frame_bgr, H = frame_bgr[y:y + h], h
    if w == W and h == H:
        return frame_bgr
    left, top = (w - W) // 2, (h - H) // 2
    return cv2.copyMakeBorder(frame_bgr, top, h - H - top, left, w - W - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def cameras() -> dict:
    """The benchmark sets' camera constants (lens_match.json), by set name."""
    d = json.loads(DATA.read_text())
    return {**d["cameras"], **{a: d["cameras"][s] for a, s in d["aliases"].items()}}


def present(frame_bgr: np.ndarray, presentation: Optional[Presentation]) -> np.ndarray:
    return frame_bgr if presentation is None else presentation.apply(frame_bgr)


# ============================================================================ two-sided replicate pad (BADAS-VO R1)
def pad_amounts(h: int, w: int, aspect: float = TRAIN_ASPECT) -> tuple:
    """(top, bottom, left, right): the replicate pad that brings an h x w frame to `aspect`, in one direction only and
    never cropping. Wider than 16:9 (KITTI 3.3:1) gets top / bottom bands, narrower (Waymo 3:2, a portrait camera)
    left / right bands; the odd pixel goes to the bottom / right. The wide case is
    `badas3.eval.tasks.ego_pose.pad_to_training_aspect` exactly."""
    r = w / h
    if r > aspect + 1e-6:
        nh = int(round(w / aspect))
        d = (nh - h) // 2
        return d, nh - h - d, 0, 0
    if r < aspect - 1e-6:
        nw = int(round(h * aspect))
        d = (nw - w) // 2
        return 0, 0, d, nw - w - d
    return 0, 0, 0, 0


def pad_to_aspect(frame, aspect: float = TRAIN_ASPECT):
    """A frame replicate-padded to `aspect` on both sides of the short axis (`pad_amounts`): an HxWxC numpy frame
    (OpenCV) or a torch tensor (..., H, W) (a GPU-decoded (C, H, W) frame). A 16:9 frame comes back unchanged."""
    if not isinstance(frame, np.ndarray):
        import torch.nn.functional as F
        t, b, l, r = pad_amounts(frame.shape[-2], frame.shape[-1], aspect)
        if not (t or b or l or r):
            return frame
        x = frame.reshape(-1, 1, *frame.shape[-2:])
        x = F.pad(x.float(), (l, r, t, b), mode="replicate").to(frame.dtype)
        return x.reshape(*frame.shape[:-2], *x.shape[-2:])
    import cv2
    t, b, l, r = pad_amounts(frame.shape[0], frame.shape[1], aspect)
    return cv2.copyMakeBorder(frame, t, b, l, r, cv2.BORDER_REPLICATE) if (t or b or l or r) else frame


# ============================================================================ the joint presentation policy (streaming models)
REF_HFOV, REF_VFOV = 120.0, 67.5            # the training reference: PAI front wide, 1920 x 1080, f-theta
REF_W, REF_H = 1920, 1080


@dataclass(frozen=True)
class CameraMeta:
    """A camera as the policy reads it: native size, and the full-frame FOVs in degrees when known (`projection`
    "pinhole" or "ftheta"). Without FOVs the anisotropy comes from the pixel aspect (square angular pixels)."""
    width: int
    height: int
    hfov_deg: Optional[float] = None
    vfov_deg: Optional[float] = None
    projection: str = "pinhole"
    name: str = ""

    @property
    def has_fov(self) -> bool:
        return self.hfov_deg is not None and self.vfov_deg is not None

    @classmethod
    def from_intrinsics(cls, width, height, fx, fy=None, name: str = "") -> "CameraMeta":
        import math
        fy = fx if fy is None else fy
        return cls(int(width), int(height), math.degrees(2 * math.atan(width / 2 / fx)),
                   math.degrees(2 * math.atan(height / 2 / fy)), "pinhole", name)

    def anisotropy(self) -> float:
        """a = m_h / m_v of the plain squash relative to the reference: (120 / HFOV) / (67.5 / VFOV), or with no FOV
        (16 / 9) / (W / H)."""
        if self.has_fov:
            return (REF_HFOV / self.hfov_deg) / (REF_VFOV / self.vfov_deg)
        return (REF_W / REF_H) / (self.width / self.height)


@dataclass(frozen=True)
class PresentationPlan:
    """The policy's transform of one camera: a replicate pad (top, bottom, left, right) of the native frame before the
    square resize (all zeros: the identity), with the rule that chose it and the anisotropy before and after."""
    rule: str
    pad: tuple
    anisotropy: float
    anisotropy_after: float
    camera: dict

    @property
    def identity(self) -> bool:
        return not any(self.pad)

    def apply(self, frame):
        """An HxWxC numpy frame (OpenCV) or a (..., H, W) torch tensor, padded (the resize follows in the pipeline)."""
        if self.identity:
            return frame
        t, b, l, r = self.pad
        if not isinstance(frame, np.ndarray):
            import torch.nn.functional as F
            x = frame.reshape(-1, 1, *frame.shape[-2:])
            x = F.pad(x.float(), (l, r, t, b), mode="replicate").to(frame.dtype)
            return x.reshape(*frame.shape[:-2], *x.shape[-2:])
        import cv2
        return cv2.copyMakeBorder(frame, t, b, l, r, cv2.BORDER_REPLICATE)

    def describe(self) -> dict:
        return {"rule": self.rule, "pad": list(self.pad), "anisotropy": self.anisotropy,
                "anisotropy_after": self.anisotropy_after, "camera": self.camera}


def plan_presentation(camera: CameraMeta, a_lo: float = 0.75, a_hi: float = 1.67) -> PresentationPlan:
    """The joint policy (release spec `presentation`, docs/SCHEMA.md). One camera in, one transform out:
      a in [a_lo, a_hi] (16:9, Waymo 3:2, a 4:3 camera ...)  identity: the plain squash.
      a > a_hi (portrait / narrow: AV2 front)                 R1': replicate-pad left / right just enough that a = a_hi;
                                                              never crops.
      a < a_lo (wide: KITTI, a 150 deg rig)                   the frame is left as delivered: it keeps the presentation
                                                              its benchmark (or the caller's source profile) gives it.
    R3 (an output calibration) is not a presentation: it applies only where calibration shots exist (MotionStream's
    `fit_output_calibration`). There is no analytic scale (R2)."""
    a = camera.anisotropy()
    w, h = int(camera.width), int(camera.height)
    if a > a_hi:
        W = int(round(w * a / a_hi))
        d = W - w
        return PresentationPlan("R1'-bounded", (0, 0, d // 2, d - d // 2), a, a * w / W, asdict(camera))
    rule = "identity" if a >= a_lo else "wide-keep"
    return PresentationPlan(rule, (0, 0, 0, 0), a, a, asdict(camera))


# ============================================================================ wide cameras: the multi-view crops
def _frac_for_hfov(camera: CameraMeta, hfov: float) -> float:
    """The central fraction of the frame's width that covers `hfov` degrees: linear in the angle for an f-theta or
    cylindrical projection, by tangent for a pinhole one."""
    import math
    if hfov >= camera.hfov_deg:
        return 1.0
    if camera.projection in ("ftheta", "cylindrical"):
        return hfov / camera.hfov_deg
    return math.tan(math.radians(hfov) / 2) / math.tan(math.radians(camera.hfov_deg) / 2)


def multiview_columns(camera: CameraMeta, hfov_ref: float = 120.0, views: int = 3) -> Optional[list]:
    """The column ranges [x0, x1) of the multi-view crops of a camera wider than `hfov_ref` (None otherwise: the
    identity, also when the horizontal FOV is unknown): `views` crops of width round(W x frac(hfov_ref)), left-aligned,
    centred and right-aligned; the vertical FOV is not needed. A 256-px-wide 150-degree cylindrical frame gives (0, 205),
    (25, 230), (51, 256)."""
    if camera.hfov_deg is None or camera.hfov_deg <= hfov_ref:      # only the horizontal FOV decides the split
        return None
    if views != 3:
        raise ValueError("multiview: 3 views")
    W = int(camera.width)
    w = int(round(W * _frac_for_hfov(camera, hfov_ref)))
    c0 = (W - w) // 2
    return [(0, w), (c0, c0 + w), (W - w, W)]


def crop_columns(frame, cols):
    """A frame's columns [x0, x1): an HxWxC numpy frame or a (..., H, W) torch tensor."""
    x0, x1 = cols
    return frame[:, x0:x1] if isinstance(frame, np.ndarray) else frame[..., x0:x1]
