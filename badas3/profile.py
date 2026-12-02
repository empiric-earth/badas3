"""The source profile: everything BADAS-3 needs to know about one video source, resolved once, saved, and reused.

A source is a camera in a mounting: a benchmark set, a private fleet, one user's dashcam. Its profile holds

  camera        what was known about the camera and where it came from (badas3.presentation.camera): focal lengths and
                image size, a horizontal field of view, or nothing;
  presentation  the preprocessing resolved from it (badas3.presentation.resolve): {"rule", "sx", "sy", "target"}, rule
                in-envelope | lens-matched | wider | generic, or "squash" (no presentation: the frame straight to the
                square, the benchmark default without --lens-match);
  calibration   the factors, one per calibrated output (badas3.calibration): "speed", "track", "track:chain",
                "track:stitcher" -> a fit {rule, rule_version, k, k_hat, se, n, gate_closed, pairs, windows}, or a factor
                given as a number, {rule: "fixed", k} (`SourceProfile.fixed`);
  model         {"id", "revision"} the factors were fitted with, and `created` (UTC date).

    profile = SourceProfile.from_camera("my-dashcam", hfov_deg=70, width=1920, height=1080)   # or .for_set("waymo")
    profile.save("my-dashcam.profile.json"); profile = SourceProfile.load("my-dashcam.profile.json")
    frame = profile.present(frame)          # before the square resize
    k = profile.k("speed")                  # None when not calibrated
    profile = SourceProfile.fixed(1.08)     # no fit: a known speed factor (the CLIs' --speed-factor 1.08)

Fitted by `python -m badas3.eval profile fit`; applied by `python -m badas3 run --profile`, `badas3.pipeline.run_video(
profile=)`, `BADAS3VideoProcessor(..., profile=)` and `python -m badas3.eval prepare / run / predict --profile`. The file is JSON
(schema `badas3.source_profile/1`, sorted keys), validated on load. docs/INFERENCE.md, "The source profile".
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from . import presentation as P
from .calibration import RULE

SCHEMA = "badas3.source_profile/1"
OUTPUTS = ("speed", "track", "track:chain", "track:stitcher")
PRESENTATION_RULES = ("squash", "in-envelope", "lens-matched", "wider", "generic")


@dataclass
class SourceProfile:
    name: str = ""
    camera: dict = field(default_factory=lambda: {"source": "none"})
    presentation: dict = field(default_factory=lambda: {"rule": "squash"})
    calibration: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)
    created: str = ""

    # ------------------------------------------------------------------ construction
    @classmethod
    def for_set(cls, set_name: str, target: Optional[float] = P.TRAIN_NEXAR) -> "SourceProfile":
        """The built-in profile of a benchmark set: its camera constants (lens_match.json) presented at `target`.
        `target` None: no presentation (squash), whatever the set."""
        if target is None:
            return cls(name=set_name)
        cams = P.cameras()
        if set_name not in cams:
            raise KeyError(f"no camera constants for '{set_name}' in {P.DATA.name} (have: {', '.join(sorted(cams))}); "
                           "lens matching needs the camera's calibration")
        c = cams[set_name]
        cam = {"fx_over_w": c["fx_over_w"], "fy_over_h": c["fy_over_h"], "width": c["w"], "height": c["h"],
               "source": f"{set_name}:{c['camera']}"}
        return cls(name=set_name, camera=cam, presentation=P.resolve(cam, float(target)))

    @classmethod
    def from_camera(cls, name: str = "", target: float = P.TRAIN_NEXAR, **camera) -> "SourceProfile":
        """A profile from what is known about the camera (badas3.presentation.camera keywords: fx, fy, width, height,
        hfov_deg, source). Without a focal length or field of view: the generic presentation."""
        cam = P.camera(**camera)
        return cls(name=name, camera=cam, presentation=P.resolve(cam, target))

    @classmethod
    def fixed(cls, k: float, name: str = "", outputs=("speed",)) -> "SourceProfile":
        """A profile that holds a known factor instead of a fit: `k` for each of `outputs`, recorded as
        {rule: "fixed", k}; no presentation. The one way to run with a fixed factor (the CLIs' --speed-factor)."""
        return cls(name=name).with_fixed(k, outputs)

    def with_fixed(self, k: float, outputs=("speed",)) -> "SourceProfile":
        """This profile with the factor of each of `outputs` set to the known number `k` ({rule: "fixed", k})."""
        for o in outputs:
            self.calibration[o] = {"rule": "fixed", "k": float(k)}
        validate(self.to_dict())
        return self

    # ------------------------------------------------------------------ use
    def presenter(self) -> Optional[P.Presentation]:
        """The presentation to apply to each native frame before the square resize; None when it changes nothing."""
        p = self.presentation
        if p["rule"] == "squash":
            return None
        pres = P.Presentation(p["sx"], p["sy"], p["target"], self.camera.get("source", ""))
        return None if pres.identity else pres

    def present(self, frame):
        return P.present(frame, self.presenter())

    def k(self, output: str = "speed") -> Optional[float]:
        """The factor of a calibrated output, None when the profile holds none for it."""
        c = self.calibration.get(output)
        return None if c is None else float(c["k"])

    # ------------------------------------------------------------------ file
    def to_dict(self) -> dict:
        return {"schema": SCHEMA, **asdict(self)}

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(validate(self.to_dict()), indent=1, sort_keys=True) + "\n")
        return path

    @classmethod
    def from_dict(cls, d: dict) -> "SourceProfile":
        d = validate(d)
        return cls(**{k: d[k] for k in ("name", "camera", "presentation", "calibration", "model", "created") if k in d})

    @classmethod
    def load(cls, path, model_revision: Optional[str] = None, strict: bool = False) -> "SourceProfile":
        """Read and validate a saved profile. `model_revision`: the revision about to run; when the profile's factors
        were fitted with another one, a warning (strict: ValueError)."""
        prof = cls.from_dict(json.loads(Path(path).read_text()))
        fitted = prof.model.get("revision")
        if prof.calibration and model_revision and fitted and fitted != model_revision:
            msg = (f"{path}: the calibration was fitted with model revision {fitted}, this run uses {model_revision}; "
                   "refit the profile for this revision")
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=2)
        return prof


def validate(d: dict) -> dict:
    """The profile dictionary, or ValueError naming what is wrong with it."""
    def bad(msg):
        raise ValueError(f"not a valid source profile: {msg}")
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        bad(f"schema is {d.get('schema') if isinstance(d, dict) else type(d).__name__!r}, expected {SCHEMA!r}")
    unknown = set(d) - {"schema", "name", "camera", "presentation", "calibration", "model", "created"}
    if unknown:
        bad(f"unknown keys {sorted(unknown)}")
    p = d.get("presentation")
    if not isinstance(p, dict) or p.get("rule") not in PRESENTATION_RULES:
        bad(f"presentation.rule must be one of {PRESENTATION_RULES}")
    if p["rule"] != "squash" and not all(isinstance(p.get(k), (int, float)) and p[k] > 0 for k in ("sx", "sy")):
        bad("presentation needs positive sx and sy")
    if not isinstance(d.get("camera", {}), dict) or not isinstance(d.get("model", {}), dict):
        bad("camera and model must be objects")
    for out, c in (d.get("calibration") or {}).items():
        if out not in OUTPUTS:
            bad(f"calibration output {out!r} is not one of {OUTPUTS}")
        if not isinstance(c, dict) or c.get("rule") not in (RULE, "fixed"):
            bad(f"calibration.{out}.rule must be {RULE!r} or 'fixed'")
        k = c.get("k")
        if not isinstance(k, (int, float)) or isinstance(k, bool) or not 0.0 < k < float("inf"):
            bad(f"calibration.{out}.k must be a positive finite number, got {k!r}")
    return d


__all__ = ["SourceProfile", "validate", "SCHEMA", "OUTPUTS"]
