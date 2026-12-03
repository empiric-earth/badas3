"""BADAS-3.0: one video model for ego trajectory, ego pose, ego speed and collision risk.

    from badas3 import BADAS3Model, BADAS3VideoProcessor
    processor = BADAS3VideoProcessor.from_pretrained("empiricearth/badas-3.0")
    model = BADAS3Model.from_pretrained("empiricearth/badas-3.0").warmup("cuda")
    out = model(**processor(frames, return_tensors="pt").to("cuda"))
"""
from . import _cudnn

_cudnn.on_import()          # a system cuDNN on LD_LIBRARY_PATH: entry points re-run clean, imports warn (badas3/_cudnn.py)

try:
    from .configuration_badas3 import BADAS3Config
    from .modeling_badas3 import BADAS3Model, BADAS3Output, KWaySelector, integrate_forward, integrate_forward_stopping, integrate_backward
    from .modeling_badas31 import BADAS31Model
    from .processing_badas3 import BADAS3VideoProcessor
    from .assembly import TrajectoryAssembler, assemble_trajectory
    from .calibration import speed_factor_from_examples
    from .profile import SourceProfile
    from .smoothing import RiskSmoother
except ModuleNotFoundError as _e:
    # A bare interpreter (no torch, no transformers) can still run the stdlib-only entry points, such as
    # `python -m badas3.bench.fetch` in a benchmark's pinned scoring venv. The names raise when asked for.
    if (_e.name or "").split(".")[0] == "badas3":
        raise
    _MISSING = _e

    def __getattr__(name):
        if name in __all__:
            raise ImportError(f"badas3.{name} needs {_MISSING.name}, which is not installed") from _MISSING
        raise AttributeError(f"module 'badas3' has no attribute {name!r}")
else:
    try:  # registration so AutoConfig / AutoModel resolve the type when the package is installed
        from transformers import AutoConfig, AutoModel
        AutoConfig.register("badas3", BADAS3Config)
        AutoModel.register(BADAS3Config, BADAS3Model)
    except Exception:  # pragma: no cover
        pass

__version__ = "3.14.18"
# The public surface. Model: BADAS3Config, BADAS3Model, BADAS3Output, BADAS3VideoProcessor, KWaySelector (README.md);
# BADAS31Model, the streamed BADAS-3.1 (badas3.streaming31 its runtime, badas3.motionstream its long-horizon ego pose).
# A video source: SourceProfile (presentation + calibration factors) and speed_factor_from_examples, the fit of a speed
# factor from labelled speeds (docs/INFERENCE.md). Long trajectories: TrajectoryAssembler, assemble_trajectory. Risk:
# RiskSmoother. The unicycle integrators of the heads: integrate_forward, integrate_forward_stopping, integrate_backward.
# Entry points live in submodules: badas3.pipeline (run_video, run_stream), badas3.streaming, badas3.overlay,
# badas3.export, badas3.eval, badas3.training.
__all__ = ["BADAS3Config", "BADAS3Model", "BADAS31Model", "BADAS3Output", "BADAS3VideoProcessor", "KWaySelector", "SourceProfile",
           "speed_factor_from_examples", "TrajectoryAssembler", "assemble_trajectory", "RiskSmoother", "integrate_forward",
           "integrate_forward_stopping", "integrate_backward"]
