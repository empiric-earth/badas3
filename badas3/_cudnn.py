"""A system cuDNN on LD_LIBRARY_PATH (common on cloud images: /usr/local/cuda-*/lib64) shadows the one the torch
wheel installs: the first convolution then fails with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED or _VERSION_MISMATCH,
because cuDNN 9 dlopens its sublibraries by soname and the loader finds the system copies first. Two cures:

- `import badas3` in your own process (a script, a notebook, `trust_remote_code`) preloads the wheel's own cuDNN
  sublibraries with RTLD_GLOBAL, in dependency order (`preload_bundled_cudnn`); cuDNN's later dlopen by soname then
  reuses them. This works after `import torch` too, as long as no convolution has run yet; it warns once only when the
  preload is impossible. modeling_badas3.py carries a self-contained copy for the Hub's remote-code path;
- the command-line entry points (`python -m badas3.eval`, `badas3.overlay`, `badas3.training`) re-execute themselves
  once without the offending directories (`reexec_without_foreign_cudnn`), and `reproduce` and the tasks launch every
  subprocess with `clean_env()`, so their children never see the system cuDNN at all.

A directory is offending when it holds a libcudnn* and is not the cuDNN the installed `nvidia-cudnn-*` wheel ships;
nothing is dropped or preloaded when no such wheel is installed (a torch built against a system cuDNN needs it). No
torch import.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

FLAG = "BADAS3_CUDNN_CLEAN"          # set in the re-executed process, so it never loops
# cuDNN 9's sublibraries, each after the ones it links against; the front-end libcudnn last
PRELOAD_ORDER = ("libcudnn_graph", "libcudnn_engines_precompiled", "libcudnn_engines_runtime_compiled",
                 "libcudnn_heuristic", "libcudnn_ops", "libcudnn_cnn", "libcudnn_adv", "libcudnn")
_preloaded: List[str] = []           # the files preload_bundled_cudnn loaded in this process


def bundled_cudnn_dir() -> Optional[Path]:
    """The lib/ of the nvidia-cudnn wheel torch loads, or None."""
    try:
        spec = importlib.util.find_spec("nvidia.cudnn")
    except (ImportError, ValueError):
        return None
    for loc in (spec.submodule_search_locations or []) if spec else []:
        d = Path(loc) / "lib"
        if any(d.glob("libcudnn*.so*")):
            return d.resolve()
    return None


def foreign_cudnn_dirs(ld_library_path: Optional[str] = None, for_other_python: bool = False) -> List[str]:
    """LD_LIBRARY_PATH entries holding a libcudnn* other than this interpreter's wheel. For this interpreter, none when
    it has no cuDNN wheel; for another interpreter (`for_other_python`, the pinned venvs reproduce launches, which all
    carry the wheel), every such entry."""
    ld = os.environ.get("LD_LIBRARY_PATH", "") if ld_library_path is None else ld_library_path
    own = bundled_cudnn_dir()
    if own is None and not for_other_python:
        return []
    out = []
    for entry in ld.split(os.pathsep):
        d = Path(entry) if entry else None
        if d is not None and d.is_dir() and (own is None or d.resolve() != own) and any(d.glob("libcudnn*.so*")):
            out.append(entry)
    return out


def clean_env(env: Optional[Dict[str, str]] = None, for_other_python: bool = False) -> Dict[str, str]:
    """`env` (default os.environ) without the LD_LIBRARY_PATH entries that carry a foreign cuDNN."""
    env = dict(os.environ if env is None else env)
    bad = set(foreign_cudnn_dirs(env.get("LD_LIBRARY_PATH", ""), for_other_python))
    if bad:
        keep = [e for e in env["LD_LIBRARY_PATH"].split(os.pathsep) if e and e not in bad]
        if keep:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(keep)
        else:
            env.pop("LD_LIBRARY_PATH")
    return env


def reexec_without_foreign_cudnn() -> None:
    """At the top of a command-line entry point, before torch loads: run the same command again in a clean
    LD_LIBRARY_PATH when it carries a foreign cuDNN."""
    bad = foreign_cudnn_dirs()
    if not bad or os.environ.get(FLAG):
        return
    print(f"[badas3] dropping {', '.join(bad)} from LD_LIBRARY_PATH: a system cuDNN there shadows torch's own",
          file=sys.stderr, flush=True)
    env = {**clean_env(), FLAG: "1"}
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)


def preload_bundled_cudnn(own: Optional[Path] = None) -> bool:
    """dlopen the wheel's cuDNN sublibraries (PRELOAD_ORDER) with RTLD_GLOBAL so cuDNN's own dlopen by soname reuses
    them instead of the system copies LD_LIBRARY_PATH points at. True when every library present in the wheel loaded
    (idempotent); False when there is no wheel or one failed to load."""
    own = own if own is not None else bundled_cudnn_dir()
    if own is None:
        return False
    if _preloaded:
        return True
    loaded = []
    for name in PRELOAD_ORDER:
        for f in sorted(own.glob(f"{name}.so*"))[:1]:
            try:
                ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                return False
            loaded.append(str(f))
    if not loaded:
        return False
    _preloaded.extend(loaded)
    return True


def on_import() -> None:
    """`import badas3`: an entry point (`python -m badas3...`) re-executes itself clean before torch loads; any other
    process preloads the wheel's cuDNN, and is warned only when that fails."""
    argv = getattr(sys, "orig_argv", [])
    if len(argv) > 2 and argv[1] == "-m" and argv[2].split(".")[0] == "badas3":
        reexec_without_foreign_cudnn()
    elif foreign_cudnn_dirs() and not preload_bundled_cudnn():
        warn_if_foreign_cudnn()


def warn_if_foreign_cudnn() -> None:
    bad = foreign_cudnn_dirs()
    if bad and not os.environ.get(FLAG):
        warnings.warn(f"LD_LIBRARY_PATH carries a system cuDNN ({', '.join(bad)}) that shadows torch's own and "
                      "preloading the wheel's cuDNN failed; GPU convolutions fail with CUDNN_STATUS_SUBLIBRARY_*. "
                      "Start Python without it, e.g. `env -u LD_LIBRARY_PATH python ...`", RuntimeWarning, stacklevel=3)
