"""Managed environments: `python -m badas3.eval env build {main,kway,scorer,gpu,gcloud,all}`.

The reproduce chain runs in up to five pinned environments; this builds them from the release's own pins into one
directory (default ~/.cache/badas3/envs, or $BADAS3_ENVS, or --dir) and `reproduce` picks the right one per arm and level
(--python, --bench-python, --ffmpeg and RECUT_GCLOUD still override). Nothing here is a new pin:

    main    a venv of the current interpreter with this checkout installed: pip install -e ".[eval,video]" (the risk
            rerun and every rescore; its imageio-ffmpeg carries the pinned static ffmpeg 7.0.2)
    kway    CPython 3.10.12 (python-build-standalone 20230726, harness/env/python.json "kway") +
            benchmarks/future_trajectory/harness/env/kway-venv.lock, then the cuDNN wheel the docs force-reinstall
            (trajectory, ego_pose_2s, ego_pose_full_video, ego_speed_v0, kitti_full reruns)
    scorer  the same CPython + benchmarks/ncap/harness/env/crashbench-venv.lock (--bench-python of ncap and dca)
    gpu     benchmarks/ncap/redump/env/install_gpu_venv.sh with that CPython first on PATH (ncap and dca reruns)
    gcloud  the Google Cloud SDK 588.0.0 archive of harness/env/python.json "cloudsdk" (the Waymo fetch)

Every download is checked against its sha256 before it is unpacked. An environment is rebuilt only when its marker
(<dir>/<name>/.badas3_env.json, the sha256 of what it was built from) no longer matches.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, Optional

CHECKOUT = Path(__file__).resolve().parents[2]
TRAJ_ENV = CHECKOUT / "benchmarks" / "future_trajectory" / "harness" / "env"
KWAY_LOCK = TRAJ_ENV / "kway-venv.lock"
SCORER_LOCK = CHECKOUT / "benchmarks" / "ncap" / "harness" / "env" / "crashbench-venv.lock"
GPU_SCRIPT = CHECKOUT / "benchmarks" / "ncap" / "redump" / "env" / "install_gpu_venv.sh"
GPU_LOCK = GPU_SCRIPT.with_name("gpu-venv.lock")
CUDNN = "nvidia-cudnn-cu12==9.10.2.21"           # the force-reinstall of docs/EVALUATION.md, K-way environment
ENVS = ("main", "kway", "scorer", "gpu", "gcloud")
MARKER = ".badas3_env.json"


def envs_dir(d: Optional[Path] = None) -> Path:
    return Path(d or os.environ.get("BADAS3_ENVS") or Path.home() / ".cache" / "badas3" / "envs").expanduser().absolute()


def _pins() -> Dict[str, dict]:
    f = TRAJ_ENV / "python.json"
    if not f.is_file():
        raise SystemExit(f"env build needs a checkout of the repository (no {f})")
    return json.loads(f.read_text())["interpreters"]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _download(url: str, sha: str, dest: Path) -> Path:
    """`url` into `dest` once, checked against `sha` (a download that does not match is deleted, never used)."""
    if dest.is_file() and _sha256(dest) == sha:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"== download {url}", flush=True)
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = _sha256(part)
    if got != sha:
        part.unlink()
        raise SystemExit(f"{url}: sha256 {got}, the pin says {sha}; not used")
    part.rename(dest)
    return dest


def _unpack(archive: Path, into: Path) -> None:
    tmp = into.with_name(into.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(archive) as t:
        t.extractall(tmp, filter="tar") if hasattr(tarfile, "data_filter") else t.extractall(tmp)
    shutil.rmtree(into, ignore_errors=True)
    tmp.rename(into)


def python310(d: Path) -> Path:
    """The pinned CPython 3.10.12 (harness/env/python.json "kway"), unpacked once under <dir>/cpython-3.10.12."""
    pin = _pins()["kway"]
    root = d / f"cpython-{pin['version']}"
    exe = root / "python" / "bin" / "python3.10"
    if not exe.is_file():
        _unpack(_download(pin["url"], pin["sha256"], d / "_downloads" / pin["asset"]), root)
    return exe


def _run(*argv, env=None) -> None:
    print("   " + " ".join(map(str, argv)), flush=True)
    subprocess.run([str(a) for a in argv], check=True, env=env)


def _key(name: str) -> str:
    """What an environment is built from: its lock files and pins (the checkout's own code for main)."""
    files = {"main": [CHECKOUT / "pyproject.toml"], "kway": [KWAY_LOCK, TRAJ_ENV / "python.json"],
             "scorer": [SCORER_LOCK, TRAJ_ENV / "python.json"], "gpu": [GPU_SCRIPT, GPU_LOCK, TRAJ_ENV / "python.json"],
             "gcloud": [TRAJ_ENV / "python.json"]}[name]
    extra = sys.executable + str(CHECKOUT) if name == "main" else CUDNN if name == "kway" else ""
    return hashlib.sha256("".join(_sha256(f) for f in files).encode() + extra.encode()).hexdigest()


def is_built(name: str, d: Optional[Path] = None) -> bool:
    m = envs_dir(d) / name / MARKER
    try:
        return json.loads(m.read_text()).get("key") == _key(name)
    except (OSError, ValueError):
        return False


def build(name: str, d: Optional[Path] = None) -> Path:
    d = envs_dir(d)
    target = d / name
    if is_built(name, d):
        print(f"== {name}: up to date ({target})", flush=True)
        return target
    print(f"== {name} -> {target}", flush=True)
    shutil.rmtree(target, ignore_errors=True)
    if name == "gcloud":
        pin = _pins()["cloudsdk"]
        _unpack(_download(pin["url"], pin["sha256"], d / "_downloads" / pin["asset"]), target)
    elif name == "gpu":
        py = python310(d)
        env = {**os.environ, "PATH": f"{py.parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        _run("bash", GPU_SCRIPT, target, env=env)
    else:
        base = sys.executable if name == "main" else python310(d)
        _run(base, "-m", "venv", target)
        pip = target / "bin" / "pip"
        if name == "main":
            _run(pip, "install", "-e", f"{CHECKOUT}[eval,video]")
        elif name == "kway":
            _run(pip, "install", "--only-binary", ":all:", "-r", KWAY_LOCK)
            _run(pip, "install", "--only-binary", ":all:", "--no-deps", "--force-reinstall", CUDNN)
        elif name == "scorer":
            _run(pip, "install", "-r", SCORER_LOCK)
    if name in ("main", "kway", "gpu"):
        verify_cudnn(target)
    (target / MARKER).write_text(json.dumps({"name": name, "key": _key(name)}) + "\n")
    return target


CUDNN_CHECK = """
import os, sys, torch
v = torch.backends.cudnn.version()
gpu = torch.cuda.is_available()
if gpu:   # the first convolution loads the cuDNN sub-libraries, where a foreign one fails
    torch.nn.functional.conv2d(torch.zeros(1, 3, 16, 16, device="cuda"), torch.zeros(4, 3, 3, 3, device="cuda"))
maps = sorted({l.split()[-1] for l in open("/proc/self/maps") if "libcudnn" in l})
own = os.path.realpath(sys.prefix)
bad = [m for m in maps if not os.path.realpath(m).startswith(own + os.sep)]
print(f"   cuDNN {v}, {len(maps)} libcudnn mapped, all from this env" if not bad else f"   cuDNN {v} from outside the env: {bad}")
print("   (no GPU visible: the sub-libraries load at the first convolution, checked by the runs)" if not gpu else "")
sys.exit(1 if bad else 0)
"""


def verify_cudnn(target: Path) -> None:
    """The cuDNN torch maps in a built env is the env's own wheel, with the environment reproduce gives its steps
    (a system cuDNN dropped from LD_LIBRARY_PATH): one convolution when a GPU is visible (the check of
    benchmarks/ncap/redump/env/check_cudnn.py)."""
    from .._cudnn import clean_env
    r = subprocess.run([str(target / "bin" / "python"), "-c", CUDNN_CHECK], env=clean_env(for_other_python=True))
    if r.returncode:
        raise SystemExit(f"{target}: torch does not load the cuDNN of its own environment (see above)")


def python_for(name: str, d: Optional[Path] = None) -> Optional[str]:
    """The interpreter of a built environment, or None."""
    p = envs_dir(d) / name / "bin" / "python"
    return str(p) if is_built(name, d) and p.is_file() else None


def gcloud(d: Optional[Path] = None) -> Optional[str]:
    p = envs_dir(d) / "gcloud" / "google-cloud-sdk" / "bin" / "gcloud"
    return str(p) if is_built("gcloud", d) and p.is_file() else None


def ffmpeg(d: Optional[Path] = None) -> Optional[str]:
    """The pinned static ffmpeg that imageio-ffmpeg bundles, from the main environment."""
    py = python_for("main", d)
    if py is None:
        return None
    r = subprocess.run([py, "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
                       capture_output=True, text=True)
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def cmd_env(a) -> None:
    d = envs_dir(a.dir)
    if a.action == "list":
        for n in ENVS:
            print(f"{n:<7} {'built' if is_built(n, d) else 'not built':<10} {d / n}")
        return
    unknown = sorted(set(a.names) - {*ENVS, "all"})
    if unknown:
        raise SystemExit(f"env: unknown {', '.join(unknown)}; environments: {', '.join(ENVS)} or all")
    names = [n for x in a.names for n in (ENVS if x == "all" else [x])]
    for n in names:
        build(n, d)
    print(f"\n== built in {d}: {', '.join(names)}; `reproduce` picks them up (BADAS3_ENVS={d} if not the default)")


def add_commands(sub) -> None:
    e = sub.add_parser("env", help="build the pinned environments reproduce runs in (main, kway, scorer, gpu, gcloud)")
    e.add_argument("action", choices=["build", "list"])
    e.add_argument("names", nargs="*", default=["all"], metavar="NAME", help=f"{', '.join(ENVS)} or all (default)")
    e.add_argument("--dir", type=Path, help="where (default $BADAS3_ENVS or ~/.cache/badas3/envs)")
    e.set_defaults(fn=cmd_env)
