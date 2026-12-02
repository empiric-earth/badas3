"""Refuse to dump with a cuDNN other than the one gpu-venv.lock pins.

    python check_cudnn.py --lock gpu-venv.lock [--json out.json]

Run it with the GPU venv's python, in the environment the dump will run in. It reads the
`nvidia-cudnn-cu12==` pin from the lock, makes torch load cuDNN (one conv2d on the GPU), and
checks two things: `torch.backends.cudnn.version()` equals the pin (9.1.0.70 -> 90100), and
every libcudnn file mapped into this process lives under the venv's own nvidia/cudnn/lib.
A cuDNN found through LD_LIBRARY_PATH (the DLAMI /etc/profile.d/dlami.sh puts
/usr/local/cuda-*/lib there, which carries a newer cuDNN) fails the second check even when
the version happens to match. Exit 1 with a message naming the lock and the loaded path;
prints the measured value either way and writes it to --json, for the run's env.json.
"""
import argparse, json, os, re, sys
from pathlib import Path


def lock_pin(lock: Path) -> tuple[str, int]:
    m = re.search(r"^nvidia-cudnn-cu12==((\d+)\.(\d+)\.(\d+)(?:\.\d+)?)\s*$", lock.read_text(), re.M)
    if not m:
        sys.exit(f"FAIL: no nvidia-cudnn-cu12 pin in {lock}")
    a, b, c = map(int, m.groups()[1:])
    return m.group(1), a * 10000 + b * 100 + c


def mapped_cudnn() -> list[str]:
    seen = []
    for line in open("/proc/self/maps"):
        parts = line.split()
        if len(parts) >= 6 and "libcudnn" in parts[-1] and parts[-1] not in seen:
            seen.append(parts[-1])
    return seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    pin, want = lock_pin(Path(a.lock))

    import torch
    got = torch.backends.cudnn.version()
    torch.nn.functional.conv2d(torch.zeros(1, 3, 16, 16, device="cuda"), torch.zeros(4, 3, 3, 3, device="cuda"))
    paths = mapped_cudnn()
    own = Path(sys.prefix).resolve()
    outside = [p for p in paths if not Path(os.path.realpath(p)).is_relative_to(own)]
    rec = dict(cudnn=got, cudnn_lock=want, cudnn_lock_pin=pin, torch=torch.__version__,
               libcudnn_mapped=paths, ld_library_path=os.environ.get("LD_LIBRARY_PATH"),
               ld_preload=os.environ.get("LD_PRELOAD"))
    print(f"   cudnn {got} (lock {a.lock} pins {pin} = {want}); torch {torch.__version__}")
    print(f"   LD_LIBRARY_PATH={rec['ld_library_path']!r} LD_PRELOAD={rec['ld_preload']!r}")
    for p in paths:
        print(f"   libcudnn mapped: {p}")
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")
    problems = []
    if got != want:
        problems.append(f"torch reports cudnn {got}, the lock {a.lock} pins {pin} ({want})")
    if outside:
        problems.append(f"libcudnn is loaded from outside the venv ({own}): {', '.join(outside)}")
    if not paths:
        problems.append("no libcudnn mapped after a conv2d")
    if problems:
        print("FAIL: " + "; ".join(problems) + ". A login shell on the DLAMI puts a system cuDNN on "
              "LD_LIBRARY_PATH ahead of the venv's: launch with `bash --noprofile --norc -c` or unset it.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
