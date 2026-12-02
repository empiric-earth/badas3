"""Dedicated CUDA streams.

`torch.cuda.Stream()` hands out streams from a fixed pool (32 per device and priority) in turn, so a long-lived process
with several sessions (or a wide camera's three frame rings) gets the same stream twice. A graph records the cuBLAS
workspace of its capture stream, and two graphs recorded on one pooled stream share it even when they replay
concurrently. `new_stream` creates a stream of its own (cudaStreamCreateWithFlags, non-blocking like torch's pool);
where that is not possible it falls back to the pool.

A stream is never destroyed. When the returned object dies its handle goes to a free list and the next `new_stream` on
that device reuses it (after a device synchronisation, so the previous owner's work, graph replays included, has
finished before a new owner records or replays on it). Destroying it instead (3.13.1-rc1) broke teardown in a reference
cycle: the cyclic collector may finalise the stream before the pinned buffers and stream-recorded blocks used on it,
and freeing those records CUDA events on the stream (torch's host and device allocators), on a destroyed handle: a
segfault. The finaliser makes no CUDA call (it may run during a graph capture on another stream).
"""
from __future__ import annotations

import contextlib
import ctypes
import gc
import weakref
from typing import Dict, List, Optional

import torch

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False
NON_BLOCKING = 0x01                # cudaStreamNonBlocking


def _cudart() -> Optional[ctypes.CDLL]:
    """The CUDA runtime torch has loaded (the same library: its streams are torch's)."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    torch.cuda.init()
    try:
        with open("/proc/self/maps") as f:
            paths = sorted({line.split()[-1] for line in f if "libcudart.so" in line and line.split()[-1].startswith("/")})
        if paths:
            lib = ctypes.CDLL(paths[0])
            lib.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
            _LIB = lib
    except Exception:                                   # no /proc, no runtime found: the pool
        _LIB = None
    return _LIB


_FREE: Dict[int, List[int]] = {}   # device index -> stream handles whose objects have died (never destroyed)


def _release(index: int, handle: int) -> None:
    _FREE.setdefault(index, []).append(handle)


def new_stream(device) -> torch.cuda.Stream:
    """A CUDA stream of its own on `device` (non-blocking), or a pooled torch.cuda.Stream when one cannot be created.
    Not to be called while a CUDA graph is being captured (a reused handle synchronises the device)."""
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    lib = _cudart()
    if lib is not None:
        free = _FREE.get(index)
        if free:
            torch.cuda.synchronize(index)                   # the handle's previous owner has finished
            h = free.pop()
        else:
            hp = ctypes.c_void_p()
            with torch.cuda.device(index):
                err = lib.cudaStreamCreateWithFlags(ctypes.byref(hp), NON_BLOCKING)
            h = hp.value if err == 0 else None
        if h:
            s = torch.cuda.ExternalStream(h, device=torch.device("cuda", index))
            weakref.finalize(s, _release, index, h)
            return s
    return torch.cuda.Stream(device)


@contextlib.contextmanager
def graph_capture(graph: "torch.cuda.CUDAGraph", **kwargs):
    """`torch.cuda.graph(graph, **kwargs)` with Python's cyclic garbage collector off until the capture has ended.

    A collection during a capture can free unrelated dead objects (an earlier session's streamer, frame ring or pinned
    buffers) whose teardown makes CUDA calls; in torch's default ("global") capture mode that invalidates the capture
    (cudaErrorStreamCaptureInvalidated, or the caching allocator's "Invalid stream capture status" assert), present
    in 3.13.0. torch.cuda.graph already collects right before it begins capturing, so nothing collectable waits. The
    collector's previous state is restored however the capture ends.

    The capture runs in CUDA's "thread_local" capture mode (unless `capture_error_mode` is given): another thread's
    CUDA work during the capture (a host synchronisation, `.item()`, a blocking copy) no longer invalidates it; in the
    default "global" mode it did ("operation not permitted when stream is capturing"). The capturing thread's own rules
    are unchanged, and so are the recorded kernels."""
    kwargs.setdefault("capture_error_mode", "thread_local")
    was = gc.isenabled()
    gc.disable()
    try:
        with torch.cuda.graph(graph, **kwargs):
            yield
    finally:
        if was:
            gc.enable()


__all__ = ["new_stream", "graph_capture"]
