"""Bit-exactness of badas3.assembly against the exp005 reference stitcher.

Run: BADAS3_TEST_STITCHER_REF=/path/to/dir python -m pytest -q tests/test_assembly.py
The directory holds stitcher_reference.py and model.pt (the exp005 reference); without it the module skips.
"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
REF_DIR = os.environ.get("BADAS3_TEST_STITCHER_REF", "")
if not os.path.isfile(os.path.join(REF_DIR, "stitcher_reference.py")):
    pytest.skip("BADAS3_TEST_STITCHER_REF (a directory with stitcher_reference.py and model.pt) not set", allow_module_level=True)
sys.path.insert(0, REF_DIR)

import stitcher_reference as ref                                   # noqa: E402
from badas3.assembly import TrajectoryAssembler, assemble_trajectory, to_forward_right  # noqa: E402
from badas3.modeling_badas3 import Stitcher                          # noqa: E402

MODEL_PT = os.path.join(REF_DIR, "model.pt")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def stitchers():
    if not os.path.exists(MODEL_PT):
        pytest.skip(f"{MODEL_PT} not found")
    sd = torch.load(MODEL_PT, map_location="cpu", mmap=True, weights_only=False)["stitcher"]
    r = ref.Stitcher(); r.load_state_dict(sd, strict=True)
    p = Stitcher(1408, 256, 3, 4, 19); p.load_state_dict(sd, strict=True)
    return r.to(DEVICE).eval(), p.to(DEVICE).eval()


@pytest.fixture(scope="module")
def clip():
    g = np.random.default_rng(0)
    W = 24
    ak = (g.standard_normal((W, 2, 19)) * np.array([0.8, 0.05])[None, :, None]).astype(np.float32)
    v0 = g.uniform(0.0, 15.0, size=W).astype(np.float32)
    v0[5:8] = 0.2                                                       # exercise the standstill gate
    anchor_t = 1.9 + 0.5 * np.arange(W) + g.uniform(-0.05, 0.05, size=W)
    anchor_t = np.round(anchor_t, 3)
    tok = g.standard_normal((W, 128, 1408)).astype(np.float32)
    return ak, v0, anchor_t, tok


def test_assemble_matches_reference(stitchers, clip):
    r, p = stitchers
    ak, v0, anchor_t, tok = clip
    P_ref, psi_ref, t0_ref = ref.assemble_trajectory(r, ak, v0, anchor_t, tok, device=DEVICE)
    P, psi, t0 = assemble_trajectory(p, ak, v0, anchor_t, tok, device=DEVICE)
    assert t0 == t0_ref
    assert P.shape == P_ref.shape and psi.shape == psi_ref.shape
    assert np.abs(P - P_ref).max() < 1e-6
    assert np.abs(psi - psi_ref).max() < 1e-6
    assert np.abs(P).max() > 1.0                                        # not a trivial all-zero trajectory


def test_streaming_matches_batch(stitchers, clip):
    _, p = stitchers
    ak, v0, anchor_t, tok = clip
    P, psi, t0 = assemble_trajectory(p, ak, v0, anchor_t, tok, device=DEVICE)
    asm = TrajectoryAssembler(p, context=8, device=DEVICE)
    traj = None
    for s in range(len(anchor_t)):
        traj = asm.push(torch.from_numpy(tok[s]).to(DEVICE), torch.from_numpy(ak[s]), float(v0[s]), float(anchor_t[s]))
        assert traj.positions.shape[0] == traj.times.shape[0] == traj.heading.shape[0]
        assert 0 <= traj.provisional_from_index <= traj.positions.shape[0]
    assert len(asm) == len(anchor_t)
    assert traj.t0 == t0
    assert np.abs(traj.positions - P).max() < 1e-6
    assert np.abs(traj.heading - psi).max() < 1e-6
    assert abs(traj.times[-1] - anchor_t[-1]) <= 0.05 + 1e-9         # grid snaps anchors to the 0.1 s grid
    assert traj.provisional_from_index == P.shape[0] - 19


def test_streaming_prefix_is_stable(stitchers, clip):
    """Positions before provisional_from_index do not change on later pushes."""
    _, p = stitchers
    ak, v0, anchor_t, tok = clip
    asm = TrajectoryAssembler(p, context=8, device=DEVICE)
    prev = None
    for s in range(len(anchor_t)):
        cur = asm.push(tok[s], ak[s], v0[s], anchor_t[s])
        if prev is not None:
            k = prev.provisional_from_index
            assert np.abs(cur.positions[:k] - prev.positions[:k]).max() < 1e-9
        prev = cur
    asm.reset()
    assert len(asm) == 0


def test_to_forward_right():
    P = np.array([[1.0, 2.0], [3.0, -4.0]])
    Q = to_forward_right(P)
    assert np.array_equal(Q, [[1.0, -2.0], [3.0, 4.0]])
    assert P[0, 1] == 2.0                                               # input untouched


def test_assembler_accepts_bf16_stitcher():
    """A model loaded in bf16 must still assemble: the assembler runs a float32 copy of the stitcher."""
    import torch
    from badas3.modeling_badas3 import Stitcher
    from badas3.assembly import TrajectoryAssembler, assemble_trajectory
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = Stitcher(1408, 256, 3, 4).to(dev).to(torch.bfloat16)
    asm = TrajectoryAssembler(st, context=8, device=dev)
    assert next(asm.stitcher.parameters()).dtype == torch.float32
    assert next(st.parameters()).dtype == torch.bfloat16          # the model's own copy is untouched
    tok = torch.randn(128, 1408, device=dev, dtype=torch.bfloat16)
    ak = torch.randn(2, 19, device=dev, dtype=torch.bfloat16)
    for i in range(3):
        tr = asm.push(tok, ak, 8.0, 2.0 + 0.5 * i)
    assert tr.positions.shape[1] == 2 and len(tr.positions) > 19
    P, psi, t0 = assemble_trajectory(st, ak.float().cpu().numpy()[None].repeat(3, 0), [8.0] * 3, [2.0, 2.5, 3.0], tok.float()[None].repeat(3, 1, 1), device=dev)
    assert P.shape[1] == 2
