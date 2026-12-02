"""Export smoke test: ExportWrapper forward + ONNX export of a reduced (2-layer) backbone with random weights.

Runs on GPU 2 (CUDA_VISIBLE_DEVICES=2 is set before torch is imported). The 4 GB checkpoint is
never loaded; the TensorRT build is not exercised here (it is the manual scripts/build_engine.py CLI).

    CUDA_VISIBLE_DEVICES=2 python -m pytest tests/test_export_smoke.py -v
"""
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _stub_missing_siblings():
    """badas3/__init__.py imports processing, assembly, calibration and smoothing. While those are
    still being written by another agent, register empty stand-ins so the package imports."""
    stubs = {"processing_badas3": ["BADAS3VideoProcessor"], "assembly": ["TrajectoryAssembler", "assemble_trajectory"],
             "calibration": ["speed_factor_from_examples"], "smoothing": ["RiskSmoother"]}
    for mod, names in stubs.items():
        if os.path.exists(os.path.join(ROOT, "badas3", f"{mod}.py")):
            continue
        m = types.ModuleType(f"badas3.{mod}")
        for n in names:
            setattr(m, n, type(n, (), {}))
        sys.modules[f"badas3.{mod}"] = m


_stub_missing_siblings()
from badas3.configuration_badas3 import BADAS3Config          # noqa: E402
from badas3.modeling_badas3 import BADAS3Model   # noqa: E402
from badas3.export import (ONNX_OUTPUTS, ExportWrapper, export_onnx,   # noqa: E402
                           patch_vjepa2_rope_for_onnx)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def small_config() -> BADAS3Config:
    cfg = BADAS3Config()
    cfg.backbone = dict(cfg.backbone, num_hidden_layers=2)
    return cfg


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return BADAS3Model(small_config()).cuda().eval()


def test_rope_patch_is_exact():
    import transformers.models.vjepa2.modeling_vjepa2 as vj
    import importlib
    importlib.reload(vj)                                   # the stock function
    original = vj.rotate_queries_or_keys
    assert patch_vjepa2_rope_for_onnx()
    patched = vj.rotate_queries_or_keys
    assert patched is not original
    x = torch.randn(1, 22, 2048, 20)
    pos = torch.arange(2048) // 256
    torch.testing.assert_close(patched(x, pos), original(x, pos), rtol=0, atol=1e-6)


def test_wrapper_shapes_match_model(model):
    cfg = model.config
    x = torch.randn(1, 3, cfg.num_frames, cfg.image_size, cfg.image_size, device="cuda")
    with torch.inference_mode():
        outs = ExportWrapper(model)(x)
        ref = model(x)
    assert len(outs) == len(ONNX_OUTPUTS) == 8
    shapes = [tuple(o.shape) for o in outs]
    assert shapes == [(1, 6), (1, 6, 64, 2), (1,), (1,), (1, 19), (1, 19), (1, 128, 1408), (1, 6)]
    torch.testing.assert_close(outs[0], ref.trajectory_logits)
    torch.testing.assert_close(outs[1], ref.trajectory_controls)
    torch.testing.assert_close(outs[2], ref.risk_logit)
    torch.testing.assert_close(outs[3], ref.speed_head_mps)
    torch.testing.assert_close(outs[4], ref.pose_controls[:, 0])
    torch.testing.assert_close(outs[5], ref.pose_controls[:, 1])
    torch.testing.assert_close(outs[6], ref.pooled_tokens)
    assert (outs[3] >= 0).all()


def test_onnx_export_parses(model, tmp_path):
    onnx = pytest.importorskip("onnx")   # the [export] extra
    path = export_onnx(model, str(tmp_path / "badas3_small.onnx"))
    assert os.path.exists(path)
    g = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(path)
    assert [i.name for i in g.graph.input] == ["video"]
    assert [o.name for o in g.graph.output] == ONNX_OUTPUTS
    dims = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    assert dims(g.graph.input[0]) == [1, 3, 16, 256, 256]
    out_dims = {o.name: dims(o) for o in g.graph.output}
    assert out_dims["trajectory_controls"] == [1, 6, 64, 2]
    assert out_dims["pooled_tokens"] == [1, 128, 1408]
    assert len(g.graph.node) > 100


def test_onnxruntime_agrees_if_available(model, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    path = export_onnx(model, str(tmp_path / "badas3_small.onnx"))
    cfg = model.config
    x = torch.randn(1, 3, cfg.num_frames, cfg.image_size, cfg.image_size, device="cuda")
    with torch.inference_mode():
        ref = [o.float().cpu().numpy() for o in ExportWrapper(model)(x)]
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = sess.run(ONNX_OUTPUTS, {"video": x.cpu().numpy()})
    for name, r, q in zip(ONNX_OUTPUTS, ref, got):
        assert abs(r - q).max() < 2e-2, name


def test_encoder_layer_split_follows_the_module_path():
    """The engine keeps the heads in fp32: everything not under /encoder is pinned."""
    from badas3.export import encoder_layer
    assert encoder_layer("/encoder/model/encoder/layer.3/attention/MatMul")
    for name in ("/selector/Add_1", "/risk_head/Gemm", "/trajectory_head/Gemm", "/pose_head/Gemm", "/speed_head/Gemm", "/pool/ReduceMean", "Constant_7753", "/Cast_2"):
        assert not encoder_layer(name), name
