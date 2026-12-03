"""badas3.hazard: the risk-head map, its mapping to pixels, the segmentation choice and the drawing (CPU, no weights)."""
import numpy as np
import pytest
import torch

from badas3.configuration_badas3 import BADAS3Config
from badas3.modeling_badas3 import BADAS3Model
from badas3 import hazard as H


@pytest.fixture(scope="module")
def model():
    cfg = BADAS3Config()
    cfg.backbone = dict(cfg.backbone, num_hidden_layers=1)
    torch.manual_seed(0)
    return BADAS3Model(cfg).eval()


@pytest.fixture(scope="module")
def tokens():
    torch.manual_seed(1)
    return torch.randn(2, 2048, 1408)


@pytest.mark.parametrize("method", H.METHODS)
def test_maps_are_normalised_16x16_and_carry_the_risk(model, tokens, method):
    maps = H.hazard_map(model, tokens=tokens, method=method)
    assert len(maps) == 2
    with torch.no_grad():
        risk = torch.sigmoid(model.risk_head(tokens)).numpy()
    for m, r in zip(maps, risk):
        assert m.cells.shape == (16, 16) and m.all_steps.shape == (8, 16, 16)
        assert abs(float(m.cells.sum()) - 1.0) < 1e-5 and (m.cells >= 0).all()
        assert abs(float(m.all_steps.sum()) - 1.0) < 1e-5
        assert abs(m.risk - float(r)) < 1e-5 and m.method == method


def test_runs_inside_inference_mode(model, tokens):
    """Callers usually hold torch.inference_mode(); the gradient through the risk head must still work."""
    with torch.inference_mode():
        t = tokens.clone()
        m = H.hazard_map(model, tokens=t)[0]
    assert np.isfinite(m.cells).all() and m.cells.sum() > 0


def test_unknown_method_and_wrong_tokens_raise(model, tokens):
    with pytest.raises(ValueError):
        H.hazard_map(model, tokens=tokens, method="gradcam")
    with pytest.raises(ValueError):
        H.hazard_map(model, tokens=tokens[:, :1024])


def _onehot(r, c, risk=0.9):
    cells = np.zeros((16, 16), np.float32); cells[r, c] = 1.0
    return H.HazardMap(risk=risk, cells=cells, method="attention_x_gradient")


def test_to_frame_puts_a_cell_on_its_rectangle_of_the_frame():
    hm = _onehot(12, 3)
    m = hm.to_frame(720, 1280)
    y, x = np.unravel_index(int(np.argmax(m)), m.shape)
    assert 12 * 45 <= y < 13 * 45 and 3 * 80 <= x < 4 * 80
    assert hm.peak() == (12, 3)


class _Pres:      # a presentation canvas: twice the frame's width (black bars left and right), same height
    sx, sy = 2.0, 1.0


def test_mapping_follows_the_presentation_canvas():
    hm = _onehot(8, 8)                            # the canvas centre
    m = hm.to_frame(100, 200, profile=_Pres())
    y, x = np.unravel_index(int(np.argmax(m)), m.shape)
    assert abs(x - 100) <= 13 and abs(y - 53) <= 7
    edge = _onehot(8, 0)                          # the canvas's left column lies on the black bar, outside the frame
    assert edge.to_frame(100, 200, profile=_Pres()).max() == 0.0
    full = np.ones((100, 200), bool)
    cov = H.cell_coverage(full, profile=_Pres())
    assert cov[:, 0].max() == 0.0 and cov[:, 7:9].min() > 0.99


def test_segment_picks_the_road_user_holding_the_map_and_respects_min_risk():
    hm = _onehot(12, 3)
    near = np.zeros((720, 1280), bool); near[540:585, 240:320] = True        # under the peak cell
    big = np.zeros((720, 1280), bool); big[0:300, 600:1280] = True           # larger, elsewhere
    seg = lambda frame: [(big, "truck", 0.99), (near, "car", 0.6)]
    frame = np.zeros((720, 1280, 3), np.uint8)
    obj = H.segment_hazard(frame, hm, seg)
    assert obj is not None and obj.label == "car" and obj.share > 0.99 and obj.box == (240, 540, 320, 585)
    assert H.segment_hazard(frame, _onehot(12, 3, risk=0.2), seg) is None
    assert H.segment_hazard(frame, hm, lambda f: [(near, "traffic light", 0.9)]) is None
    assert H.segment_hazard(frame, hm, lambda f: [(big, "truck", 0.99)]) is None      # holds none of the map


def test_dedupe_keeps_the_better_of_two_overlapping_masks():
    a = np.zeros((10, 10), bool); a[2:8, 2:8] = True
    b = np.zeros((10, 10), bool); b[3:8, 2:8] = True      # a fragment of a
    c = np.zeros((10, 10), bool); c[0:2, 0:2] = True
    kept = H._dedupe([(b, "car", 0.6), (a, "car", 0.9), (c, "person", 0.7)], 0.5)
    assert [lab for _, lab, _ in kept] == ["car", "person"] and kept[0][2] == 0.9


def test_draw_hazard_keeps_size_and_only_draws_at_risk():
    frame = np.full((360, 640, 3), 90, np.uint8)
    low = H.draw_hazard(frame, _onehot(6, 6, risk=0.1))
    assert low.shape == frame.shape and low.dtype == np.uint8 and (low == frame).all()
    hm = _onehot(6, 6)
    mask = np.zeros((360, 640), bool); mask[130:170, 230:290] = True
    obj = H.HazardObject(mask=mask, box=(230, 130, 290, 170), label="car", share=1.0, segmenter_score=0.9, risk=0.9)
    img = H.draw_hazard(frame, hm, obj)
    assert img.shape == frame.shape and not (img == frame).all()


def test_smooth_risk_runs_the_production_smoother_and_gates_on_it():
    """A lone high window after a quiet stretch is damped by the smoother, so the hazard is not flashed on."""
    from badas3.smoothing import RiskSmoother
    raw = [0.05, 0.05, 0.05, 0.95, 0.05, 0.9, 0.95, 0.97, 0.98, 0.99]
    maps = [_onehot(12, 3, risk=r) for r in raw]
    ref = RiskSmoother(BADAS3Config().risk_smoothing, rate_hz=8.0)
    expected = [ref.smooth(i, r) for i, r in enumerate(raw)]
    sm = RiskSmoother(BADAS3Config().risk_smoothing, rate_hz=8.0)
    out = H.smooth_risk(maps[:5], sm) + H.smooth_risk(maps[5:], sm, start_index=5)     # batch by batch, state kept
    assert [m.risk_smoothed for m in out] == pytest.approx(expected)
    assert all(m.gate_risk == m.risk_smoothed for m in out)
    spike = out[3]
    assert spike.risk == 0.95 and spike.gate_risk < 0.5
    near = np.zeros((720, 1280), bool); near[540:585, 240:320] = True
    seg = lambda frame: [(near, "car", 0.9)]
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert H.segment_hazard(frame, spike, seg) is None                       # raw 0.95, smoothed below 0.5
    assert (H.draw_hazard(frame, spike) == frame).all()
    obj = H.segment_hazard(frame, out[-1], seg)
    assert obj is not None and obj.risk == pytest.approx(out[-1].risk_smoothed)


def test_without_smoothing_the_gate_is_the_raw_risk():
    hm = _onehot(12, 3, risk=0.7)
    assert hm.risk_smoothed is None and hm.gate_risk == 0.7
