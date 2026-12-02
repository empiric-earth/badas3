"""The release spec (badas3/release.py, docs/SCHEMA.md): one schema for BADAS-3.1 and badas-3-edge; the risk offset (one
number, or one per mode) in BADAS-3.1's outputs and the smoother's input; the sustained-alert rule."""
import copy

import numpy as np
import pytest
import torch

from badas3 import BADAS3Model, BADAS31Model
from badas3.release import ReleaseSpec, RiskSpec, SustainedAlert, badas31_defaults
from test_badas31 import S, tiny_config

EDGE = {"model": "badas-3-edge", "heads_dtype": "float32",
        "stream": {"phases": 2, "tubelet_frames": 2, "window_frames": 16, "kv_tubelets": 7, "active": 1},
        "risk": {"threshold": 0.75, "sustain_k": 2, "logit_offset": {"pw": -0.742, "st": -0.964}},
        "selector": True, "presentation": {"input_px": 128},
        "long_ego": {"family": "stitcher", "kind": "residual_chain",
                     "default_assembly": {"head": "stitcher", "sensor": "stitcher", "fewshot": "stitcher"}}}
B31 = {"model": "badas-3.1", "heads_dtype": "bfloat16", "risk": {"logit_offset": 0.214},
       "long_ego": {"family": "motionstream", "readout": "commit", "seeds": 3, "weights": "long_ego/"}}


def test_both_models_values_round_trip():
    e = ReleaseSpec.from_config({"release": EDGE})
    assert e.stream.phases == 2 and e.risk.offset("pw") == -0.742 and e.risk.offset("st") == -0.964
    assert e.long_ego.family == "stitcher" and e.presentation.input_px == 128
    assert ReleaseSpec.from_dict(e.to_dict()) == e
    b = ReleaseSpec.from_config({"release": B31}, badas31_defaults())
    assert b.risk.offset("pw") == b.risk.offset("st") == 0.214 and b.long_ego.seeds == 3
    assert b.heads_dtype == "bfloat16" and b.stream.active == 2 and b.stream.kv_tubelets == 6


@pytest.mark.parametrize("bad, msg", [({"heads_dtype": "float16"}, "heads_dtype"),
                                      ({"risk": {"logit_offset": {"pw": 0.1}}}, "per mode"),
                                      ({"risk": {"sustain_k": 0}}, "sustain_k"),
                                      ({"presentation": {"policy": "squash"}}, "joint policy"),
                                      ({"long_ego": {"family": "motionstream", "readout": "retro"}}, "commit"),
                                      ({"long_ego": {"family": "stitcher", "kind": "fusion"}}, "residual_chain"),
                                      ({"schema": "badas3.release/0"}, "schema")])
def test_invalid_specs_are_refused(bad, msg):
    with pytest.raises(ValueError, match=msg):
        ReleaseSpec.from_config({"release": bad})


@pytest.fixture(scope="module")
def pair():
    torch.manual_seed(0)
    b = BADAS3Model(tiny_config()).eval()
    return b, BADAS31Model.from_badas3(copy.deepcopy(b)).eval()


def _with_offset(m, offset):
    m2 = copy.deepcopy(m)
    m2.release.risk = RiskSpec(logit_offset=offset).validate()
    return m2


@pytest.mark.parametrize("offset", [0.214, {"pw": -0.742, "st": -0.964}])
def test_risk_offset_in_outputs_and_the_smoother(pair, offset):
    _, m = pair
    mo = _with_offset(m, offset)
    x = torch.randn(1, 3, 20, S, S)
    with torch.no_grad():
        raw_pw = m(x[:, :, :16])
        pw = mo(x[:, :, :16])
        s0, s1 = m.streamer(), mo.streamer()
        s0.start(x[:, :, :16]); s1.start(x[:, :, :16])
        st0, st1 = s0.step(x[:, :, 16:18]), s1.step(x[:, :, 16:18])
    b_pw = offset if not isinstance(offset, dict) else offset["pw"]
    b_st = offset if not isinstance(offset, dict) else offset["st"]
    assert torch.allclose(pw.risk_logit, raw_pw.risk_logit + b_pw, atol=1e-6)
    assert torch.allclose(pw.risk_prob, torch.sigmoid(raw_pw.risk_logit + b_pw), atol=1e-6)
    assert torch.allclose(st1.risk_logit, st0.risk_logit + b_st, atol=1e-6)
    assert torch.equal(st1.trajectory_logits, st0.trajectory_logits)       # the selector reads the raw logit
    from badas3.streaming import StreamingSession
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (48, 80, 3), dtype=np.uint8) for _ in range(20)]
    sa, sb = StreamingSession(m, m.config, device="cpu"), StreamingSession(mo, mo.config, device="cpu")
    for i, f in enumerate(frames):
        a, b = sa.push_frame(f, i / 8.0), sb.push_frame(f, i / 8.0)
        if b is not None:
            assert abs(float(b.output.risk_prob[0]) - float(torch.sigmoid(a.output.risk_logit + b_st)[0])) < 1e-6
            assert sb.risk_smoother.history[-1][1] == pytest.approx(float(b.output.risk_prob[0]))   # the smoother's input


def test_sustained_alert():
    one, two = SustainedAlert(RiskSpec(sustain_k=1)), SustainedAlert(RiskSpec(sustain_k=2))
    seq = [0.5, 0.8, 0.6, 0.9, 0.95, 0.7]
    assert [one.push(p) for p in seq] == [False, True, False, True, True, False]
    assert [two.push(p) for p in seq] == [False, False, False, False, True, False]


def test_session_reports_the_alert_rule(pair):
    _, m = pair
    from badas3.streaming import StreamingSession
    s = StreamingSession(m, m.config, device="cpu")
    rng = np.random.default_rng(1)
    st = [s.push_frame(rng.integers(0, 255, (48, 80, 3), dtype=np.uint8), i / 8.0) for i in range(18)]
    got = [x for x in st if x is not None]
    assert all(isinstance(x.risk_alert, bool) for x in got)
    assert all(x.risk_alert == (float(x.output.risk_prob[0]) > 0.75) for x in got)     # 3.1: sustain_k 1


def test_save_load_keeps_the_spec(pair, tmp_path):
    _, m = pair
    mo = _with_offset(m, {"pw": 0.1, "st": 0.2})
    mo.save_pretrained(str(tmp_path))
    m2 = BADAS31Model.from_pretrained(str(tmp_path))
    assert m2.release == mo.release and m2.release.risk.offset("st") == 0.2


def test_a_spec_that_contradicts_the_architecture_is_refused(pair, tmp_path):
    _, m = pair
    import json
    m.save_pretrained(str(tmp_path))
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["release"]["stream"].update(active=1, kv_tubelets=7)    # a valid spec (badas-3-edge's), not this architecture
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="does not match b31"):
        BADAS31Model.from_pretrained(str(tmp_path))


def test_a_release_without_long_ego(pair, tmp_path):
    """BADAS-3.1 r1 ships with `release.long_ego = null`: the model loads and streams; asking for the long-horizon past
    path raises LongEgoUnavailable with the release note."""
    import json
    from badas3.modeling_badas31 import LongEgoUnavailable
    from badas3.motionstream import LongEgoPose
    _, m = pair
    m.save_pretrained(str(tmp_path))
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["release"]["long_ego"] = None
    cfg["release"]["notes"] = {"long_ego": "the long-ego component ships in a later revision"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    m2 = BADAS31Model.from_pretrained(str(tmp_path))
    assert m2.release.long_ego.family is None and m2.release.to_dict()["long_ego"] is None
    with torch.no_grad():
        s = m2.streamer()
        out = s.start(torch.randn(1, 3, 16, S, S))
        out = s.step(torch.randn(1, 3, 2, S, S))
    assert out.pose_xy.shape == (1, 20, 2)
    with pytest.raises(LongEgoUnavailable, match="later revision"):
        LongEgoPose.for_model(m2)
    with pytest.raises(LongEgoUnavailable, match="no past_path"):
        m2.load_long_ego()
    m2.save_pretrained(str(tmp_path / "again"))
    assert json.loads((tmp_path / "again" / "config.json").read_text())["release"]["long_ego"] is None


def test_a_badas31_checkpoint_with_the_stitcher_family_is_refused(pair, tmp_path):
    """BADAS-3.1's long-horizon ego is MotionStream: the shared schema still names badas-3-edge's "stitcher" family, but
    a BADAS-3.1 checkpoint that declares it does not load."""
    import json
    _, mo = pair
    mo.save_pretrained(str(tmp_path))
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["release"]["long_ego"] = {"family": "stitcher", "kind": "residual_chain", "default_assembly": {}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="MotionStream"):
        BADAS31Model.from_pretrained(str(tmp_path))
