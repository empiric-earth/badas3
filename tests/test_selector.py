"""The K-way selector: layout matches the training checkpoint, the arithmetic is base + mean residual +
slow bias, and every path that ranks modes (from_tokens, the eval runner, the export wrapper) ranks with it."""
import torch
import torch.nn as nn

from badas3 import BADAS3Config, BADAS3Model
from badas3.modeling_badas3 import KWaySelector, SelectorMember, TrajectoryEncoder1D

MEMBER = {"D": 32, "num_heads": 4, "traj_emb_dim": 128, "ffn_mult": 4, "block_schedule": ["self"]}
SELECTOR = {"kind": "ensemble_residual", "n_members": 5, "member": MEMBER, "slow_index": 1, "slow_bias": -0.157,
            "risk_mean_logit": -2.581, "risk_std_logit": 3.070}
SELECTOR_310 = dict(SELECTOR, use_risk_feature=True, risk_hidden=512, risk_num_heads=8)   # the layout 3.1.0 shipped

# one member of the shipped checkpoint, as written by the upstream ClassifierTransformerHead
MEMBER_KEYS = {
    "traj_encoder.hand_proj.0.weight", "traj_encoder.hand_proj.0.bias", "traj_encoder.hand_proj.3.weight",
    "traj_encoder.hand_proj.3.bias", "traj_encoder.norm.weight", "traj_encoder.norm.bias",
    "traj_encoder.conv.0.weight", "traj_encoder.conv.0.bias", "traj_encoder.attn_pool_query",
    "mode_mlp.0.weight", "mode_mlp.0.bias", "mode_mlp.3.weight", "mode_mlp.3.bias",
    "scene_proj.weight", "scene_proj.bias",
    "blocks.0.ln1.weight", "blocks.0.ln1.bias", "blocks.0.attn.in_proj_weight", "blocks.0.attn.in_proj_bias",
    "blocks.0.attn.out_proj.weight", "blocks.0.attn.out_proj.bias", "blocks.0.ln2.weight", "blocks.0.ln2.bias",
    "blocks.0.ffn.net.0.weight", "blocks.0.ffn.net.0.bias", "blocks.0.ffn.net.3.weight", "blocks.0.ffn.net.3.bias",
    "anchor_id", "final_ln.weight", "final_ln.bias", "logit_head.weight", "logit_head.bias",
}


def _selector(**over):
    cfg = dict(SELECTOR, **over)
    return KWaySelector(256, 1408, 6, cfg["n_members"], cfg["member"], cfg["slow_index"], cfg["slow_bias"],
                        cfg["risk_mean_logit"], cfg["risk_std_logit"]).eval()


def test_member_state_dict_matches_checkpoint_layout():
    m = SelectorMember(257, 1408, 6, MEMBER["D"], 4, 128, 4, ["self"])
    assert set(m.state_dict()) == MEMBER_KEYS
    assert len(MEMBER_KEYS) == 32                      # what the shipped file carries per member


def test_selector_state_dict_layout():
    sd = _selector().state_dict()
    top = {k.split(".")[0] for k in sd}
    assert top == {"slow_bias", "risk_mu", "risk_sd", "members"}        # 3.2.0: no classifier copy, no own risk head
    assert not any(k.startswith(("risk.", "base_cls.")) for k in sd)
    assert sum(1 for k in sd if k.startswith("members.0.")) == 32
    assert sum(p.numel() for p in _selector().parameters()) < 1_000_000   # 3.1.0 shipped 9.1M, 8.7M of them the risk copy


def test_selector_is_base_plus_mean_residual_plus_slow_bias():
    torch.manual_seed(0)
    sel = _selector()
    h, xy, base, risk = torch.randn(3, 6, 256), torch.randn(3, 6, 64, 2), torch.randn(3, 6), torch.randn(3)
    with torch.no_grad():
        z = sel(h, xy, base, risk)
        r = (risk - sel.risk_mu) / sel.risk_sd
        x = torch.cat([h, r.view(-1, 1, 1).expand(-1, 6, 1)], -1)
        delta = torch.stack([m(x, xy) for m in sel.members]).mean(0)
        want = base + delta
        want[:, 1] += sel.slow_bias
    assert torch.allclose(z, want, atol=1e-6)
    # the risk logit reaches the members: a different risk moves the residual
    with torch.no_grad():
        z2 = sel(h, xy, base, risk + 3.0)
    assert not torch.allclose(z, z2)
    # zeroed members: exactly the base classifier plus the constant on the slow anchor
    with torch.no_grad():
        for m in sel.members:
            nn.init.zeros_(m.logit_head.weight); nn.init.zeros_(m.logit_head.bias)
        z0 = sel(h, xy, base, risk)
        want0 = base.clone(); want0[:, 1] += sel.slow_bias
    assert torch.allclose(z0, want0, atol=1e-6)


def test_hand_features_are_the_reference_eight():
    traj = torch.zeros(1, 1, 64, 2)
    traj[..., 0] = torch.linspace(0.1, 6.4, 64)      # straight line, 0.1 m per step
    f = TrajectoryEncoder1D.hand_features(traj)[0, 0]
    assert f.shape == (8,)
    assert torch.allclose(f[:2], torch.tensor([6.4, 0.0]), atol=1e-6)     # end xy
    assert torch.allclose(f[2:4], torch.tensor([6.3, 0.0]), atol=1e-6)    # displacement from the first point
    assert abs(float(f[4]) - 6.3) < 1e-5 and abs(float(f[5])) < 1e-6      # path length, final heading
    assert abs(float(f[6])) < 1e-6 and abs(float(f[7]) - 0.1) < 1e-6      # curvature, mean step


def _tiny(selector):
    cfg = BADAS3Config()
    cfg.backbone["num_hidden_layers"] = 1
    cfg.trajectory = dict(cfg.trajectory, selector=selector)
    return BADAS3Model(cfg).eval(), cfg


def test_model_without_selector_ranks_with_the_head():
    m, cfg = _tiny(None)
    x = torch.zeros(1, 3, cfg.num_frames, cfg.image_size, cfg.image_size)
    with torch.no_grad():
        out = m(x)
    assert m.trajectory_head.selector is None
    assert torch.equal(out.trajectory_logits, out.trajectory_base_logits)


def test_model_with_selector_ranks_with_it_everywhere():
    torch.manual_seed(0)
    m, cfg = _tiny(SELECTOR)
    with torch.no_grad():
        for mem in m.trajectory_head.selector.members:            # make the residual non-trivial
            nn.init.normal_(mem.logit_head.weight, std=1.0)
    x = torch.randn(2, 3, cfg.num_frames, cfg.image_size, cfg.image_size)
    with torch.no_grad():
        out = m(x)
        h = m.heads(m.encode(x), None)
    assert "trajectory_logits" not in h                             # the base ranking cannot be mistaken for the shipped one
    assert out.trajectory_logits.shape == (2, 6) and not torch.allclose(out.trajectory_logits, out.trajectory_base_logits)
    assert torch.equal(out.trajectory_base_logits, h["trajectory_base_logits"])
    # the selector sees the candidates as integrated with the chosen speed: a different speed can change the logits
    with torch.no_grad():
        v_a, _ = m.select_speed(h, "head", None)
        _, l_a = m.rank_modes(h, v_a)
        _, l_b = m.rank_modes(h, v_a + 5.0)
        _, l_base = m.rank_modes(h, v_a, base_only=True)
    assert torch.allclose(l_a, out.trajectory_logits, atol=1e-5)
    assert not torch.allclose(l_a, l_b)
    assert torch.equal(l_base, h["trajectory_base_logits"])          # the debug / ablation path ignores the selector
    # the selector's risk feature is the package risk head: perturbing risk_logit moves the ranking
    with torch.no_grad():
        _, l_r = m.rank_modes(dict(h, risk_logit=h["risk_logit"] + 4.0), v_a)
    assert not torch.allclose(l_a, l_r)
    # export wrapper: nine outputs, ranked logits first, base logits last
    from badas3.export import ExportWrapper, ONNX_OUTPUTS
    with torch.no_grad():
        outs = ExportWrapper(m)(x)
    assert len(outs) == len(ONNX_OUTPUTS) == 8
    assert torch.allclose(outs[0], out.trajectory_logits, atol=1e-5) and torch.equal(outs[-1], out.trajectory_base_logits)
    # trajectory_best follows the selector, trajectory_base_best the head
    k_sel, k_base = out.trajectory_logits.argmax(-1), out.trajectory_base_logits.argmax(-1)
    assert torch.equal(out.trajectory_best, out.trajectory_xy[torch.arange(2), k_sel])
    assert torch.equal(out.trajectory_base_best, out.trajectory_xy[torch.arange(2), k_base])


def test_bf16_deployment_path_runs_and_matches_fp32_pick():
    """The README path: warmup() casts the whole model to bf16 while heads() hands over fp32 features.
    The selector must run in its own dtype and return fp32 logits; the pick should match fp32."""
    torch.manual_seed(0)
    m, cfg = _tiny(SELECTOR)
    with torch.no_grad():
        for mem in m.trajectory_head.selector.members:
            nn.init.normal_(mem.logit_head.weight, std=1.0)
    x = torch.randn(2, 3, cfg.num_frames, cfg.image_size, cfg.image_size)
    with torch.no_grad():
        ref = m(x)
    m.warmup("cpu", dtype=torch.bfloat16, compile=False, iters=1)
    with torch.no_grad():
        out = m(x.to(torch.bfloat16))
    assert out.trajectory_logits.dtype == torch.float32 and out.trajectory_base_logits.dtype == torch.float32
    assert out.trajectory_logits.shape == (2, 6)
    assert torch.equal(out.trajectory_logits.argmax(-1), ref.trajectory_logits.argmax(-1))


def test_saved_selector_model_round_trips(tmp_path):
    """save_pretrained / from_pretrained keeps the selector block and every selector tensor."""
    torch.manual_seed(0)
    m, cfg = _tiny(SELECTOR)
    m.save_pretrained(tmp_path, safe_serialization=True)
    m2 = BADAS3Model.from_pretrained(tmp_path)
    assert m2.config.trajectory["selector"]["n_members"] == 5 and m2.trajectory_head.selector is not None
    sd, sd2 = m.state_dict(), m2.state_dict()
    bad = [k for k in sd if k.startswith("trajectory_head.selector.") and not torch.equal(sd[k], sd2[k])]
    assert not bad, bad[:3]


def test_summary_carries_top1_and_base_keys():
    from badas3.eval.metrics import summarize_trajectory
    recs = [{"minade6_6.4s": 1.0, "ade1_6.4s": 2.0, "ade1_base_6.4s": 3.0, "fde1_1.0s": 0.5, "base_pick_differs": 1,
             "uuid": "u", "elapsed_s": 0.1},
            {"minade6_6.4s": 3.0, "ade1_6.4s": 4.0, "ade1_base_6.4s": 5.0, "fde1_1.0s": 1.5, "base_pick_differs": 0,
             "uuid": "v", "elapsed_s": 0.1}]
    s = summarize_trajectory(recs)
    assert s["minade6_6.4s"] == 2.0 and s["ade1_6.4s"] == 3.0 and s["ade1_base_6.4s"] == 4.0 and s["fde1_1.0s"] == 1.0
    assert "uuid" not in s and "elapsed_s" not in s and "base_pick_differs" not in s


def test_unknown_selector_kind_is_refused():
    import pytest
    with pytest.raises(ValueError):
        _tiny(dict(SELECTOR, kind="risk_gate"))
    with pytest.raises(ValueError, match="3.1.0"):
        _tiny(SELECTOR_310)                                          # own-risk-head layout: loud refusal, not a silent mismatch
    with pytest.raises(ValueError):
        _tiny(dict(SELECTOR, member=dict(MEMBER, block_schedule=["self", "cross_scene"])))


def test_hand_features_stay_finite_and_unchanged_for_a_stopped_candidate():
    """A stationary trajectory (every point at the origin) is what a stopped car produces. The hand features
    must be finite and equal to what torch.atan2 gave (0 for a (0, 0) segment), and unchanged elsewhere."""
    import math
    import torch
    from badas3.modeling_badas3 import TrajectoryEncoder1D

    def reference(traj):
        end_xy, start_xy = traj[..., -1, :], traj[..., 0, :]
        seg = traj[..., 1:, :] - traj[..., :-1, :]
        seg_len = seg.norm(dim=-1)
        heading_end = torch.atan2(traj[..., -1, 1] - traj[..., -2, 1], traj[..., -1, 0] - traj[..., -2, 0]).unsqueeze(-1)
        hd = torch.atan2(seg[..., 1], seg[..., 0])
        dh = torch.remainder(hd[..., 1:] - hd[..., :-1] + math.pi, 2 * math.pi) - math.pi
        return torch.cat([end_xy, end_xy - start_xy, seg_len.sum(-1, keepdim=True), heading_end, dh.abs().mean(-1, keepdim=True),
                          seg_len.mean(-1, keepdim=True)], dim=-1)

    torch.manual_seed(0)
    moving = torch.cumsum(torch.randn(2, 6, 64, 2) * 0.1, dim=2)
    mixed = moving.clone(); mixed[:, 2] = 0.0
    for traj in (torch.zeros(1, 6, 64, 2), moving, mixed):
        got = TrajectoryEncoder1D.hand_features(traj)
        assert torch.isfinite(got).all()
        assert torch.equal(got, reference(traj))
    # and the degenerate branch never touches a real direction
    assert math.isclose(float(TrajectoryEncoder1D.atan2(torch.tensor(0.0), torch.tensor(-1.0))), math.pi, rel_tol=1e-6)
