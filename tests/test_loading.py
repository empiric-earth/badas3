"""from_pretrained must hand back exactly the checkpoint's tensors, on every transformers version.

transformers 5 runs `_init_weights` over every module after loading and relies on the loaded
parameters being skipped; a plain `.data.normal_()` initialiser silently overwrites 808 of 852
tensors with no warning. Needs a local model directory in BADAS3_MODEL (skipped otherwise)."""
import os

import pytest
import torch

MODEL = os.environ.get("BADAS3_MODEL")


@pytest.mark.skipif(not MODEL or not os.path.exists(os.path.join(MODEL or "", "model.safetensors")),
                    reason="set BADAS3_MODEL to a local model directory with model.safetensors")
def test_from_pretrained_matches_checkpoint():
    from safetensors.torch import load_file
    from badas3 import BADAS3Model
    sd = load_file(os.path.join(MODEL, "model.safetensors"))
    m = BADAS3Model.from_pretrained(MODEL)
    msd = m.state_dict()
    bad = [k for k in sd if k not in msd or not torch.allclose(sd[k].float(), msd[k].float())]
    assert not bad, f"{len(bad)} tensors differ from the checkpoint after from_pretrained, e.g. {bad[:3]}"
    assert set(msd) == set(sd)


def test_init_weights_respects_loaded_flag():
    """The guard itself, without a checkpoint: a parameter flagged as loaded is left untouched."""
    import torch.nn as nn
    from badas3.modeling_badas3 import BADAS3PreTrainedModel
    lin = nn.Linear(4, 4); nn.init.constant_(lin.weight, 7.0); nn.init.constant_(lin.bias, 3.0)
    lin.weight._is_hf_initialized = True                                   # what transformers 5 sets after loading
    BADAS3PreTrainedModel._init_weights(None, lin)
    assert torch.all(lin.weight == 7.0) and torch.all(lin.bias == 0.0)     # bias was not flagged: initialised


def test_warmup_then_plain_forward_works():
    """warmup() must not leave the parameters as inference tensors: a plain forward afterwards has to run."""
    from badas3 import BADAS3Config, BADAS3Model
    cfg = BADAS3Config(); cfg.backbone["num_hidden_layers"] = 1
    m = BADAS3Model(cfg).warmup("cpu", dtype=torch.float32, compile=False, iters=1)
    x = torch.zeros(1, 3, cfg.num_frames, cfg.image_size, cfg.image_size)
    out = m(x)                                                             # no torch.no_grad(): the README's call
    assert out.risk_prob.shape == (1,) and out.trajectory_xy.shape[1:] == (6, 64, 2)
    out.risk_logit.sum().backward()                                        # and gradients still flow (fine-tuning)


def test_float32_side_inputs_into_a_bf16_model():
    """After warmup() (bf16) the README's `model(**inputs, past_pose=history, speed_mps=v)` passes float32 side inputs:
    they follow the model's dtype instead of failing with Float vs BFloat16."""
    from badas3 import BADAS3Config, BADAS3Model
    cfg = BADAS3Config(); cfg.backbone["num_hidden_layers"] = 1
    m = BADAS3Model(cfg).warmup("cpu", dtype=torch.bfloat16, compile=False, iters=1)
    x = torch.zeros(1, 3, cfg.num_frames, cfg.image_size, cfg.image_size)
    with torch.no_grad():
        out = m(x, past_pose=torch.zeros(1, 20, 7), speed_mps=torch.tensor([5.0]), speed_source="sensor")
    assert out.trajectory_xy.shape[1:] == (6, 64, 2) and torch.isfinite(out.trajectory_xy).all()


def test_compiled_encoder_is_used_without_a_truthiness_test():
    """warmup(compile=True) is the shipped path, and nothing else in the suite exercises it.

    `encoder_forward` selected the encoder with `self._compiled or self.encoder`. From torch 2.14
    `bool(OptimizedModule)` raises (no `__bool__`, so Python falls back to `__len__`, which the
    wrapped module does not support), so every forward after warmup(compile=True) died with
    `TypeError: VJEPA2Encoder does not support len()`. torch 2.9 returned True and hid it.
    backend="eager" keeps the compile instant while still producing a real OptimizedModule."""
    from badas3 import BADAS3Config, BADAS3Model
    cfg = BADAS3Config(); cfg.backbone["num_hidden_layers"] = 1
    m = BADAS3Model(cfg).eval()
    m._compiled = torch.compile(m.encoder, backend="eager")
    x = torch.zeros(1, 3, cfg.num_frames, cfg.image_size, cfg.image_size)
    with torch.inference_mode():
        out = m(x)                                          # must not raise
    assert out.trajectory_xy.shape[1:] == (6, 64, 2) and out.risk_prob.shape == (1,)
