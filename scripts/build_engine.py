#!/usr/bin/env python3
"""Export a BADAS-3.0 checkpoint to ONNX and build a TensorRT engine.

    python scripts/build_engine.py --model-dir ~/badas3_release --out out/badas3_fp16.plan --fp16 --level 5
    python scripts/build_engine.py --model-dir ~/badas3_release --out out/badas3_fp32.plan --level 3 --compare 32

--onnx sets where the ONNX graph is written (default: next to the plan, with external weight data;
keep that directory together). --compare N runs N random windows through PyTorch fp32 and the new
engine and prints the agreement metrics plus batch-1 latency of both. Engines are bound to the GPU
architecture and TensorRT version they are built with. A full ViT-G build at level 5 takes on the
order of 20 to 40 minutes on an A100 and needs about 24 GB of workspace.
"""
from __future__ import annotations
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from badas3 import BADAS3Model
from badas3.export import (TensorRTRuntime, benchmark_latency, build_tensorrt_engine, compare_runtimes,
                           export_onnx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="from_pretrained directory or hub id")
    ap.add_argument("--out", required=True, help="output .plan path")
    ap.add_argument("--onnx", default=None, help="ONNX path (default: <out stem>.onnx)")
    ap.add_argument("--fp16", action="store_true", help="build with BuilderFlag.FP16 (default strict fp32)")
    ap.add_argument("--level", type=int, default=5, help="builder optimization level 0..5")
    ap.add_argument("--workspace-gib", type=int, default=24)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--skip-export", action="store_true", help="reuse an existing ONNX file")
    ap.add_argument("--compare", type=int, default=0, metavar="N", help="agreement + latency on N random windows")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    onnx_path = a.onnx or os.path.splitext(os.path.abspath(a.out))[0] + ".onnx"
    t0 = time.time()
    model = BADAS3Model.from_pretrained(a.model_dir, torch_dtype=torch.float32).to(a.device).eval()
    print(f"loaded {a.model_dir} in {time.time() - t0:.0f}s", flush=True)
    if not a.skip_export:
        export_onnx(model, onnx_path, opset=a.opset, device=a.device)
    build_tensorrt_engine(onnx_path, a.out, fp16=a.fp16, optimization_level=a.level, workspace_gib=a.workspace_gib)
    if a.compare > 0:
        cfg = model.config
        rt = TensorRTRuntime(a.out, config=cfg, device=a.device)
        g = torch.Generator(device="cpu").manual_seed(0)
        windows = [torch.randn(1, 3, cfg.num_frames, cfg.image_size, cfg.image_size, generator=g) for _ in range(a.compare)]
        report = {"agreement": compare_runtimes(model, rt, windows),
                  "latency": {"pytorch_fp32": benchmark_latency(model, windows[0].to(a.device)),
                              "tensorrt": benchmark_latency(rt, windows[0].to(a.device))}}
        print(json.dumps(report, indent=1))
        with open(os.path.splitext(a.out)[0] + "_report.json", "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
