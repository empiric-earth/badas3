"""Command line entry point.

    python -m badas3.training <task> --config cfg.yaml [--set trajectory.lr_head=1e-5 ...]

tasks: trajectory | pose_speed | risk | stitcher | cache | build_nexar_risk | build_physicalai | extract_stitcher
Without --config the defaults of TrainConfig apply; every field can be set with --set a.b=value.
With --dump the resolved config is printed and nothing runs.
"""
from __future__ import annotations

import argparse
import json
import sys

from .configs import TrainConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m badas3.training", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", help="trajectory | pose_speed | risk | stitcher | cache | build_nexar_risk | "
                                "build_physicalai | extract_stitcher")
    p.add_argument("--config", default=None, help="YAML with TrainConfig fields")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config field")
    p.add_argument("--model", default=None, help="shortcut for --set model=...")
    p.add_argument("--out-dir", default=None, help="shortcut for --set out_dir=...")
    p.add_argument("--dump", action="store_true", help="print the resolved config and exit")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cfg = TrainConfig.from_yaml(a.config) if a.config else TrainConfig()
    cfg.task = a.task
    if a.model:
        cfg.model = a.model
    if a.out_dir:
        cfg.out_dir = a.out_dir
    for kv in a.set:
        k, _, v = kv.partition("=")
        cfg.override(k.strip(), v.strip())
    if a.dump:
        import yaml
        yaml.safe_dump(cfg.to_dict(), sys.stdout, sort_keys=False)
        return 0
    from .trainers import run_task
    result = run_task(cfg)
    if isinstance(result, dict):
        short = {k: v for k, v in result.items() if k != "history"}
        print(json.dumps(short, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
