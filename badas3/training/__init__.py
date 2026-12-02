"""Training and fine-tuning for BADAS-3.0 (plain torch).

    from badas3.training import TrainConfig, train_trajectory, save_for_release
    cfg = TrainConfig.from_yaml("cfg.yaml")
    train_trajectory(cfg)                       # writes <out_dir>/best and <out_dir>/last (from_pretrained-loadable)

Command line: python -m badas3.training <task> --config cfg.yaml. See docs/TRAINING.md.
"""
from .configs import (TrainConfig, DataConfig, TrajectoryConfig, PoseSpeedConfig, RiskConfig, StitcherConfig,
                      AmpConfig, DDPConfig)
from .trainers import (train_trajectory, train_pose_speed, train_risk, train_stitcher, build_feature_cache,
                       save_for_release, build_model, run_task)
from .features import FeatureCache, CachedFeatureDataset
from . import losses, targets

__all__ = ["TrainConfig", "DataConfig", "TrajectoryConfig", "PoseSpeedConfig", "RiskConfig", "StitcherConfig",
           "AmpConfig", "DDPConfig", "train_trajectory", "train_pose_speed", "train_risk", "train_stitcher",
           "build_feature_cache", "save_for_release", "build_model", "run_task", "FeatureCache",
           "CachedFeatureDataset", "losses", "targets"]
