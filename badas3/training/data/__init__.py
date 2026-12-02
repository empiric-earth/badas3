"""Dataset adapters: V3 manifests, Nexar Collision Prediction, NVIDIA PhysicalAI-AV, stitcher npz."""
from .manifest import (V3ManifestDataset, RiskClipDataset, read_manifest, write_manifest, read_risk_windows,
                       decode_clip, write_clip_mp4, normalize_clip, split_uuids)
from .nexar_collision import build_nexar_risk_windows, download_nexar_collision, label_window
from .physicalai import build_physicalai_windows, download_physicalai_chunk, find_clips
from .stitcher import StitcherClips, collate_stitcher, extract_stitcher_clip, load_gt_track

__all__ = ["V3ManifestDataset", "RiskClipDataset", "read_manifest", "write_manifest", "read_risk_windows",
           "decode_clip", "write_clip_mp4", "normalize_clip", "split_uuids", "build_nexar_risk_windows",
           "download_nexar_collision", "label_window", "build_physicalai_windows", "download_physicalai_chunk",
           "find_clips", "StitcherClips", "collate_stitcher", "extract_stitcher_clip", "load_gt_track"]
