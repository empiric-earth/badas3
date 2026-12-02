"""nexar_collision.limit: the first N videos, half positive, and only those are downloaded (CPU, no network)."""
from __future__ import annotations

import pandas as pd

from badas3.training.data import nexar_collision as NC


def _write_split(root, n=4):
    for sub in ("positive", "negative"):
        d = root / "train" / sub
        d.mkdir(parents=True)
        pd.DataFrame({"file_name": [f"{sub[:3]}{i}.mp4" for i in range(n)], "time_of_event": [3.0] * n,
                      "time_of_alert": [2.0] * n}).to_csv(d / "metadata.csv", index=False)


def test_limit_picks_half_positive_and_downloads_only_those(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot(repo, repo_type, local_dir, allow_patterns):
        calls.append(sorted(allow_patterns))
        if any(p.endswith("metadata.csv") for p in allow_patterns):
            _write_split(tmp_path)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    NC.download_nexar_collision(str(tmp_path), limit=3)
    assert len(calls) == 2 and "train/positive/metadata.csv" in calls[0]
    assert calls[1] == ["train/negative/neg0.mp4", "train/positive/pos0.mp4", "train/positive/pos1.mp4"]
    picked = NC.select_videos(NC.load_nexar_metadata(str(tmp_path)), 3)
    assert list(picked["label"]) == [1, 1, 0]
    assert len(NC.select_videos(NC.load_nexar_metadata(str(tmp_path)), None)) == 8
    calls.clear()
    NC.download_nexar_collision(str(tmp_path))                                 # no limit: the whole split
    assert calls == [["LICENSE", "README.md", "train/*"]]
