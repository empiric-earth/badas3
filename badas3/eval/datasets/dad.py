"""DAD, the Dashcam Accident Dataset (Chan, Chen, Xiang and Sun, ACCV 2016), test split: the `dad_test` risk set.

314 clips: the 13 test positives in which the recording vehicle is involved (Nexar's ego-centric consensus
re-annotation, the BADAS-1.0 paper protocol; event time = consensus time of collision) and the 301 test negatives.
The other DAD test positives (another vehicle's accident) are not part of the set.

Official source: the authors' project page https://aliensunmin.github.io/project/dashcam/ (download link to the
release archive on the page; no scripted URL). Unpack it so that RAW holds the release's video folders:

    RAW/videos/testing/positive/000456.mp4 ... (25 fps, 100 frames, 1280x720)
    RAW/videos/testing/negative/000830.mp4 ...

Published: `ids/risk/dad_test.labels.csv` (clip_id = "positive/000461.mp4" style, the key of every published
prediction) and `ids/risk/dad_test.sources.tsv` (size + sha256 of the 314 upstream videos).
"""
from __future__ import annotations

from .risk_clips import LabelledClipAdapter


class DAD(LabelledClipAdapter):
    name = "dad"
    sets = ("dad_test",)
    source = "https://aliensunmin.github.io/project/dashcam/"
    access = "the authors' release archive (manual download from the project page), the videos folder is about 2.7 GB"
    licence = "academic research use (the authors' terms)"
    layout = "videos/testing/{positive,negative}/*.mp4"
    download = "https://aliensunmin.github.io/project/dashcam/ (Dashcam Accident Dataset, the videos archive)"
