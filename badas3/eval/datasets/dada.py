"""DADA-2000 (Fang, Yan, Qiao, Xue and Yu, ITSC 2019), the small release's test split: the `dada_test` risk set.

113 clips: 75 test positives in which the recording vehicle is involved (Nexar's ego-centric consensus
re-annotation; event time = consensus time of collision) and 38 synthetic negatives. DADA-2000 has no labelled
negatives, so for every positive whose consensus alert time is later than 4.5 s the windows ending at or before
4.0 s form one negative clip `<id>_synth_neg` (rows with `synth_source` in the label file, scored by
badas3.eval.metrics_risk.add_synthetic_negatives). The consensus ids `10_068.mp4` are the release's `10/068.avi`.

Official source: the authors' repository https://github.com/JWFangit/LOTVS-DADA (download links to the DADA-2000
release; no scripted URL). RAW is the small release's root:

    RAW/testing/rgb_videos/<category>/<nnn>.avi     (30 fps)

Published: `ids/risk/dada_test.labels.csv` and `ids/risk/dada_test.sources.tsv` (size + sha256 of the 75 videos).
"""
from __future__ import annotations

from .risk_clips import LabelledClipAdapter


class DADA(LabelledClipAdapter):
    name = "dada"
    sets = ("dada_test",)
    source = "https://github.com/JWFangit/LOTVS-DADA"
    access = "the authors' DADA-2000 release (manual download from the links in the repository)"
    licence = "academic research use (the authors' terms)"
    layout = "testing/rgb_videos/<category>/<nnn>.avi"
    download = "https://github.com/JWFangit/LOTVS-DADA (DADA-2000, the small release with testing/rgb_videos)"
