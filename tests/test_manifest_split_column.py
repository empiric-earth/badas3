import os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from badas3.training.data.manifest import read_risk_windows


def _windows(tmp_path):
    rows = [("a_win001", 1, "a", "train", "clips/a_win001.mp4"), ("a_win002", 0, "a", "train", "clips/a_win002.mp4"),
            ("b_win001", 1, "b", "val", "clips/b_win001.mp4"), ("c_win001", 0, "c", "test", "clips/c_win001.mp4")]
    out = tmp_path / "windows.csv"
    pd.DataFrame(rows, columns=["wid", "target", "src", "split", "path"]).to_csv(out, index=False)
    return str(out)


def test_split_column_uses_existing_split_and_path(tmp_path):
    tr, va, info = read_risk_windows(_windows(tmp_path), str(tmp_path / "unused"), split_column="split")
    assert len(tr) == 2 and len(va) == 1                      # 'test' rows are dropped
    assert va[0] == ("clips/b_win001.mp4", 1.0, 1.0)          # path column wins over clips_dir/wid.mp4; soft = hard
    assert info["n_train"] == 2 and info["n_val"] == 1 and info["n_sources"] == 2 and info["split_column"] == "split"


def test_default_random_split_by_source_still_works(tmp_path):
    tr, va, info = read_risk_windows(_windows(tmp_path), str(tmp_path / "unused"), val_frac_groups=0.34, seed=0)
    assert len(tr) + len(va) == 4 and info["n_sources"] == 3 and "split_column" not in info
