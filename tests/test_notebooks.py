"""The example notebooks open and run on Google Colab: valid nbformat 4 JSON without outputs, an "Open in Colab" badge
on their own path in the public repository, and one setup cell, identical in every notebook, that clones and installs a
release tag no older than this package and never embeds a token."""
import glob
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKS = sorted(glob.glob(os.path.join(ROOT, "examples", "*.ipynb")))
COLAB = "https://colab.research.google.com/github/empiric-earth/badas3/blob/main/examples/{}"
TOKEN = re.compile(r"hf_[A-Za-z0-9]{30,}")
TAG = re.compile(r'^BADAS3_TAG = "(\d+\.\d+\.\d+)"', re.M)


def _src(cell):
    return "".join(cell["source"])


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _version():
    m = re.search(r'^version\s*=\s*"([^"]+)"', open(os.path.join(ROOT, "pyproject.toml")).read(), re.M)
    return tuple(int(x) for x in m.group(1).split("."))


def _setup(nb):
    cells = [c for c in nb["cells"] if c["cell_type"] == "code" and "BADAS3_TAG" in _src(c)]
    assert len(cells) == 1, "one setup cell sets BADAS3_TAG"
    assert nb["cells"].index(cells[0]) <= 2, "the setup cell comes right after the introduction"
    return _src(cells[0])


pytestmark = pytest.mark.skipif(not NOTEBOOKS, reason="no examples/ beside the package (installed wheel)")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=os.path.basename)
def test_notebook_is_clean_nbformat4(path):
    nb = _load(path)
    assert nb["nbformat"] == 4 and isinstance(nb["cells"], list) and nb["cells"]
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code", "raw")
        if c["cell_type"] == "code":
            assert c.get("outputs") == [] and c.get("execution_count") is None, "committed without outputs"
    assert not TOKEN.search(open(path, encoding="utf-8").read()), "no Hugging Face token in a notebook"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=os.path.basename)
def test_notebook_has_its_colab_badge(path):
    first = _src(_load(path)["cells"][0])
    assert COLAB.format(os.path.basename(path)) in first.splitlines()[0]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=os.path.basename)
def test_setup_cell_installs_a_current_release(path):
    s = _setup(_load(path))
    tag = TAG.search(s)
    assert tag, 'the setup cell pins BADAS3_TAG = "X.Y.Z"'
    assert tuple(int(x) for x in tag.group(1).split(".")) >= _version(), (
        f"the notebooks install badas3 {tag.group(1)}, older than this package; bump BADAS3_TAG with the release")
    assert re.search(r'"clone".*"--branch",\s*BADAS3_TAG, "https://github\.com/empiric-earth/badas3"', s, re.S)
    assert '"./badas3"' in s and "[examples]" not in s, "core install only: the extra would replace Colab's Jupyter"
    assert 'userdata.get("HF_TOKEN")' in s


def test_setup_cells_agree():
    """One setup for every notebook: the shared part (install, login, device) is the same text everywhere."""
    def shared(s):
        return s.split("\nif DEVICE == \"cpu\":")[0].split("\n\nfrom sample_data import")[0]
    variants = {shared(_setup(_load(p))) for p in NOTEBOOKS}
    assert len(variants) == 1
