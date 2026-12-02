import pytest


@pytest.fixture(autouse=True)
def _no_managed_envs(tmp_path_factory, monkeypatch):
    """Environments a user built with `python -m badas3.eval env build`, and the ffmpeg of the test interpreter, must
    not leak into the tests' reproduce plans: a test that expects reproduce to stop for a missing encoder must not
    start a real download instead."""
    monkeypatch.setenv("BADAS3_ENVS", str(tmp_path_factory.mktemp("no_envs")))
    monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
    from badas3.eval import reproduce
    monkeypatch.setattr(reproduce, "_own_ffmpeg", lambda: None)
