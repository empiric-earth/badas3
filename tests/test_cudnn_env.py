"""A system cuDNN on LD_LIBRARY_PATH is dropped for the entry points and reproduce's steps, warned about on import."""
from __future__ import annotations

import sys

import pytest

from badas3 import _cudnn


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    own, system, other = tmp_path / "wheel", tmp_path / "cuda" / "lib64", tmp_path / "plain"
    for d, f in ((own, "libcudnn.so.9"), (system, "libcudnn_graph.so.9"), (other, "libfoo.so")):
        d.mkdir(parents=True)
        (d / f).write_text("")
    monkeypatch.setattr(_cudnn, "bundled_cudnn_dir", lambda: own.resolve())
    return own, system, other


def test_only_a_foreign_cudnn_directory_is_dropped(dirs, monkeypatch):
    own, system, other = dirs
    ld = f"{system}:{other}:{own}:"
    assert _cudnn.foreign_cudnn_dirs(ld) == [str(system)]
    assert _cudnn.clean_env({"LD_LIBRARY_PATH": ld, "X": "1"}) == {"LD_LIBRARY_PATH": f"{other}:{own}", "X": "1"}
    assert "LD_LIBRARY_PATH" not in _cudnn.clean_env({"LD_LIBRARY_PATH": str(system)})
    monkeypatch.setattr(_cudnn, "bundled_cudnn_dir", lambda: None)            # torch built against the system cuDNN
    assert _cudnn.foreign_cudnn_dirs(ld) == []
    assert _cudnn.foreign_cudnn_dirs(ld, for_other_python=True) == [str(system), str(own)]


def test_an_entry_point_reexecutes_once_and_an_import_warns_when_it_cannot_preload(dirs, monkeypatch):
    """An entry point re-executes clean once; any other process preloads the wheel's cuDNN and warns only when that
    fails (forced here: the outcome must not depend on whether this test process already preloaded the real wheel,
    which `import badas3` does when the suite itself runs with a system cuDNN on LD_LIBRARY_PATH)."""
    own, system, _ = dirs
    monkeypatch.setattr(_cudnn, "_preloaded", [])

    def cannot_load(path, mode=0):
        raise OSError("cannot load")
    monkeypatch.setattr(_cudnn.ctypes, "CDLL", cannot_load)
    monkeypatch.setenv("LD_LIBRARY_PATH", str(system))
    monkeypatch.delenv(_cudnn.FLAG, raising=False)
    calls = []
    monkeypatch.setattr(_cudnn.os, "execve", lambda exe, argv, env: calls.append((argv, env)))
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "badas3.eval", "reproduce", "--list"], raising=False)
    _cudnn.on_import()
    (argv, env), = calls
    assert argv[1:] == ["-m", "badas3.eval", "reproduce", "--list"] and "LD_LIBRARY_PATH" not in env and env[_cudnn.FLAG]
    monkeypatch.setattr(sys, "orig_argv", ["python", "my_script.py"], raising=False)
    with pytest.warns(RuntimeWarning, match="shadows torch.*preloading the wheel's cuDNN failed"):
        _cudnn.on_import()
    monkeypatch.setenv(_cudnn.FLAG, "1")                                        # the re-executed process: no loop
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "badas3.eval"], raising=False)
    _cudnn.on_import()
    assert len(calls) == 1


def test_an_import_preloads_the_wheels_cudnn_in_dependency_order_and_warns_only_when_that_fails(dirs, monkeypatch):
    own, system, _ = dirs
    for name in _cudnn.PRELOAD_ORDER:
        (own / f"{name}.so.9").write_text("")
    monkeypatch.setenv("LD_LIBRARY_PATH", str(system))
    monkeypatch.delenv(_cudnn.FLAG, raising=False)
    monkeypatch.setattr(sys, "orig_argv", ["python", "my_script.py"], raising=False)
    monkeypatch.setattr(_cudnn, "_preloaded", [])
    loaded = []
    monkeypatch.setattr(_cudnn.ctypes, "CDLL", lambda path, mode=0: loaded.append((path, mode)))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                         # a successful preload is silent
        _cudnn.on_import()
    assert [p for p, _ in loaded] == [str(own / f"{n}.so.9") for n in _cudnn.PRELOAD_ORDER]
    assert all(m == _cudnn.ctypes.RTLD_GLOBAL for _, m in loaded)
    _cudnn.on_import()                                                         # idempotent
    assert len(loaded) == len(_cudnn.PRELOAD_ORDER)

    def fail(path, mode=0):
        raise OSError("cannot load")
    monkeypatch.setattr(_cudnn, "_preloaded", [])
    monkeypatch.setattr(_cudnn.ctypes, "CDLL", fail)
    with pytest.warns(RuntimeWarning, match="preloading the wheel's cuDNN failed"):
        _cudnn.on_import()


def test_no_foreign_cudnn_no_preload(dirs, monkeypatch):
    own, _, other = dirs
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{other}:{own}")
    monkeypatch.setattr(sys, "orig_argv", ["python", "my_script.py"], raising=False)
    monkeypatch.setattr(_cudnn, "_preloaded", [])
    monkeypatch.setattr(_cudnn.ctypes, "CDLL", lambda *a, **k: pytest.fail("preloaded without a foreign cuDNN"))
    _cudnn.on_import()


def test_the_hub_copy_of_the_preload_is_self_contained():
    """modeling_badas3.py runs from the Hub root without the package: its preload imports nothing from badas3 and
    loads the same libraries in the same order."""
    import ast
    import os
    src = open(os.path.join(os.path.dirname(__file__), "..", "badas3", "modeling_badas3.py")).read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_preload_wheel_cudnn")
    body = ast.get_source_segment(src, fn)
    assert "badas3" not in body.split('"""')[-1]
    names = next(n for n in ast.walk(fn) if isinstance(n, ast.Tuple) and len(n.elts) == len(_cudnn.PRELOAD_ORDER))
    assert tuple(e.value for e in names.elts) == _cudnn.PRELOAD_ORDER
    assert src.index("_preload_wheel_cudnn()\n") < src.index("\nimport torch")
