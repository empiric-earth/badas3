"""The Hub copy of modeling_badas3.py (trust_remote_code) must only import files the model repo carries at its root.

transformers scans the file's source for relative imports (any `from .x import` line, indented or not) and refuses to
load unless every one exists next to it. The root carries only modeling_badas3.py and configuration_badas3.py
(scripts/push_hf.py SHIMS), so any other relative import, even a lazy one inside a function, breaks
AutoModel.from_pretrained(..., trust_remote_code=True)."""
from pathlib import Path

from transformers.dynamic_module_utils import get_relative_imports

ROOT = Path(__file__).resolve().parents[1] / "badas3"
SHIPPED_AT_ROOT = {"configuration_badas3"}


def test_hub_modeling_file_imports_only_root_shims():
    assert set(get_relative_imports(str(ROOT / "modeling_badas3.py"))) <= SHIPPED_AT_ROOT


def test_hub_configuration_file_has_no_relative_imports():
    assert set(get_relative_imports(str(ROOT / "configuration_badas3.py"))) == set()
