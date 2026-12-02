"""The package version string must match the version the package is built and shipped as.

3.2.0 shipped with `badas3.__version__ == "3.1.0"`, so anything logging the model version from the
package (provenance in a serving log, an eval ledger) recorded the wrong release."""
import os
import re

import pytest

import badas3

PYPROJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(badas3.__file__))), "pyproject.toml")


@pytest.mark.skipif(not os.path.exists(PYPROJECT), reason="no pyproject.toml beside the package (installed wheel)")
def test_dunder_version_matches_pyproject():
    m = re.search(r'^version\s*=\s*"([^"]+)"', open(PYPROJECT).read(), re.M)
    assert m, "no version in pyproject.toml"
    assert badas3.__version__ == m.group(1), (
        f'badas3.__version__ is "{badas3.__version__}" but pyproject.toml declares "{m.group(1)}"')
