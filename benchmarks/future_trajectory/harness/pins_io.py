"""pins.json, plus the operator block when this checkout has it.

The operator block (the private dataset repo, its tag and commit) lives in pins.operator.json, which the public export
leaves out. load_pins() merges it back under "operator" when the file exists; operator() is what operator-only code calls:
it returns the block or stops with a message."""
import json
from pathlib import Path

OPERATOR_FILE = "pins.operator.json"


def load_pins(harness):
    harness = Path(harness)
    pins = json.loads((harness / "pins.json").read_text())
    f = harness / OPERATOR_FILE
    if f.is_file():
        pins["operator"] = json.loads(f.read_text())["operator"]
    return pins


def operator(pins):
    block = pins.get("operator")
    if block is None:
        raise SystemExit(f"this checkout has no harness/{OPERATOR_FILE}: the operator path needs the private repo's pins, "
                         "which are not part of the public repo")
    return block
