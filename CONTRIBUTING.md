# Contributing

Thanks for your interest in BADAS-3.0. Bug reports, documentation fixes and pull requests are welcome.

## Development setup

```bash
git clone https://github.com/empiric-earth/badas3.git
cd badas3
python -m venv .venv && . .venv/bin/activate
pip install -e ".[all]"
python -m pytest tests -q          # CPU, about two minutes, no weights needed
```

Tests that need a GPU, the model weights or a benchmark snapshot skip with a message that says what they need.
Set `BADAS3_MODEL` to a local copy of `empiricearth/badas-3.0` to run the loading tests against the real weights.

## Pull requests

- One change per pull request, with a test when behaviour changes.
- Keep the numerics: the model, processor and assembler are bit-exact with the code that produced the published
  benchmark numbers. A change that moves outputs needs a note in `CHANGELOG.md` and a re-run of the affected checks.
- Run `python -m pytest tests -q` before opening the pull request; CI runs the same suite on Python 3.10 to 3.12.

By contributing you agree that your contribution is licensed under the Apache License 2.0 (see `LICENSE`).

## Reporting security issues

Please do not open public issues for security problems; see [SECURITY.md](SECURITY.md).
