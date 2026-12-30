# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Checks

The same checks run in CI:

```bash
ruff format --check
ruff check
mypy
pytest
```

## Guidelines

- The package depends on NumPy and the standard library only. Integrations that need more belong in an
  example or in a separate package.
- A change to the contract language touches four places: the operator table and the functions
  `enumerate_*`, `evaluate` and `render_*` in `programs.py`, and `docs/contract-language.md`.
  `tests/test_programs.py` checks that every enumerated program reproduces the change it came from.
- Synthesis must stay deterministic. Order candidates explicitly instead of relying on set order.
- Changes to `synthesis.py`, `guards.py`, `facts.py` or `consensus.py` can alter the numbers in
  `benchmarks/results/`. Run the affected experiments and commit the new tables with the change.
- Add a line to `CHANGELOG.md` for anything a user can notice.

## Reporting a wrong contract

Please include the output of `resiver show` for the tool, the residual, and a few recorded calls that
reproduce the problem. `resiver validate` on the same traces helps as well.
