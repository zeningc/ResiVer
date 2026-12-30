"""The examples in the documentation run as shown."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "quickstart.py": "missing     products/sku-104/stock",
    "agent_loop.py": "claim withheld",
    "sqlite_orders.py": "unexpected  orders/",
    "shadow_replicas.py": "rejected with score",
}


@pytest.mark.parametrize(("name", "expected"), EXAMPLES.items())
def test_example(name, expected):
    run = subprocess.run(
        [sys.executable, str(ROOT / "examples" / name)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        check=True,
    )
    assert expected in run.stdout


def test_quickstart_in_the_readme():
    """The first Python block runs and prints the block that follows it."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    code = text.split("```python\n")[1].split("```")[0]
    expected = text.split("```python\n")[1].split("```\n")[2]
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        check=True,
    )
    assert run.stdout == expected
