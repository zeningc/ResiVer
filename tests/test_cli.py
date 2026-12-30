import json

import pytest

from resiver import Trace, TraceLog
from resiver.cli import main


@pytest.fixture
def files(traces, tmp_path):
    traces.save(tmp_path / "traces.jsonl")
    assert (
        main(["learn", str(tmp_path / "traces.jsonl"), "-o", str(tmp_path / "contracts.json")]) == 0
    )
    return tmp_path


def test_show(files, capsys):
    assert main(["show", str(files / "contracts.json"), "change_address"]) == 0
    assert "orders/{a.order_id}/address := a.address" in capsys.readouterr().out
    assert main(["show", str(files / "contracts.json"), "teleport"]) == 2


def test_check_uses_the_exit_status(files, traces, capsys):
    contracts = str(files / "contracts.json")
    assert main(["check", contracts, str(files / "traces.jsonl")]) == 0
    trace = next(trace for trace in traces if trace.tool == "change_address")
    TraceLog([Trace(trace.tool, trace.args, trace.pre, [])]).save(files / "bad.jsonl")
    capsys.readouterr()
    assert main(["check", contracts, str(files / "bad.jsonl")]) == 1
    assert "missing" in capsys.readouterr().out
    assert main(["check", contracts, str(files / "bad.jsonl"), "--json"]) == 1
    (line,) = capsys.readouterr().out.splitlines()
    assert json.loads(line)["discrepancies"][0]["kind"] == "missing"


def test_validate_and_audit(files, capsys):
    assert main(["validate", str(files / "traces.jsonl")]) == 0
    assert "0.0%" in capsys.readouterr().out
    assert main(["audit", str(files / "traces.jsonl")]) == 0
    assert "address" in capsys.readouterr().out


def test_missing_file(capsys):
    assert main(["show", "does-not-exist.json"]) == 2
    assert "does-not-exist.json" in capsys.readouterr().err
