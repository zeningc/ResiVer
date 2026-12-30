import random

import pytest
from conftest import record_calls

from resiver import ContractSet, Fault, FaultInjector, Kind, Residual
from resiver.residual import compare, summarise


@pytest.fixture(scope="module")
def held_out():
    return record_calls(120, seed=5)[1]


def test_clean_calls_have_empty_residuals(contracts, held_out):
    for trace in held_out:
        residual = contracts.verify(trace.tool, trace.observe(contracts.schema))
        assert not residual, residual.render()


@pytest.mark.parametrize("fault", list(Fault))
def test_injected_faults_are_flagged(contracts, held_out, fault):
    injector, rng = FaultInjector(held_out, contracts.schema), random.Random(0)
    flagged = total = 0
    for trace in held_out:
        changes = injector.inject(trace, fault, rng)
        call = trace.observe(contracts.schema)
        if changes is None or call.with_changes(changes).delta == call.delta:
            continue
        total += 1
        flagged += bool(contracts.verify(trace.tool, call.with_changes(changes)))
    assert total > 20
    assert flagged == total


def test_expected_delta_equals_the_observed_one(contracts, held_out):
    for trace in held_out[:40]:
        call = trace.observe(contracts.schema)
        assert not compare(call.delta, contracts[trace.tool].expected(call))


def test_saved_contracts_behave_identically(contracts, held_out, tmp_path):
    contracts.save(tmp_path / "contracts.json")
    loaded = ContractSet.load(tmp_path / "contracts.json")
    assert loaded.to_dict() == contracts.to_dict()
    injector, rng = FaultInjector(held_out, contracts.schema), random.Random(1)
    for trace in held_out[:40]:
        call = trace.observe(contracts.schema)
        faulty = call.with_changes(injector.inject(trace, Fault.WRONG_VALUE, rng) or [])
        assert loaded.verify(trace.tool, faulty) == contracts.verify(trace.tool, faulty)


def test_unknown_format_is_rejected():
    with pytest.raises(ValueError, match="unsupported contract format"):
        ContractSet.from_dict({"format": 99})


def test_tools_without_contract_are_not_covered(contracts, held_out):
    residual = contracts.verify("teleport", held_out[0].observe())
    assert not residual.covered
    assert not residual
    assert residual.render() == "teleport: no contract"


def test_residual_kinds_and_summary():
    observed = {("t", "1", "a"): (0, 1), ("t", "1", "b"): (0, 2)}
    reference = {("t", "1", "a"): (0, 5), ("t", "1", "c"): (0, 3)}
    residual = Residual("f", tuple(compare(observed, reference)))
    assert residual.kinds == {Kind.MISSING, Kind.MISMATCH, Kind.UNEXPECTED}
    assert residual.of_kind("missing")[0].path == ("t", "1", "c")
    assert len(residual) == 3
    assert summarise([residual, Residual("f")])["f"] == {
        "calls": 2,
        "flagged": 1,
        "missing": 1,
        "mismatch": 1,
        "unexpected": 1,
    }
