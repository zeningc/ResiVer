import random

import pytest

from resiver import Fault, FaultInjector, Trace


@pytest.fixture
def trace():
    pre = {
        ("accounts", "acc-1"): {"owner": "x", "balance": 100, "log": [{"kind": "open", "sum": 0}]},
        ("accounts", "acc-2"): {"owner": "y", "balance": 50, "log": []},
    }
    changes = [
        (("accounts", "acc-1", "balance"), 100, 70),
        (("accounts", "acc-1", "log", 1, "kind"), None, "withdraw"),
        (("accounts", "acc-1", "log", 1, "sum"), None, 30),
    ]
    return Trace("withdraw", {"account_id": "acc-1", "sum": 30}, pre, changes)


def inject(trace, fault, seed=0):
    return FaultInjector([trace]).inject(trace, fault, random.Random(seed))


def test_lost(trace):
    assert inject(trace, Fault.LOST) == []


def test_partial_drops_one_field_group(trace):
    fields = {change.path[2] for change in inject(trace, Fault.PARTIAL)}
    assert len(fields) == 1


def test_ignored_argument_drops_the_copied_value(trace):
    faulty = inject(trace, Fault.IGNORED_ARGUMENT)
    assert [change.path[-1] for change in faulty] == ["balance", "kind"]


def test_wrong_value_changes_exactly_one_value(trace):
    faulty = inject(trace, Fault.WRONG_VALUE)
    assert sum(a != b for a, b in zip(faulty, trace.changes)) == 1


def test_wrong_target_moves_the_changes(trace):
    assert {change.path[1] for change in inject(trace, Fault.WRONG_TARGET)} == {"acc-2"}


def test_duplicate_repeats_appends_and_increments(trace):
    faulty = {change.path: change.new for change in inject(trace, Fault.DUPLICATE)}
    assert faulty[("accounts", "acc-1", "balance")] == 40
    assert faulty[("accounts", "acc-1", "log", 2, "sum")] == 30


def test_collateral_adds_one_change(trace):
    faulty = inject(trace, Fault.COLLATERAL)
    assert len(faulty) == len(trace.changes) + 1


def test_calls_without_effect_cannot_be_corrupted(trace):
    empty = Trace(trace.tool, trace.args, trace.pre, [])
    assert all(
        FaultInjector([trace]).inject(empty, fault, random.Random(0)) is None for fault in Fault
    )
