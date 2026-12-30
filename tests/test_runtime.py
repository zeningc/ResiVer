import asyncio
import copy

import pytest
from shop import RegressedShop, Shop

from resiver import DictBackend, SilentFailure, StateGuard, VisibilityDeadline


class Clock:
    def __init__(self):
        self.now = 0.0
        self.waits = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


class DelayedBackend(DictBackend):
    """Shows ``visible`` until ``ready_at`` and the live state afterwards."""

    def __init__(self, state, clock, ready_at):
        super().__init__(state)
        self.visible, self.clock, self.ready_at = copy.deepcopy(state), clock, ready_at

    def read(self, key):
        source = self.state if self.clock() >= self.ready_at else self.visible
        return copy.deepcopy(source.get(key[0], {}).get(key[1]))


def order_ids(state):
    return list(state["orders"])


def test_deferred_mode_verifies_on_settle(contracts, state):
    guard = StateGuard(contracts, DictBackend(state))
    guard.wrap(Shop(state).change_address)(order_ids(state)[0], "1 Oak Street")
    assert len(guard.pending) == 1 and not guard.history
    (report,) = guard.settle()
    assert report.ok
    assert report.render().endswith("verified")
    assert not guard.pending and guard.settle() == []


def test_lost_write_is_reported_and_can_be_repaired(contracts, state):
    backend = DictBackend(state)
    guard = StateGuard(contracts, backend, mode="immediate")
    order = order_ids(state)[0]
    guard.wrap(RegressedShop(state).change_address)(order_id=order, address="1 Oak Street")
    (report,) = guard.history
    assert not report.ok
    assert "expected '1 Oak Street'" in report.render()
    backend.apply(report.corrections)
    assert state["orders"][order]["address"] == "1 Oak Street"


def test_partial_restock_is_repaired(contracts, state):
    correct = copy.deepcopy(state)
    order = order_ids(state)[1]
    Shop(correct).cancel_order(order, "no longer needed")
    backend = DictBackend(state)
    guard = StateGuard(contracts, backend, mode="immediate")
    guard.execute(
        "cancel_order",
        {"order_id": order, "reason": "no longer needed"},
        RegressedShop(state).cancel_order,
    )
    backend.apply(guard.history[0].corrections)
    assert state == correct


def test_side_effect_is_rolled_back_by_the_corrections(contracts, state):
    backend, order = DictBackend(state), order_ids(state)[0]

    def change_address(order_id, address):
        state["orders"][order_id].update(address=address, status="shipped")

    guard = StateGuard(contracts, backend, mode="immediate")
    guard.wrap(change_address)(order_id=order, address="2 Oak Street")
    assert [item.kind.value for item in guard.history[0].residual] == ["unexpected"]
    backend.apply(guard.history[0].corrections)
    assert state["orders"][order]["status"] == "placed"


def test_removed_list_elements_are_restored(contracts, state):
    backend, order = DictBackend(state), order_ids(state)[0]
    items = copy.deepcopy(state["orders"][order]["items"])

    def change_address(order_id, address):
        state["orders"][order_id]["address"] = address
        del state["orders"][order_id]["items"][1:]

    guard = StateGuard(contracts, backend, mode="immediate")
    guard.wrap(change_address)(order_id=order, address="2 Oak Street")
    assert not guard.history[0].ok
    backend.apply(guard.history[0].corrections)
    assert state["orders"][order]["items"] == items


def test_exhaustive_probe_finds_changes_outside_the_neighbourhood(contracts, state):
    first, second, _ = order_ids(state)

    def change_address(order_id, address):
        state["orders"][order_id]["address"] = address
        state["orders"][second]["address"] = address

    for exhaustive in (False, True):
        guard = StateGuard(contracts, DictBackend(state), mode="immediate", exhaustive=exhaustive)
        guard.wrap(change_address)(order_id=first, address=f"{exhaustive} Street")
        assert guard.history[0].ok is not exhaustive


def test_later_write_settles_earlier_one_first(contracts, state):
    """Without this, the second write would hide that the first one was lost."""
    order = order_ids(state)[0]
    guard = StateGuard(contracts, DictBackend(state))
    guard.wrap(RegressedShop(state).change_address)(order_id=order, address="1 Oak Street")
    guard.wrap(Shop(state).change_address)(order_id=order, address="2 Oak Street")
    assert len(guard.pending) == 1
    first, second = guard.settle()
    assert not first.ok and first.args["address"] == "1 Oak Street"
    assert second.ok


def test_failures_can_raise_or_call_back(contracts, state):
    order, broken = order_ids(state)[0], RegressedShop(state)
    guard = StateGuard(contracts, DictBackend(state), mode="immediate", on_failure="raise")
    with pytest.raises(SilentFailure) as caught:
        guard.wrap(broken.change_address)(order_id=order, address="1 Oak Street")
    assert caught.value.reports[0].tool == "change_address"

    seen = []
    guard = StateGuard(contracts, DictBackend(state), on_failure=seen.append)
    guard.wrap(broken.change_address)(order_id=order, address="1 Oak Street")
    assert not seen
    guard.settle()
    assert len(seen) == 1


def test_reported_errors_must_not_change_the_state(contracts, state):
    order = order_ids(state)[0]

    def change_address(order_id, address):
        state["orders"][order_id]["address"] = address
        raise RuntimeError("timeout")

    guard = StateGuard(contracts, DictBackend(state), mode="immediate")
    with pytest.raises(RuntimeError, match="timeout"):
        guard.wrap(change_address)(order_id=order, address="1 Oak Street")
    assert not guard.history[0].ok

    guard = StateGuard(
        contracts,
        DictBackend(state),
        mode="immediate",
        is_error=lambda r: str(r).startswith("Error"),
    )
    guard.execute(
        "change_address", {"order_id": order, "address": "x"}, lambda **_: "Error: no such order"
    )
    assert guard.history[0].ok


def test_calls_without_contract_pass_through(contracts, state):
    guard = StateGuard(contracts, DictBackend(state))
    assert (
        guard.execute("get_order", {"order_id": "order-1001"}, lambda order_id: order_id)
        == "order-1001"
    )
    assert guard.probe.reads == 0 and guard.settle() == []


def test_slow_replication_is_not_an_alarm(contracts, state):
    clock = Clock()
    guard = StateGuard(
        contracts,
        DelayedBackend(state, clock, ready_at=0.7),
        deadline=VisibilityDeadline(1.0, first=0.1),
        clock=clock,
        sleep=clock.sleep,
    )
    guard.wrap(Shop(state).change_address)(order_id=order_ids(state)[0], address="1 Oak Street")
    (report,) = guard.settle()
    assert report.ok and report.rounds == 4
    assert clock.now == pytest.approx(0.7)


def test_deadline_ends_the_wait_for_a_lost_write(contracts, state):
    clock = Clock()
    guard = StateGuard(
        contracts,
        DictBackend(state),
        deadline=VisibilityDeadline(1.0, first=0.1),
        clock=clock,
        sleep=clock.sleep,
    )
    guard.wrap(RegressedShop(state).change_address)(
        order_id=order_ids(state)[0], address="1 Oak St"
    )
    (report,) = guard.settle()
    assert not report.ok
    assert clock.now == pytest.approx(1.0)


def test_coroutine_tools(contracts, state):
    async def change_address(order_id, address):
        await asyncio.sleep(0)
        return Shop(state).change_address(order_id, address)

    guard = StateGuard(contracts, DictBackend(state))
    wrapped = guard.wrap(change_address)
    result = asyncio.run(wrapped(order_id=order_ids(state)[0], address="1 Oak Street"))
    assert result == {"status": "success"}
    assert guard.settle()[0].ok


def test_unknown_mode_is_rejected(contracts, state):
    with pytest.raises(ValueError, match="unknown mode"):
        StateGuard(contracts, DictBackend(state), mode="sometimes")
