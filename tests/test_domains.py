"""Contracts for tools of very different kinds, learned and checked end to end."""

from __future__ import annotations

import copy
import random
from collections.abc import Callable

import pytest

from resiver import ContractSet, DictBackend, StateSchema, TraceLog, TraceRecorder, learn_contracts

Generator = Callable[[dict, random.Random], tuple[Callable, dict]]


def study(
    state: dict, generate: Generator, calls: int = 300, schema: StateSchema | None = None
) -> tuple[ContractSet, list]:
    """Learn from ``calls`` recorded calls and verify 80 new ones."""
    rng = random.Random(1)
    backend = DictBackend(state, schema)

    def record(count: int) -> TraceLog:
        recorder = TraceRecorder(backend, schema)
        for _ in range(count):
            tool, args = generate(state, rng)
            passed = copy.deepcopy(args)
            recorder.record(
                tool.__name__, args, lambda tool=tool, passed=passed: tool(state, **passed)
            )
        return recorder.log

    contracts = learn_contracts(record(calls), schema)
    residuals = [contracts.verify(t.tool, t.observe(contracts.schema)) for t in record(80)]
    return contracts, [residual.render() for residual in residuals if residual]


def rules(contracts: ContractSet, tool: str) -> set[str]:
    return {rule.render() for rule in contracts[tool].rules}


# -- accounts: one call writes the same field of several records -------------------------------


def transfer(state, source, target, amount):
    state["accounts"][source]["balance"] -= amount
    state["accounts"][target]["balance"] += amount


def payout(state, source, recipients):
    for recipient in recipients:
        state["accounts"][recipient["account"]]["balance"] += recipient["amount"]
    state["accounts"][source]["balance"] -= sum(r["amount"] for r in recipients)


def bank_call(state, rng):
    names = sorted(state["accounts"])
    source, *targets = rng.sample(names, rng.randint(2, 15))
    if rng.random() < 0.5:
        return transfer, {"source": source, "target": targets[0], "amount": rng.randint(1, 500)}
    recipients = [{"account": name, "amount": rng.randint(1, 90)} for name in targets]
    return payout, {"source": source, "recipients": recipients}


def test_accounts():
    accounts = {f"acc-{i}": {"balance": 1000 * i} for i in range(10, 40)}
    contracts, alarms = study({"accounts": accounts}, bank_call, calls=120)
    assert not alarms
    assert rules(contracts, "transfer") == {
        "accounts/{a.source}/balance := old - a.amount",
        "accounts/{a.target}/balance := old + a.amount",
    }
    assert rules(contracts, "payout") == {
        "accounts/{a.source}/balance := old - sum(a.recipients[j].amount)",
        "accounts/{a.recipients[j].account}/balance := old + sum(a.recipients[j].amount)",
    }


# -- profile: maps, sets, flags, counters ------------------------------------------------------


def set_preference(state, user_id, key, value):
    state["users"][user_id]["preferences"][key] = value


def add_tag(state, user_id, tag):
    tags = state["users"][user_id]["tags"]
    if tag not in tags:
        tags.append(tag)


def remove_tag(state, user_id, tag):
    tags = state["users"][user_id]["tags"]
    if tag in tags:
        tags.remove(tag)


def toggle(state, user_id):
    state["users"][user_id]["active"] = not state["users"][user_id]["active"]
    state["users"][user_id]["switches"] += 1


def profile_call(state, rng):
    tool = rng.choice([set_preference, add_tag, remove_tag, toggle])
    args = {"user_id": rng.choice(sorted(state["users"]))}
    if tool is set_preference:
        args |= {
            "key": rng.choice(["theme", "language", "timezone"]),
            "value": f"v{rng.randint(0, 999)}",
        }
    elif tool is not toggle:
        args["tag"] = rng.choice(["vip", "new", "beta", "partner"])
    return tool, args


def test_profile():
    users = {
        f"user-{i}": {
            "preferences": {"theme": "dark", "language": "en", "timezone": "utc"},
            "tags": ["new"],
            "active": True,
            "switches": 0,
        }
        for i in range(12)
    }
    contracts, alarms = study({"users": users}, profile_call)
    assert not alarms
    assert rules(contracts, "add_tag") == {"users/{a.user_id}/tags := old with a.tag"}
    assert rules(contracts, "remove_tag") == {"users/{a.user_id}/tags := old without a.tag"}
    assert rules(contracts, "toggle") == {
        "users/{a.user_id}/active := not old",
        "users/{a.user_id}/switches := old + 1",
    }
    assert "users/{a.user_id}/preferences/theme := a.value  when a.key == 'theme'" in rules(
        contracts, "set_preference"
    )


# -- calendar: lists of records ----------------------------------------------------------------


def book(state, room, attendees):
    name = f"event-{len(state['events']) + 100}"
    people = [{"user": user, "status": "invited"} for user in attendees]
    state["events"][name] = {"room": room, "attendees": people, "size": len(attendees)}


def accept(state, event_id, user):
    for person in state["events"][event_id]["attendees"]:
        if person["user"] == user:
            person["status"] = "accepted"


def note(state, event_id, text):
    state["events"][event_id].setdefault("notes", []).append({"text": text, "pinned": False})


def clear(state, event_id):
    state["events"][event_id].update(attendees=[], size=0)


def calendar_call(state, rng):
    booked = [name for name, event in state["events"].items() if event["attendees"]]
    tool = rng.choice([book, accept, accept, note, clear]) if len(booked) > 5 else book
    if tool is book:
        people = rng.sample([f"user-{i}" for i in range(10)], rng.randint(1, 5))
        return tool, {"room": rng.choice(["room-10", "room-11"]), "attendees": people}
    event = rng.choice(booked)
    args = {"event_id": event}
    if tool is accept:
        args["user"] = rng.choice(state["events"][event]["attendees"])["user"]
    elif tool is note:
        args["text"] = f"text {rng.randint(0, 999)}"
    return tool, args


def test_calendar():
    contracts, alarms = study({"events": {}}, calendar_call)
    assert not alarms
    assert rules(contracts, "accept") == {
        'events/{a.event_id}/attendees[user = a.user]/status := "accepted"'
    }
    assert 'events/<new>/attendees[j]/status := "invited"  for each a.attendees[j]' in rules(
        contracts, "book"
    )
    assert rules(contracts, "clear") == {
        "events/{a.event_id}/attendees/<len> := 0",
        "events/{a.event_id}/size := 0",
    }


# -- documents: caller-supplied identifiers, deletion, moves between collections ---------------


def create(state, name, title, pages):
    state["drafts"][name] = {"title": title, "pages": pages}


def publish(state, name):
    state["published"][name] = {**state["drafts"].pop(name), "version": 1}


def document_call(state, rng):
    if len(state["drafts"]) < 4 or rng.random() < 0.5:
        args = {"title": rng.choice("abcdef") * 4, "pages": rng.randint(1, 50)}
        return create, {"name": f"doc-{rng.randint(0, 10**6)}", **args}
    return publish, {"name": rng.choice(sorted(state["drafts"]))}


def test_documents():
    contracts, alarms = study({"drafts": {}, "published": {}}, document_call, calls=150)
    assert not alarms
    assert rules(contracts, "create") == {
        "drafts/{a.name}/title := a.title",
        "drafts/{a.name}/pages := a.pages",
    }
    assert {
        "drafts/{a.name}/title := <absent>",
        "published/{a.name}/title := @(a.name).title",
    } <= rules(contracts, "publish")


# -- warehouse: integer keys --------------------------------------------------------------------


def order(state, customer_id, lines):
    number = len(state["orders"]) + 1
    total = sum(state["stock"][line["sku"]]["price"] * line["quantity"] for line in lines)
    state["orders"][number] = {"customer_id": customer_id, "status": "open", "history": []}
    state["customers"][customer_id]["spent"] += total
    for line in lines:
        state["stock"][line["sku"]]["quantity"] -= line["quantity"]


def ship(state, order_id, carrier):
    record = state["orders"][order_id]
    record["status"] = "shipped"
    record["history"].append({"event": "shipped", "carrier": carrier})


def warehouse_call(state, rng):
    pending = [number for number, record in state["orders"].items() if record["status"] == "open"]
    if pending and rng.random() < 0.5:
        return ship, {"order_id": rng.choice(pending), "carrier": rng.choice(["dhl", "ups"])}
    skus = rng.sample(sorted(state["stock"]), rng.randint(1, 3))
    lines = [{"sku": sku, "quantity": rng.randint(1, 4)} for sku in skus]
    return order, {"customer_id": rng.randint(1, 5), "lines": lines}


def test_warehouse():
    state = {
        "orders": {},
        "stock": {f"sku-{i}": {"quantity": 900, "price": 3 * i + 1} for i in range(1, 9)},
        "customers": {i: {"spent": 0} for i in range(1, 6)},
    }
    schema = StateSchema(references={"order_id": "orders", "customer_id": "customers"})
    contracts, alarms = study(state, warehouse_call, calls=200, schema=schema)
    assert not alarms
    assert (
        "customers/{a.customer_id}/spent := old + sum(a.lines[j].quantity*@(a.lines[j].sku).price)"
        in rules(contracts, "order")
    )
    assert "orders/{a.order_id}/history[end+j]/carrier := a.carrier" in rules(contracts, "ship")


@pytest.mark.parametrize("key", ["9", 9])
def test_dict_backend_accepts_integer_keys(key):
    backend = DictBackend({"orders": {key: {"status": "open"}}})
    assert backend.find("9") == [("orders", "9")]
    assert backend.keys() == {("orders", "9")}
    backend.apply([(("orders", "9", "status"), "open", "shipped")])
    assert backend.state == {"orders": {key: {"status": "shipped"}}}
