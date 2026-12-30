import random

import pytest

from resiver import Fault, FaultInjector, Observation, SynthesisConfig, learn_contracts, synthesise


def rules(contract):
    return {line.strip() for line in contract.render().splitlines()[1:]}


def test_recovers_the_tools_of_the_shop(contracts):
    assert rules(contracts["change_address"]) == {"orders/{a.order_id}/address := a.address"}
    assert rules(contracts["cancel_order"]) == {
        'orders/{a.order_id}/status := "cancelled"',
        "orders/{a.order_id}/cancel_reason := a.reason",
        "users/{@(a.order_id).user_id}/credit := old + @(a.order_id).total",
        "products/{@(a.order_id).items[j].sku}/stock := old + sum(@(a.order_id).items[j].quantity)",
    }
    assert (
        "orders/<new>/total := sum(a.items[j].quantity*@(a.items[j].sku).price)"
        in contracts["place_order"].render()
    )


def test_learning_is_deterministic(traces, contracts):
    assert learn_contracts(traces).to_dict() == contracts.to_dict()


def test_tolerates_faulty_calls_in_the_traces(traces, contracts):
    injector = FaultInjector(traces)
    rng = random.Random(0)
    polluted = []
    for trace in traces:
        changes = injector.inject(trace, Fault.LOST, rng) if rng.random() < 0.03 else None
        polluted.append(
            trace if changes is None else type(trace)(trace.tool, trace.args, trace.pre, changes)
        )
    learned = learn_contracts(polluted, contracts.schema)
    for contract in learned:
        assert rules(contract) == rules(contracts[contract.tool])


def calls(count, effect, argument=lambda i: i % 7, record=None):
    """Calls of a tool that maps an argument and a record to changed fields."""
    result = []
    for i in range(count):
        key, before = f"rec-{i}", {"n": i * 3 % 11, "kind": "ab"[i % 2], "flag": i % 3 == 0}
        before.update(record(i) if record else {})
        args = {"key": key, "x": argument(i)}
        changes = [(("t", key, f), before.get(f), v) for f, v in effect(args, before).items()]
        result.append(Observation(args, {"t": {key: before}}, [c for c in changes if c[1] != c[2]]))
    return result


def test_branch_on_a_record_field():
    def effect(args, record):
        return {"out": record["n"] if record["kind"] == "a" else args["x"] + 100}

    contract = synthesise("f", calls(60, effect, argument=lambda i: i * 5 % 13 + 20))
    out = next(rule for rule in contract.rules if rule.skeleton[-1] == "out")
    assert out.opaque or out.branch is not None

    def simple(args, record):
        return {"out": args["x"] if record["kind"] == "a" else record["n"]}

    contract = synthesise("f", calls(60, simple, argument=lambda i: i * 5 % 13 + 20))
    out = next(rule for rule in contract.rules if rule.skeleton[-1] == "out")
    assert out.branch is not None
    assert "kind" in out.render()


def test_guard_on_a_conditional_write():
    def effect(args, record):
        return {"seen": args["x"]} if record["flag"] else {}

    contract = synthesise("f", calls(60, effect, argument=lambda i: 20 + i))
    (rule,) = contract.rules
    assert rule.guard is not None
    assert "flag" in rule.guard.render()
    test_calls = calls(12, effect, argument=lambda i: 90 + i)
    assert not any(contract.verify(call) for call in test_calls)


def test_unexplained_values_are_opaque():
    rng = random.Random(0)
    contract = synthesise("f", calls(40, lambda args, record: {"token": rng.getrandbits(64)}))
    (rule,) = contract.rules
    assert rule.opaque and rule.domain is None
    missing = calls(1, lambda args, record: {})[0]
    assert [item.kind.value for item in contract.verify(missing)] == ["missing"]


def test_ignored_arguments_are_reported():
    contract = synthesise("f", calls(40, lambda args, record: {"done": "yes"}))
    assert contract.ignored_arguments == ("x",)


def test_stratified_support_recovers_the_per_element_effect():
    """A tool that writes the first price to every element is only correct for single elements."""
    rng = random.Random(1)

    def observe(size):
        skus = [f"sku-{rng.randint(100, 999)}" for _ in range(size)]
        pre = {("products", sku): {"price": rng.randint(1, 10**6)} for sku in skus}
        pre[("carts", "cart-1")] = {"lines": [{"sku": f"old-{i}", "price": 0} for i in range(size)]}
        first = pre[("products", skus[0])]["price"]
        changes = []
        for i, sku in enumerate(skus):
            changes.append((("carts", "cart-1", "lines", i, "sku"), f"old-{i}", sku))
            changes.append((("carts", "cart-1", "lines", i, "price"), 0, first))
        args = {"cart_id": "cart-1", "old": [f"old-{i}" for i in range(size)], "new": skus}
        return Observation(args, pre, changes)

    sample = [observe(rng.choice([1, 1, 2, 3])) for _ in range(80)]
    contract = synthesise("replace", sample)
    price = next(rule for rule in contract.rules if rule.skeleton[-1] == "price")
    assert price.stratified
    assert not contract.verify(observe(1))
    assert contract.verify(observe(3))

    plain = synthesise("replace", sample, SynthesisConfig(stratified=False))
    assert not any(rule.stratified for rule in plain.rules)


def test_unary_mode_only_uses_arguments_and_constants(traces):
    learned = learn_contracts(traces, config=SynthesisConfig(relational=False))
    names = {name for contract in learned for rule in contract.rules for name in rule.names()}
    values = [e for c in learned for rule in c.rules for e in rule.expressions]
    assert all("@" not in str(expression) for expression in values)
    assert any(name.startswith("a.") for name in names)


@pytest.mark.parametrize("count", [0, 5])
def test_tools_with_few_calls_get_no_contract(traces, count):
    assert len(learn_contracts(traces[:count])) == 0
