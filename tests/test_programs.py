import pytest

from resiver import Observation, StateSchema
from resiver.programs import (
    UNDEFINED,
    enumerate_addresses,
    enumerate_expressions,
    evaluate,
    program_cost,
    render_address,
    render_expression,
    resolve,
)
from resiver.state import same_value


def explanations(call):
    for path, (old, new) in call.delta.items():
        for address, binding in enumerate_addresses(call, path):
            for expression in enumerate_expressions(call, path, old, new, binding):
                yield path, new, address, expression


def test_every_enumerated_program_reproduces_its_change(traces):
    """Soundness of the enumeration: executing a program yields the change it was derived from."""
    checked = 0
    for trace in traces[:80]:
        call = trace.observe()
        for path, new, address, expression in explanations(call):
            operators = {step[0] for step in address}
            if "ANY" in operators or (operators & {"POS", "APP"} and expression[0] != "J"):
                continue  # not executable, or the number of positions is unknown
            paths = resolve(call, address, (expression,))
            assert path in paths, (render_address(address), path)
            value = evaluate(call, expression, paths[path], path)
            assert value == new or same_value(value, new), (expression, value, new)
            checked += 1
    assert checked > 1000


def test_missing_operands_are_undefined():
    call = Observation({}, {}, [])
    assert evaluate(call, ("S", "a.x"), None, ("t", "1", "f")) is UNDEFINED
    assert evaluate(call, ("ADD", 1, "C", "2"), None, ("t", "1", "f")) is UNDEFINED
    assert not UNDEFINED


def test_append_and_match_addresses():
    pre = {"t": {"x1y": {"log": [{"id": "e-1"}, {"id": "e-2"}]}}}
    call = Observation({"key": "x1y", "entries": ["e-2", "e-1"]}, pre, [])
    base = (("C", "t"), ("S", "a.key"), ("C", "log"))
    appended = resolve(call, (*base, ("OFF", 0), ("C", "id")))
    assert list(appended) == [("t", "x1y", "log", 2, "id")]
    matched = resolve(call, (*base, ("MATCH", "id", "a.entries[j]"), ("C", "id")))
    assert matched == {
        ("t", "x1y", "log", 1, "id"): frozenset({0}),
        ("t", "x1y", "log", 0, "id"): frozenset({1}),
    }


def test_open_maps_are_replaced_as_a_whole():
    schema = StateSchema(open_maps=frozenset({"options"}), nested_entities=frozenset({"variants"}))
    pre = {
        "products": {"p-1": {"variants": {"v-10": {"options": {"color": "red", "size": "L"}}}}},
        "carts": {"cart-1": {"options": {"color": "blue", "trim": "x"}}},
    }
    changes = [
        (("carts", "cart-1", "options", "color"), "blue", "red"),
        (("carts", "cart-1", "options", "size"), None, "L"),
        (("carts", "cart-1", "options", "trim"), "x", None),
    ]
    call = Observation({"cart_id": "cart-1", "variant_id": "v-10"}, pre, changes, schema)
    address = (("C", "carts"), ("S", "a.cart_id"), ("C", "options"), ("KEY",))
    expression = ("S", "@(a.variant_id).options.{k}")
    values = {
        path[-1]: evaluate(call, expression, binding, path)
        for path, binding in resolve(call, address, (expression,)).items()
    }
    assert values == {"color": "red", "size": "L", "trim": None}


def test_cost_prefers_short_and_direct_programs():
    address = (("C", "t"), ("S", "a.x"), ("C", "f"))
    direct = program_cost(address, ("S", "a.y"))
    assert direct < program_cost(address, ("S", "@(a.x).y"))
    assert direct < program_cost(address, ("C", '"v"'))


@pytest.mark.parametrize(
    ("expression", "text"),
    [
        (("C", '"open"'), '"open"'),
        (("G", "sum(a.n[j])", -1), "-sum(a.n[j])"),
        (("ADD", -1, "S", "a.n"), "old - a.n"),
        (("K", 50, "(a.n-@(a.x).n)"), "50*(a.n-@(a.x).n)"),
        (("NOT",), "not old"),
        (("PUSH", "<new>"), "old ++ [<new>]"),
    ],
)
def test_render_expression(expression, text):
    assert render_expression(expression) == text
