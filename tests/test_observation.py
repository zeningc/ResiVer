from resiver import Observation, StateSchema
from resiver.state import LENGTH, NEW


def test_generated_identifiers_are_masked_in_paths_and_values():
    pre = {"users": {"user-1": {"orders": ["order-10"]}}}
    changes = [
        (("orders", "order-11", "user_id"), None, "user-1"),
        (("users", "user-1", "orders"), ["order-10"], ["order-10", "order-11"]),
    ]
    call = Observation({"user_id": "user-1"}, pre, changes)
    assert call.delta == {
        ("orders", NEW, "user_id"): (None, "user-1"),
        ("users", "user-1", "orders"): (["order-10"], ["order-10", NEW]),
    }


def test_identifiers_supplied_by_the_call_are_not_masked():
    call = Observation({"user_id": "user-9"}, {}, [(("users", "user-9", "name"), None, "Ada")])
    assert ("users", "user-9", "name") in call.delta


def test_integer_identifiers_are_only_masked_where_a_field_refers_to_them():
    schema = StateSchema(references={"order_id": "orders"})
    changes = [
        (("orders", "5", "quantity"), None, 5),
        (("payments", "5", "order_id"), None, 5),
        (("products", "5", "stock"), 9, 4),
    ]
    call = Observation({"quantity": 5}, {"products": {"5": {"stock": 9}}}, changes, schema)
    assert call.delta[("orders", NEW, "quantity")] == (None, 5)
    assert call.delta[("payments", NEW, "order_id")] == (None, NEW)
    assert call.delta[("products", "5", "stock")] == (9, 4)


def test_removed_list_tail_becomes_one_length_change():
    items = [{"a": 1, "b": 1}, {"a": 2, "b": 2}, {"a": 3, "b": 3}]
    changes = [
        (("t", "x1y", "items", 1, "a"), 2, None),
        (("t", "x1y", "items", 1, "b"), 2, None),
        (("t", "x1y", "items", 2, "a"), 3, None),
        (("t", "x1y", "items", 2, "b"), 3, None),
    ]
    call = Observation({}, {"t": {"x1y": {"items": items}}}, changes)
    assert call.delta == {("t", "x1y", "items", LENGTH): (3, 1)}


def test_changes_between_absent_and_empty_are_dropped():
    changes = [(("t", "x1y", "a"), None, []), (("t", "x1y", "b"), {}, None)]
    assert Observation({}, {"t": {"x1y": {"b": {}}}}, changes).is_empty


def test_with_changes_shares_call_and_updates_post_facts():
    pre = {"t": {"x1y": {"log": [{"v": 1}]}}}
    call = Observation({"k": "x1y"}, pre, [(("t", "x1y", "log", 1, "v"), None, 2)])
    other = call.with_changes([(("t", "x1y", "log", 1, "v"), None, 5)])
    assert call.facts.series["p.t.log[j].v"] == [1, 2]
    assert other.facts.series["p.t.log[j].v"] == [1, 5]
    assert other.args is call.args
