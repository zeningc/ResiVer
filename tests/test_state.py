import copy
import random

import pytest

from resiver.state import (
    LENGTH,
    Change,
    apply_changes,
    as_entities,
    as_state,
    diff_records,
    diff_states,
    flatten,
    lookup,
    named_leaves,
    same_value,
    value_key,
)


def test_flatten_addresses_every_leaf():
    record = {"a": 1, "b": {"c": [1, 2]}, "d": [{"e": 2}, {"e": 3}], "f": {}}
    assert flatten(record) == {
        ("a",): 1,
        ("b", "c"): [1, 2],
        ("d", 0, "e"): 2,
        ("d", 1, "e"): 3,
        ("f",): {},
    }


def test_diff_records_reports_added_changed_and_removed_leaves():
    changes = diff_records({"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 4}, ("t", "x"))
    assert set(changes) == {Change(("t", "x", "b"), 2, 3), Change(("t", "x", "c"), None, 4)}
    assert diff_records({"a": 1}, None) == [Change(("a",), 1, None)]


def test_states_convert_between_nested_and_flat_form():
    state = {"users": {"u1": {"n": 1}}, "orders": {7: {"n": 2}}}
    entities = as_entities(state)
    assert entities == {("users", "u1"): {"n": 1}, ("orders", "7"): {"n": 2}}
    assert as_entities(entities) == entities
    assert as_state(entities) == {"users": {"u1": {"n": 1}}, "orders": {"7": {"n": 2}}}


def random_record(rng: random.Random, depth: int = 0):
    kinds = ["int", "text", "scalars"] + (["dict", "records"] if depth < 2 else [])
    kind = rng.choice(kinds)
    if kind == "int":
        return rng.randint(0, 5)
    if kind == "text":
        return rng.choice("abc")
    if kind == "scalars":
        return [rng.randint(0, 3) for _ in range(rng.randint(1, 3))]
    if kind == "records":
        return [{"x": rng.randint(0, 3), "y": rng.choice("ab")} for _ in range(rng.randint(1, 3))]
    return {name: random_record(rng, depth + 1) for name in rng.sample("pqrs", rng.randint(1, 3))}


@pytest.mark.parametrize("seed", range(200))
def test_applying_a_diff_reproduces_the_target(seed):
    rng = random.Random(seed)
    names = ["1", "2", "3"]
    before = {"t": {name: {"k": 0, "v": random_record(rng)} for name in rng.sample(names, 2)}}
    after = {"t": {name: {"k": 0, "v": random_record(rng)} for name in rng.sample(names, 2)}}
    snapshot = copy.deepcopy(before)
    result = apply_changes(as_entities(before), diff_states(before, after))
    assert as_state(result) == after
    assert before == snapshot


def test_changes_of_absent_containers_are_ignored():
    entities = {("t", "1"): {"v": 1}}
    changes = [Change(("t", "2", "v"), 1, None), Change(("t", "1", "x", 0, "y"), 1, None)]
    assert apply_changes(entities, changes) == entities


def test_length_changes_cut_the_list():
    entities = {("t", "1"): {"v": [{"a": 1}, {"a": 2}, {"a": 3}]}}
    result = apply_changes(entities, [Change(("t", "1", "v", LENGTH), 3, 1)])
    assert result == {("t", "1"): {"v": [{"a": 1}]}}


def test_lookup_returns_none_for_missing_paths():
    entities = {("t", "1"): {"a": [{"b": 5}]}}
    assert lookup(entities, ("t", "1", "a", 0, "b")) == 5
    assert lookup(entities, ("t", "1", "a", 3, "b")) is None
    assert lookup(entities, ("t", "2", "a")) is None


def test_value_comparison_is_type_aware_and_tolerant():
    assert same_value(10, 10.004)
    assert not same_value(10, 10.01)
    assert not same_value(1, True)
    assert not same_value("1", 1)
    assert value_key(2) == value_key(2.0)
    assert value_key(1) != value_key(True)


def test_named_leaves_carry_field_names():
    leaves = list(named_leaves({"order_id": 3, "items": [{"sku": "x"}]}))
    assert ("order_id", 3) in leaves
    assert ("sku", "x") in leaves
    assert (None, "items") in leaves
