from resiver import StateSchema
from resiver.state import NEW


def test_identifier_heuristic():
    schema = StateSchema()
    assert schema.is_identifier("order-1042")
    assert schema.is_identifier("#W123")
    assert not schema.is_identifier("address")
    assert not schema.is_identifier("line1")
    assert not schema.is_identifier("a1")


def test_identifier_pattern_replaces_the_heuristic():
    schema = StateSchema(identifier_pattern=r"[A-Z]{6}")
    assert schema.is_identifier("QXJWEE")
    assert not schema.is_identifier("order-1042")


def test_skeleton_generalises_identifiers_positions_and_open_keys():
    schema = StateSchema(open_maps=frozenset({"options"}))
    path = ("orders", "o-17", "items", 2, "options", "color")
    assert schema.skeleton(path) == ("orders", "*", "items", "*", "options", "*")
    assert schema.skeleton(("orders", NEW, "total")) == ("orders", NEW, "total")


def test_infer_finds_open_maps_nested_entities_and_references():
    options = [{"color": "red"}, {"size": "L"}, {"material": "wool"}]
    states = [
        {
            "products": {
                f"p-{i}00": {"variants": {f"v-{i}{k}0": {"options": options[k]} for k in range(3)}}
            },
            "users": {"7": {"address": {"city": "x", "zip": "y"}}},
            "orders": {"9": {"user_id": 7, "shop_id": 1}},
        }
        for i in range(6)
    ]
    schema = StateSchema.infer(states)
    assert schema.open_maps == {"options"}
    assert schema.nested_entities == {"variants"}
    assert schema.references == {"user_id": "users"}


def test_infer_keeps_given_hints():
    base = StateSchema(static_collections=frozenset({"products"}), references={"owner_id": "users"})
    schema = StateSchema.infer([{"users": {"1": {"a": 1}}}], base)
    assert schema.static_collections == {"products"}
    assert schema.references == {"owner_id": "users"}


def test_shared_keys_are_not_nested_entities():
    states = [{"flights": {f"F{i}00": {"dates": {"2024-05-16": {"seats": i}}} for i in range(4)}}]
    assert StateSchema.infer(states).nested_entities == frozenset()


def test_referenced_collection_accepts_plural_arguments():
    schema = StateSchema(references={"product_id": "products"})
    assert schema.referenced_collection("product_ids") == "products"
    assert schema.referenced_collection("user_id") is None


def test_dictionary_round_trip():
    schema = StateSchema(frozenset({"o"}), frozenset({"n"}), frozenset({"s"}), {"a_id": "a"}, "x+")
    assert StateSchema.from_dict(schema.to_dict()) == schema
