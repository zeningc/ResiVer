from resiver import Observation, StateSchema

PRE = {
    "users": {"user-1": {"tier": "gold", "cards": {"card-77": {"limit": 50}}}},
    "orders": {
        "order-10": {
            "user_id": "user-1",
            "items": [{"sku": "sku-1", "price": 5.0}, {"sku": "sku-2", "price": 7.5}],
        }
    },
    "products": {"sku-1": {"stock": 3}, "sku-2": {"stock": 9}},
}


def facts(args, schema=None, pre=PRE):
    return Observation(args, pre, [], schema).facts


def test_scalars_follow_references_over_two_hops():
    scalars = facts({"order_id": "order-10"}).scalars
    assert scalars["a.order_id"] == "order-10"
    assert scalars["@(a.order_id).user_id"] == "user-1"
    assert scalars["@(@(a.order_id).user_id).tier"] == "gold"
    assert scalars["len(@(a.order_id).items)"] == 2


def test_series_are_aligned_with_list_arguments():
    series = facts({"order_id": "order-10", "skus": ["sku-2", "sku-1"]}).series
    assert series["a.skus[j]"] == ["sku-2", "sku-1"]
    assert series["@(a.skus[j]).stock"] == [9, 3]
    assert series["@(a.order_id).items<sku=a.skus[j]>.price"] == [7.5, 5.0]


def test_duplicate_elements_match_distinct_records():
    pre = {"t": {"x1y": {"items": [{"sku": "s-1", "n": 1}, {"sku": "s-1", "n": 2}]}}}
    series = facts({"id": "x1y", "skus": ["s-1", "s-1"]}, pre=pre).series
    assert series["@(a.id).items<sku=a.skus[j]>.n"] == [1, 2]


def test_aggregates_cover_sums_differences_and_products():
    args = {"order_id": "order-10", "items": [{"sku": "sku-1", "n": 2}, {"sku": "sku-2", "n": 1}]}
    aggregates = facts(args).aggregates
    assert aggregates["sum(@(a.order_id).items[j].price)"] == 12.5
    assert aggregates["sum(a.items[j].n*@(a.items[j].sku).stock)"] == 15


def test_maps_keyed_by_an_argument_are_reachable():
    scalars = facts({"user_id": "user-1", "card_id": "card-77"}).scalars
    assert scalars["@(a.user_id).cards[a.card_id].limit"] == 50


def test_integer_references_need_a_declaration():
    pre = {"users": {"3": {"name": "Ada"}}}
    assert "@(a.user_id).name" not in facts({"user_id": 3}, pre=pre).scalars
    schema = StateSchema(references={"user_id": "users"})
    assert facts({"user_id": 3}, schema, pre).scalars["@(a.user_id).name"] == "Ada"
