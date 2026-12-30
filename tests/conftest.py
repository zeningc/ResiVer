from __future__ import annotations

import random

import pytest
from shop import Shop, new_state, random_call

from resiver import ContractSet, DictBackend, TraceLog, TraceRecorder, learn_contracts


def record_calls(count: int, seed: int = 0, shop_type: type[Shop] = Shop) -> tuple[dict, TraceLog]:
    rng = random.Random(seed)
    state = new_state(seed)
    shop = shop_type(state)
    recorder = TraceRecorder(DictBackend(state))
    for _ in range(count):
        tool, args = random_call(state, rng)
        recorder.record(tool, args, lambda tool=tool, args=args: getattr(shop, tool)(**args))
    return state, recorder.log


@pytest.fixture(scope="session")
def traces() -> TraceLog:
    return record_calls(240)[1]


@pytest.fixture(scope="session")
def contracts(traces: TraceLog) -> ContractSet:
    return learn_contracts(traces)


@pytest.fixture
def state() -> dict:
    """A fresh state with a few open orders, unrelated to the recorded calls."""
    state = new_state(seed=99)
    shop = Shop(state)
    for i, sku in enumerate(["sku-100", "sku-101", "sku-102"]):
        items = [{"sku": sku, "quantity": 2}, {"sku": "sku-109", "quantity": 1}]
        shop.place_order(user_id=f"user-{i + 1}", items=items, address=f"{i + 1} Mill Lane")
    return state
