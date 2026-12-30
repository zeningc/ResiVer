"""A small in-memory shop used by the examples."""

from __future__ import annotations

import itertools
import random

NAMES = ["Ada", "Ben", "Cleo", "Dan", "Eva", "Finn", "Gina", "Hugo"]
PRODUCTS = ["lamp", "desk", "chair", "shelf", "rug", "clock", "vase", "mirror", "stool", "plant"]
REASONS = ["no longer needed", "ordered by mistake", "found it cheaper"]
STREETS = ["Oak Street", "Mill Lane", "Harbour Road", "Station Road", "Park Avenue"]


def new_state(seed: int = 0) -> dict:
    """Shop with users, products and a few open orders."""
    rng = random.Random(seed)
    products = {
        f"sku-{100 + i}": {
            "name": name,
            "price": round(rng.uniform(5, 200), 2),
            "stock": rng.randint(20, 90),
        }
        for i, name in enumerate(PRODUCTS)
    }
    users = {
        f"user-{i + 1}": {"name": name, "credit": float(rng.randint(0, 50)), "orders": []}
        for i, name in enumerate(NAMES)
    }
    return {"users": users, "products": products, "orders": {}}


class Shop:
    """Tools of the shop. Every method changes ``state`` and returns a short confirmation."""

    def __init__(self, state: dict):
        self.state = state
        self._numbers = itertools.count(1001 + len(state["orders"]))

    def place_order(self, user_id: str, items: list[dict], address: str) -> dict:
        products = self.state["products"]
        lines = [{**item, "price": products[item["sku"]]["price"]} for item in items]
        order_id = f"order-{next(self._numbers)}"
        for item in items:
            products[item["sku"]]["stock"] -= item["quantity"]
        self.state["orders"][order_id] = {
            "user_id": user_id,
            "status": "placed",
            "address": address,
            "items": lines,
            "total": round(sum(line["price"] * line["quantity"] for line in lines), 2),
        }
        self.state["users"][user_id]["orders"].append(order_id)
        return {"status": "success", "order_id": order_id}

    def cancel_order(self, order_id: str, reason: str) -> dict:
        order = self.state["orders"][order_id]
        if order["status"] != "placed":
            raise ValueError(f"{order_id} cannot be cancelled")
        order["status"] = "cancelled"
        order["cancel_reason"] = reason
        self._restock(order["items"])
        user = self.state["users"][order["user_id"]]
        user["credit"] = round(user["credit"] + order["total"], 2)
        return {"status": "success"}

    def change_address(self, order_id: str, address: str) -> dict:
        self.state["orders"][order_id]["address"] = address
        return {"status": "success"}

    def _restock(self, items: list[dict]) -> None:
        for item in items:
            self.state["products"][item["sku"]]["stock"] += item["quantity"]


class RegressedShop(Shop):
    """A later release with three silent faults."""

    def change_address(self, order_id: str, address: str) -> dict:
        return {"status": "success"}  # the write is lost

    def _restock(self, items: list[dict]) -> None:
        super()._restock(items[:1])  # only the first item returns to stock

    def place_order(self, user_id: str, items: list[dict], address: str) -> dict:
        result = super().place_order(user_id, items, address)
        order = self.state["orders"][result["order_id"]]
        order["total"] = round(
            sum(line["price"] for line in order["items"]), 2
        )  # quantities ignored
        return result


def random_call(state: dict, rng: random.Random) -> tuple[str, dict]:
    """A plausible request against the current state."""
    open_orders = [key for key, order in state["orders"].items() if order["status"] == "placed"]
    address = f"{rng.randint(1, 99)} {rng.choice(STREETS)}"
    tool = (
        rng.choice(["place_order", "cancel_order", "change_address"])
        if open_orders
        else "place_order"
    )
    if tool == "place_order":
        skus = rng.sample(sorted(state["products"]), rng.randint(1, 3))
        items = [{"sku": sku, "quantity": rng.randint(1, 4)} for sku in skus]
        return tool, {
            "user_id": rng.choice(sorted(state["users"])),
            "items": items,
            "address": address,
        }
    order_id = rng.choice(open_orders)
    if tool == "cancel_order":
        return tool, {"order_id": order_id, "reason": rng.choice(REASONS)}
    return tool, {"order_id": order_id, "address": address}
