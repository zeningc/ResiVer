"""Verify tools that write to a SQLite database."""

import random
import sqlite3

from resiver import SQLiteBackend, StateGuard, TraceRecorder, learn_contracts

SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, balance REAL);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL, stock INTEGER);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), status TEXT, total REAL
);
CREATE TABLE order_items (
    id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(id),
    product_id INTEGER REFERENCES products(id), quantity INTEGER
);
"""


def create_database(rng: random.Random) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    db.executemany(
        "INSERT INTO customers VALUES (?, ?, ?)",
        [(i, f"customer {i}", 5000.0) for i in range(1, 9)],
    )
    db.executemany(
        "INSERT INTO products VALUES (?, ?, ?, ?)",
        [
            (i, f"product {i}", round(rng.uniform(3, 90), 2), rng.randint(200, 900))
            for i in range(1, 13)
        ],
    )
    return db


def create_order(db: sqlite3.Connection, customer_id: int, items: list[dict]) -> int:
    prices = dict(db.execute("SELECT id, price FROM products"))
    total = round(sum(prices[item["product_id"]] * item["quantity"] for item in items), 2)
    order = db.execute(
        "INSERT INTO orders VALUES (NULL, ?, 'open', ?)", (customer_id, total)
    ).lastrowid
    for item in items:
        db.execute(
            "INSERT INTO order_items VALUES (NULL, ?, ?, ?)",
            (order, item["product_id"], item["quantity"]),
        )
        db.execute(
            "UPDATE products SET stock = stock - ? WHERE id = ?",
            (item["quantity"], item["product_id"]),
        )
    db.execute("UPDATE customers SET balance = balance - ? WHERE id = ?", (total, customer_id))
    return order


def ship_order(db: sqlite3.Connection, order_id: int) -> None:
    db.execute("UPDATE orders SET status = 'shipped' WHERE id = ?", (order_id,))


def ship_order_without_filter(db: sqlite3.Connection, order_id: int) -> None:
    """A regression: the statement also touches the other orders of the customer."""
    db.execute(
        """
        UPDATE orders SET status = 'shipped'
        WHERE customer_id = (SELECT customer_id FROM orders WHERE id = ?)
        """,
        (order_id,),
    )


def main() -> None:
    rng = random.Random(0)
    db = create_database(rng)
    backend = SQLiteBackend(db, embed={"order_items": ("orders", "items")})
    recorder = TraceRecorder(backend)

    open_orders = []
    for _ in range(80):
        products = rng.sample(range(1, 13), rng.randint(1, 3))
        args = {
            "customer_id": rng.randint(1, 8),
            "items": [
                {"product_id": product, "quantity": rng.randint(1, 5)} for product in products
            ],
        }
        open_orders.append(
            recorder.record("create_order", args, lambda args=args: create_order(db, **args))
        )
        if rng.random() < 0.6:
            order = open_orders.pop(rng.randrange(len(open_orders)))
            recorder.record(
                "ship_order", {"order_id": order}, lambda order=order: ship_order(db, order)
            )

    contracts = learn_contracts(recorder.log)
    print(contracts.render(), end="\n\n")

    # The database is small, so every record is compared and side effects anywhere are found.
    guard = StateGuard(contracts, backend, mode="immediate", exhaustive=True)
    for order, tool in zip(open_orders, (ship_order, ship_order_without_filter)):
        guard.execute(
            "ship_order", {"order_id": order}, lambda order_id, tool=tool: tool(db, order_id)
        )
        print(guard.history[-1].render())
    db.close()


if __name__ == "__main__":
    main()
