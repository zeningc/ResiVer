import sqlite3

import pytest

from resiver import (
    DictBackend,
    SQLiteBackend,
    StateBackend,
    StateGuard,
    StateSchema,
    TraceRecorder,
    learn_contracts,
)


@pytest.fixture
def database():
    db = sqlite3.connect(":memory:")
    db.executescript(
        """
        CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, settings JSON);
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id), status TEXT
        );
        CREATE TABLE lines (
            id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(id), sku TEXT
        );
        CREATE TABLE tags (order_id INTEGER, tag TEXT, PRIMARY KEY (order_id, tag));
        INSERT INTO users VALUES (1, 'Ada', '{"theme": "dark"}'), (2, 'Ben', NULL);
        INSERT INTO orders VALUES (10, 1, 'open'), (11, 2, 'open');
        INSERT INTO lines VALUES (100, 10, 'a'), (101, 10, 'b');
        """
    )
    yield db
    db.close()


def test_backends_satisfy_the_protocol(database):
    assert isinstance(DictBackend({}), StateBackend)
    assert isinstance(SQLiteBackend(database), StateBackend)


def test_dict_reads_are_snapshots():
    state = {"t": {"x1y": {"a": [1]}}}
    backend = DictBackend(state)
    record = backend.read(("t", "x1y"))
    state["t"]["x1y"]["a"].append(2)
    assert record == {"a": [1]}
    assert backend.read(("t", "nope")) is None


def test_dict_finds_nested_entities():
    schema = StateSchema(nested_entities=frozenset({"variants"}))
    backend = DictBackend({"products": {"p-1": {"variants": {"v-10": {}}}}}, schema)
    assert backend.find("v-10") == [("products", "p-1")]
    backend.state["products"]["p-2"] = {"variants": {"v-20": {}}}
    assert backend.find("v-20") == [("products", "p-2")]
    assert backend.find("p-1") == [("products", "p-1")]


def test_dict_apply_creates_and_deletes_records():
    backend = DictBackend({"t": {"x1y": {"a": 1}}})
    backend.apply([(("t", "x1y", "a"), 1, 2), (("t", "z2y", "b"), None, 3)])
    assert backend.state == {"t": {"x1y": {"a": 2}, "z2y": {"b": 3}}}


def test_dict_fork_is_independent():
    backend = DictBackend({"t": {"x1y": {"a": 1}}})
    backend.fork().state["t"]["x1y"]["a"] = 5
    assert backend.state["t"]["x1y"]["a"] == 1


def test_sqlite_records_embed_children_and_decode_json(database):
    backend = SQLiteBackend(database, embed={"lines": ("orders", "lines")})
    assert backend.read(("orders", "10")) == {
        "user_id": 1,
        "status": "open",
        "lines": [{"id": 100, "sku": "a"}, {"id": 101, "sku": "b"}],
    }
    assert backend.read(("users", "1")) == {"name": "Ada", "settings": {"theme": "dark"}}
    assert backend.read(("users", "3")) is None
    assert backend.read(("tags", "10")) is None
    assert backend.keys() == {("users", "1"), ("users", "2"), ("orders", "10"), ("orders", "11")}


def test_sqlite_schema_contains_foreign_keys(database):
    assert SQLiteBackend(database).schema.references == {"user_id": "users", "order_id": "orders"}


def test_sqlite_rejects_unusable_tables(database):
    with pytest.raises(ValueError, match="no such table"):
        SQLiteBackend(database, tables=["missing"])
    with pytest.raises(ValueError, match="needs a primary key"):
        SQLiteBackend(database, embed={"tags": ("orders", "tags")})


def test_sqlite_fork_is_independent(database):
    fork = SQLiteBackend(database, embed={"lines": ("orders", "lines")}).fork()
    fork.connection.execute("UPDATE orders SET status = 'closed'")
    assert database.execute("SELECT DISTINCT status FROM orders").fetchall() == [("open",)]
    assert len(fork.read(("orders", "10"))["lines"]) == 2
    fork.connection.close()


def test_contracts_follow_integer_foreign_keys(database):
    """The tool renames the owner of an order, which is only reachable through a foreign key."""

    def rename_owner(order_id, name):
        database.execute(
            "UPDATE users SET name = ? WHERE id = (SELECT user_id FROM orders WHERE id = ?)",
            (name, order_id),
        )

    backend = SQLiteBackend(database)
    recorder = TraceRecorder(backend)
    rename = recorder.wrap(rename_owner)
    for i in range(20):
        rename(order_id=10 + i % 2, name=f"name {i}")
    contracts = learn_contracts(recorder.log)
    assert "users/{@(a.order_id).user_id}/name := a.name" in contracts.render()

    guard = StateGuard(contracts, backend, mode="immediate")
    guard.execute("rename_owner", {"order_id": 10, "name": "Eve"}, lambda **_: None)
    assert not guard.history[0].ok
