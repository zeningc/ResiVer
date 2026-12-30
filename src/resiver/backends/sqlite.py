"""State held in a SQLite database."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ..schema import StateSchema
from ..state import EntityKey, Record


@dataclass(frozen=True)
class _Table:
    name: str
    key: str
    columns: tuple[str, ...]
    json_columns: frozenset[str]
    references: Mapping[str, str]


@dataclass(frozen=True)
class _Embedded:
    table: _Table
    column: str
    field: str


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


class SQLiteBackend:
    """Backend for SQLite.

    Every table with a single-column primary key becomes a collection and every row a record.
    Columns declared as ``JSON`` are decoded, and foreign keys become schema references.

    Parameters
    ----------
    connection:
        Connection that sees the writes of the tools.
    tables:
        Tables to include. All tables by default.
    embed:
        ``{child_table: (parent_table, field)}``. Rows of a child table are shown as a record list
        ``field`` of the parent row they refer to, instead of as records of their own.
    static:
        Tables that tools never write.
    """

    def __init__(
        self,
        connection: sqlite3.Connection,
        tables: Iterable[str] | None = None,
        embed: Mapping[str, tuple[str, str]] | None = None,
        static: Iterable[str] = (),
    ):
        self.connection = connection
        self.static = frozenset(static)
        embed = dict(embed or {})
        names = list(tables) if tables is not None else self._table_names()
        described = {name: self._describe(name) for name in dict.fromkeys([*names, *embed])}
        self._tables = {
            name: table
            for name, table in described.items()
            if table is not None and name not in embed
        }
        self._embedded: dict[str, list[_Embedded]] = {}
        for name, (parent, field) in embed.items():
            table = described[name]
            links = [
                column
                for column, target in (table.references if table else {}).items()
                if target == parent
            ]
            if table is None or parent not in self._tables or len(links) != 1:
                raise ValueError(
                    f"{name!r} needs a primary key and exactly one foreign key to {parent!r}"
                )
            self._embedded.setdefault(parent, []).append(_Embedded(table, links[0], field))

    @property
    def schema(self) -> StateSchema:
        """Hints that follow from the database schema."""
        references: dict[str, str] = {}
        children = [item.table for items in self._embedded.values() for item in items]
        for table in [*self._tables.values(), *children]:
            references.update(
                {c: parent for c, parent in table.references.items() if parent in self._tables}
            )
        return StateSchema(static_collections=self.static, references=references)

    def find(self, identifier: str) -> list[EntityKey]:
        return [
            (name, identifier)
            for name, table in self._tables.items()
            if self._exists(table, identifier)
        ]

    def read(self, key: EntityKey) -> Record | None:
        name, identifier = key
        table = self._tables.get(name)
        if table is None:
            return None
        rows = self._select(table, table.key, identifier)
        if not rows:
            return None
        record = {column: value for column, value in rows[0].items() if column != table.key}
        for item in self._embedded.get(name, ()):
            record[item.field] = [
                {column: value for column, value in row.items() if column != item.column}
                for row in self._select(item.table, item.column, identifier)
            ]
        return record

    def keys(self) -> set[EntityKey]:
        found: set[EntityKey] = set()
        for name, table in self._tables.items():
            if name not in self.static:
                rows = self.connection.execute(f"SELECT {_quote(table.key)} FROM {_quote(name)}")
                found.update((name, str(row[0])) for row in rows)
        return found

    def fork(self) -> SQLiteBackend:
        """Independent in-memory copy, for example for a shadow replica."""
        clone = sqlite3.connect(":memory:")
        self.connection.backup(clone)
        embed = {
            item.table.name: (parent, item.field)
            for parent, items in self._embedded.items()
            for item in items
        }
        return SQLiteBackend(clone, tuple(self._tables), embed, self.static)

    # -- introspection -------------------------------------------------------------------------

    def _table_names(self) -> list[str]:
        query = "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        names = [row[0] for row in self.connection.execute(query)]
        return [name for name in names if not name.startswith("sqlite_")]

    def _describe(self, name: str) -> _Table | None:
        columns = self.connection.execute(f"PRAGMA table_info({_quote(name)})").fetchall()
        if not columns:
            raise ValueError(f"no such table: {name!r}")
        keys = [column[1] for column in columns if column[5]]
        if len(keys) != 1:
            return None
        foreign = self.connection.execute(f"PRAGMA foreign_key_list({_quote(name)})").fetchall()
        return _Table(
            name=name,
            key=keys[0],
            columns=tuple(column[1] for column in columns),
            json_columns=frozenset(
                column[1] for column in columns if str(column[2]).upper().startswith("JSON")
            ),
            references={row[3]: row[2] for row in foreign},
        )

    def _exists(self, table: _Table, identifier: str) -> bool:
        query = f"SELECT 1 FROM {_quote(table.name)} WHERE {_quote(table.key)} = ?"
        return self.connection.execute(query, (identifier,)).fetchone() is not None

    def _select(self, table: _Table, column: str, value: str) -> list[dict[str, Any]]:
        columns = ", ".join(_quote(name) for name in table.columns)
        query = f"SELECT {columns} FROM {_quote(table.name)} WHERE {_quote(column)} = ?"
        rows = self.connection.execute(f"{query} ORDER BY {_quote(table.key)}", (value,)).fetchall()
        return [
            {
                name: json.loads(cell)
                if name in table.json_columns and isinstance(cell, str)
                else cell
                for name, cell in zip(table.columns, row)
            }
            for row in rows
        ]
