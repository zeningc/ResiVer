"""State held in nested dictionaries."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any

from ..schema import StateSchema
from ..state import Change, EntityKey, Record, apply_changes


def _native_key(records: Mapping[Any, Record], identifier: str) -> Any:
    """The key of a dictionary for an identifier in text form. Integer keys are recognised."""
    if identifier not in records and identifier.isdigit() and int(identifier) in records:
        return int(identifier)
    return identifier


class DictBackend:
    """Backend for a ``{collection: {identifier: record}}`` dictionary modified in place."""

    def __init__(
        self,
        state: MutableMapping[str, MutableMapping[Any, Record]],
        schema: StateSchema | None = None,
    ):
        self.state = state
        self.schema = schema or StateSchema()
        self._nested: dict[str, list[EntityKey]] = {}
        self._indexed_size = -1

    def find(self, identifier: str) -> list[EntityKey]:
        found = [
            (collection, identifier)
            for collection, records in self.state.items()
            if _native_key(records, identifier) in records
        ]
        return found + [key for key in self._nested_index().get(identifier, ()) if key not in found]

    def read(self, key: EntityKey) -> Record | None:
        collection, identifier = key
        records = self.state.get(collection, {})
        record = records.get(_native_key(records, identifier))
        return record if collection in self.schema.static_collections else copy.deepcopy(record)

    def keys(self) -> set[EntityKey]:
        return {
            (collection, str(identifier))
            for collection, records in self.state.items()
            for identifier in records
        }

    def apply(self, changes: Iterable[Change]) -> None:
        """Write ``changes`` to the state, for example the corrections of a report."""
        changes = [Change(*change) for change in changes]
        touched = {change.path[:2] for change in changes}
        before = {key: self.read(key) for key in touched}
        after = apply_changes(
            {key: record for key, record in before.items() if record is not None}, changes
        )
        for collection, identifier in touched:
            records = self.state.setdefault(collection, {})
            native = _native_key(records, identifier)
            if (collection, identifier) in after:
                records[native] = after[(collection, identifier)]
            else:
                records.pop(native, None)

    def fork(self) -> DictBackend:
        """Independent copy, for example for a shadow replica."""
        return DictBackend(copy.deepcopy(self.state), self.schema)

    def _nested_index(self) -> dict[str, list[EntityKey]]:
        size = sum(len(records) for records in self.state.values())
        if self.schema.nested_entities and size != self._indexed_size:
            self._nested = {}
            for collection, records in self.state.items():
                for identifier, record in records.items():
                    for child in self._children(record):
                        self._nested.setdefault(child, []).append((collection, str(identifier)))
            self._indexed_size = size
        return self._nested

    def _children(self, record: Any) -> Iterable[str]:
        if isinstance(record, dict):
            for name in self.schema.nested_entities:
                children = record.get(name)
                if isinstance(children, dict):
                    yield from children
