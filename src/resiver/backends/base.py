"""Interface of a state store."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from ..state import EntityKey, Record


@runtime_checkable
class StateBackend(Protocol):
    """Read access to a store of identifiable records.

    Three methods are enough to connect any database, REST service or object store.
    """

    def find(self, identifier: str) -> Iterable[EntityKey]:
        """Keys of the records that carry ``identifier``, directly or as a nested entity."""
        ...

    def read(self, key: EntityKey) -> Record | None:
        """Snapshot of one record, or ``None`` if it does not exist.

        The returned value must not change when the store changes.
        """
        ...

    def keys(self) -> set[EntityKey] | None:
        """All record keys, or ``None`` if listing them is too expensive.

        Without a listing, created records are found through identifiers in the tool result.
        """
        ...
