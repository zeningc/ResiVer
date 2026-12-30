"""Naming conventions of a state: which path components are identifiers and which are fields."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from .state import NEW, Entities, Path, State, as_entities

WILDCARD = "*"
_SHORT_NAME = re.compile(r"[a-z]+\d")


@dataclass(frozen=True)
class StateSchema:
    """Structural hints used when paths are generalised across records.

    Parameters
    ----------
    open_maps:
        Fields whose children have no fixed key set, for example ``options`` of a product variant.
    nested_entities:
        Fields that hold identifier-keyed sub-records which calls may refer to directly, for example
        ``variants`` of a product.
    static_collections:
        Collections that tools read but never write. They are not expanded when the neighbourhood of
        a call is collected and are left alone by the fault operators.
    references:
        ``{field: collection}`` for fields and arguments that hold identifiers of a collection.
        Needed if identifiers are integers or not unique across collections. String identifiers that
        are globally unique are followed without a declaration.
    identifier_pattern:
        Regular expression for identifiers inside records. By default a key counts as an identifier
        if it has at least three characters, contains a digit and is not a short name like
        ``line1``.
    """

    open_maps: frozenset[str] = field(default_factory=frozenset)
    nested_entities: frozenset[str] = field(default_factory=frozenset)
    static_collections: frozenset[str] = field(default_factory=frozenset)
    references: Mapping[str, str] = field(default_factory=dict)
    identifier_pattern: str | None = None

    def is_identifier(self, key: Any) -> bool:
        if not isinstance(key, str):
            return False
        if self.identifier_pattern is not None:
            return re.fullmatch(self.identifier_pattern, key) is not None
        return (
            len(key) >= 3
            and any(character.isdigit() for character in key)
            and _SHORT_NAME.fullmatch(key) is None
        )

    def referenced_collection(self, name: str) -> str | None:
        """Collection that a field or argument called ``name`` points to."""
        if not self.references:
            return None
        singular = name[:-1] if name.endswith("s") else name
        return self.references.get(name, self.references.get(singular))

    def is_key(self, name: Any, value: Any) -> bool:
        """Can ``value`` in field ``name`` identify a record?"""
        if isinstance(value, str):
            return True
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and str(name).lower().endswith("id")
        )

    def skeleton(self, path: Path) -> Path:
        """Replace identifiers, positions and open keys by a wildcard."""
        return tuple(
            WILDCARD
            if isinstance(component, int)
            or (position == 1 and component != NEW)
            or self.is_identifier(component)
            or (position > 0 and path[position - 1] in self.open_maps)
            else component
            for position, component in enumerate(path)
        )

    @classmethod
    def infer(
        cls,
        states: Iterable[State | Entities],
        base: StateSchema | None = None,
        min_observations: int = 10,
    ) -> StateSchema:
        """Derive the hints from example states. Hints in ``base`` are kept.

        A field is an open map if its children share no common key over at least
        ``min_observations`` occurrences. A field holds nested entities if its keys are
        identifiers, its values are records and no key occurs under two different parents. An
        integer field called ``<name>_id`` refers to the collection ``<name>`` or its plural.
        """
        base = base or cls()
        probe = cls(identifier_pattern=base.identifier_pattern)
        common: dict[str, frozenset[str]] = {}
        occurrences: Counter[str] = Counter()
        owners: defaultdict[str, defaultdict[str, set[tuple]]] = defaultdict(
            lambda: defaultdict(set)
        )
        visited: set[int] = set()
        collections: set[str] = set()
        integer_keys: set[str] = set()

        def visit(node: Mapping, owner: tuple) -> None:
            for name, child in node.items():
                if isinstance(child, int) and probe.is_key(name, child):
                    integer_keys.add(name)
                if isinstance(child, Mapping):
                    keys = frozenset(child)
                    if not any(probe.is_identifier(key) for key in keys):
                        common[name] = common.get(name, keys) & keys
                        occurrences[name] += 1
                    elif all(probe.is_identifier(key) for key in keys) and all(
                        isinstance(value, Mapping) for value in child.values()
                    ):
                        for key in keys:
                            owners[name][key].add(owner)
                    visit(child, owner)
                elif isinstance(child, list):
                    for item in child:
                        if isinstance(item, Mapping):
                            visit(item, owner)

        for state in states:
            for key, record in as_entities(state).items():
                collections.add(key[0])
                if isinstance(record, Mapping) and id(record) not in visited:
                    visited.add(id(record))
                    visit(record, key)

        open_maps = frozenset(
            name
            for name, keys in common.items()
            if not keys and occurrences[name] >= min_observations and not probe.is_identifier(name)
        )
        nested = {
            name
            for name, keys in owners.items()
            if all(len(parents) == 1 for parents in keys.values())
        }
        references = {name: _collection_for(name, collections) for name in sorted(integer_keys)}
        return replace(
            base,
            open_maps=base.open_maps | open_maps,
            nested_entities=base.nested_entities | nested,
            references={
                **{name: found for name, found in references.items() if found},
                **base.references,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "open_maps": sorted(self.open_maps),
            "nested_entities": sorted(self.nested_entities),
            "static_collections": sorted(self.static_collections),
            "references": dict(sorted(self.references.items())),
            "identifier_pattern": self.identifier_pattern,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StateSchema:
        return cls(
            open_maps=frozenset(data.get("open_maps", ())),
            nested_entities=frozenset(data.get("nested_entities", ())),
            static_collections=frozenset(data.get("static_collections", ())),
            references=dict(data.get("references", {})),
            identifier_pattern=data.get("identifier_pattern"),
        )


def _collection_for(name: str, collections: Iterable[str]) -> str | None:
    """Collection that a field called ``<stem>_id`` refers to by naming convention."""
    stem = re.sub(r"_?id$", "", name, flags=re.IGNORECASE).lower()
    if not stem:
        return None
    forms = {stem, f"{stem}s", f"{stem}es", re.sub(r"y$", "ies", stem)}
    return next(
        (collection for collection in sorted(collections) if collection.lower() in forms), None
    )
