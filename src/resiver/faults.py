"""Silent-fault injection for testing verifiers.

Every operator rewrites the recorded changes of a real call and leaves the reported result alone.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from enum import Enum
from typing import Any

from .schema import StateSchema
from .state import Change, EntityKey, Path, is_number, lookup
from .trace import Trace


class Fault(str, Enum):
    """Fault classes."""

    #: Nothing is written.
    LOST = "lost"
    #: One record or field group is missing.
    PARTIAL = "partial"
    #: Changes derived from one argument are missing.
    IGNORED_ARGUMENT = "ignored-argument"
    #: One written value is wrong.
    WRONG_VALUE = "wrong-value"
    #: The changes land on another record of the same collection.
    WRONG_TARGET = "wrong-target"
    #: Appended records and increments are applied twice.
    DUPLICATE = "duplicate"
    #: One unrelated field changes as well.
    COLLATERAL = "collateral"

    def __str__(self) -> str:
        return self.value


#: Name fragments of numeric fields that tools increment instead of overwriting.
DEFAULT_ACCUMULATORS = ("amount", "balance", "count", "quantity", "seats", "stock", "total")

_CORRUPTED = "corrupted"


def _is_empty(value: Any) -> bool:
    return value is None or value == [] or value == {}


class FaultInjector:
    """Applies fault operators to recorded calls.

    Replacement values and alternative targets are drawn from ``traces``, so corrupted states stay
    plausible.
    """

    def __init__(
        self,
        traces: Iterable[Trace],
        schema: StateSchema | None = None,
        accumulators: Sequence[str] = DEFAULT_ACCUMULATORS,
    ):
        self.schema = schema or StateSchema()
        self.accumulators = tuple(accumulators)
        self._values: dict[Path, list[Any]] = {}
        self._records: dict[str, dict[str, Any]] = {}
        values: dict[Path, dict[str, Any]] = {}
        for trace in traces:
            for path, _, new in trace.changes:
                values.setdefault(self.schema.skeleton(path), {}).setdefault(repr(new), new)
            for (collection, identifier), record in trace.pre.items():
                self._records.setdefault(collection, {})[identifier] = record
        self._values = {
            skeleton: [found[text] for text in sorted(found) if found[text] is not None]
            for skeleton, found in values.items()
        }
        self._identifiers = {
            collection: sorted(records) for collection, records in self._records.items()
        }
        self._operators: dict[Fault, Callable[..., list[Change] | None]] = {
            Fault.LOST: self._lost,
            Fault.PARTIAL: self._partial,
            Fault.IGNORED_ARGUMENT: self._ignored_argument,
            Fault.WRONG_VALUE: self._wrong_value,
            Fault.WRONG_TARGET: self._wrong_target,
            Fault.DUPLICATE: self._duplicate,
            Fault.COLLATERAL: self._collateral,
        }

    def inject(self, trace: Trace, fault: Fault | str, rng: random.Random) -> list[Change] | None:
        """Faulty changes for ``trace``, or ``None`` if the operator does not apply."""
        changes = [Change(*change) for change in trace.changes]
        effective = [c for c in changes if not (_is_empty(c.old) and _is_empty(c.new))]
        if not effective:
            return None
        return self._operators[Fault(fault)](trace, changes, effective, rng)

    # -- operators -----------------------------------------------------------------------------

    def _lost(self, trace, changes, effective, rng):
        return []

    def _partial(self, trace, changes, effective, rng):
        # Split by record, then by top-level field, then by list element.
        for part in (lambda path: path[:2], lambda path: path[2], lambda path: path[:4]):
            groups = sorted({part(change.path) for change in effective}, key=str)
            if len(groups) > 1:
                dropped = rng.choice(groups)
                return [change for change in changes if part(change.path) != dropped]
        return None

    def _ignored_argument(self, trace, changes, effective, rng):
        candidates = []
        for value in trace.args.values():
            derived = [change for change in effective if _stems_from(change.new, value)]
            partial = 0 < len(derived) < len(effective)
            complete = len(derived) == len(effective) > 1 and len(trace.args) > 1
            if partial or complete:
                candidates.append(derived)
        if not candidates:
            return None
        dropped = rng.choice(candidates)
        remaining = [change for change in changes if change not in dropped]
        return remaining if remaining != changes else None

    def _wrong_value(self, trace, changes, effective, rng):
        target = rng.choice(effective)
        value = self._corrupt(target.new, self.schema.skeleton(target.path), rng)
        if target.new is None or value == target.new or value == target.old:
            return None
        return [change._replace(new=value) if change is target else change for change in changes]

    def _wrong_target(self, trace, changes, effective, rng):
        written = sorted({c.path[:2] for c in effective if trace.pre.get(c.path[:2]) is not None})
        if not written:
            return None
        source = rng.choice(written)
        others = [
            identifier
            for identifier in self._identifiers.get(source[0], [])
            if identifier != source[1]
        ]
        if not others:
            return None
        target: EntityKey = (source[0], rng.choice(others))
        records = {target: self._records[target[0]][target[1]]}
        moved = []
        for change in changes:
            if change.path[:2] == source:
                path = target + change.path[2:]
                old = lookup(records, path)
                change = Change(path, "~" if old is None else old, change.new)
            moved.append(change)
        return moved

    def _duplicate(self, trace, changes, effective, rng):
        faulty = list(changes)
        appended: dict[Path, list[tuple[Path, int, Any]]] = {}
        for path, _, new in effective:
            level = next(
                (i for i, component in enumerate(path) if isinstance(component, int)), None
            )
            if level is None or path[:2] not in trace.pre:
                continue
            items = lookup(trace.pre, path[:level])
            if path[level] >= (len(items) if isinstance(items, list) else 0):
                appended.setdefault(path[:level], []).append((path, level, new))
        for entries in appended.values():
            count = len({path[level] for path, level, _ in entries})
            for path, level, new in entries:
                repeated = (*path[:level], path[level] + count, *path[level + 1 :])
                faulty.append(Change(repeated, None, new))
        for i, (path, old, new) in enumerate(changes):
            additive = any(name in str(path[-1]) for name in self.accumulators)
            if additive and is_number(old) and is_number(new) and path[:2] in trace.pre:
                faulty[i] = Change(path, old, round(new + (new - old), 2))
        return faulty if faulty != changes else None

    def _collateral(self, trace, changes, effective, rng):
        records = sorted(key for key in trace.pre if key[0] not in self.schema.static_collections)
        if not records:
            return None
        written = {change.path for change in changes}
        for _ in range(20):
            key = rng.choice(records)
            leaves = list(_scalar_leaves(trace.pre[key], key))
            if not leaves:
                continue
            path, value = rng.choice(leaves)
            if path in written or (len(path) == 3 and str(path[-1]).endswith("_id")):
                continue
            corrupted = self._corrupt(value, self.schema.skeleton(path), rng)
            if corrupted != value:
                return [*changes, Change(path, value, corrupted)]
        return None

    def _corrupt(self, value: Any, skeleton: Path, rng: random.Random) -> Any:
        """Plausible wrong value of the same type."""
        if isinstance(value, bool):
            return not value
        if is_number(value):
            nonzero = abs(value) > 1e-9
            options = [value * 0.1, value + 1, value - 1, value * 2]
            options += [-value, 0] if nonzero else [1.0, 5]
            return round(rng.choice(options), 2)
        if isinstance(value, str):
            seen = [
                other
                for other in self._values.get(skeleton, ())
                if isinstance(other, str) and other != value
            ]
            return rng.choice(seen) if seen else f"{value}_x"
        if isinstance(value, list):
            return value[:-1] if value else ["x"]
        return _CORRUPTED


def _stems_from(written: Any, argument: Any) -> bool:
    """Was ``written`` copied from ``argument`` or one of its elements?"""
    parts = [argument]
    if isinstance(argument, list):
        parts += argument
        parts += [value for item in argument if isinstance(item, dict) for value in item.values()]
        if isinstance(written, list) and sorted(map(str, written)) == sorted(map(str, argument)):
            return True
    return any(type(written) is type(part) and written == part for part in parts)


def _scalar_leaves(value: Any, path: Path) -> Iterable[tuple[Path, Any]]:
    if isinstance(value, dict):
        for name, child in value.items():
            yield from _scalar_leaves(child, (*path, name))
    elif isinstance(value, list):
        if value and isinstance(value[0], dict):
            for position, child in enumerate(value):
                yield from _scalar_leaves(child, (*path, position))
    elif value is not None:
        yield path, value
