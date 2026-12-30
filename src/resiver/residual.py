"""Typed residuals between observed and reference deltas."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .observation import Delta
from .state import Path, format_path, same_value


class Kind(str, Enum):
    """How an observed delta deviates from its reference."""

    #: The reference contains a change that did not happen.
    MISSING = "missing"
    #: The change happened with a different value.
    MISMATCH = "mismatch"
    #: A change happened that the reference does not contain.
    UNEXPECTED = "unexpected"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Discrepancy:
    kind: Kind
    path: Path
    expected: Any = None
    observed: Any = None

    def render(self) -> str:
        where = format_path(self.path)
        if self.kind is Kind.MISSING:
            return f"missing     {where}: expected {self.expected!r}, field unchanged"
        if self.kind is Kind.MISMATCH:
            return f"mismatch    {where}: expected {self.expected!r}, observed {self.observed!r}"
        return f"unexpected  {where}: observed {self.observed!r}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "path": list(self.path),
            "expected": _plain(self.expected),
            "observed": _plain(self.observed),
        }


@dataclass(frozen=True)
class Residual:
    """All discrepancies of one call. Truthy if there is at least one."""

    tool: str
    discrepancies: tuple[Discrepancy, ...] = field(default_factory=tuple)
    #: ``False`` if no contract was available, so nothing could be checked.
    covered: bool = True

    def __bool__(self) -> bool:
        return bool(self.discrepancies)

    def __iter__(self):
        return iter(self.discrepancies)

    def __len__(self) -> int:
        return len(self.discrepancies)

    def of_kind(self, kind: Kind | str) -> tuple[Discrepancy, ...]:
        return tuple(item for item in self.discrepancies if item.kind is Kind(kind))

    @property
    def kinds(self) -> frozenset[Kind]:
        return frozenset(item.kind for item in self.discrepancies)

    @property
    def paths(self) -> frozenset[Path]:
        return frozenset(item.path for item in self.discrepancies)

    def render(self) -> str:
        if not self.covered:
            return f"{self.tool}: no contract"
        if not self.discrepancies:
            return f"{self.tool}: consistent"
        count = len(self.discrepancies)
        lines = [f"{self.tool}: {count} {'discrepancy' if count == 1 else 'discrepancies'}"]
        return "\n  ".join(lines + [item.render() for item in self.discrepancies])

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "covered": self.covered,
            "consistent": not self.discrepancies,
            "discrepancies": [item.to_dict() for item in self.discrepancies],
        }


def compare(
    observed: Delta | Mapping[Path, Any], reference: Delta | Mapping[Path, Any]
) -> list[Discrepancy]:
    """Residual of two fully known deltas given as ``{path: (old, new)}``."""
    found = []
    for path, (_, wanted) in reference.items():
        if path not in observed:
            found.append(Discrepancy(Kind.MISSING, path, wanted, None))
        elif not _equal(observed[path][1], wanted):
            found.append(Discrepancy(Kind.MISMATCH, path, wanted, observed[path][1]))
    for path, (_, value) in observed.items():
        if path not in reference:
            found.append(Discrepancy(Kind.UNEXPECTED, path, None, value))
    return found


def summarise(residuals: Iterable[Residual]) -> dict[str, dict[str, int]]:
    """Calls, flagged calls and discrepancy kinds per tool."""
    table: dict[str, dict[str, int]] = {}
    for residual in residuals:
        row = table.setdefault(
            residual.tool, {"calls": 0, "flagged": 0, **{kind.value: 0 for kind in Kind}}
        )
        row["calls"] += 1
        row["flagged"] += bool(residual)
        for kind in residual.kinds:
            row[kind.value] += 1
    return table


def _equal(left: Any, right: Any) -> bool:
    return (left is None and right is None) or same_value(left, right)


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool, list, dict)):
        return value
    return str(value)
