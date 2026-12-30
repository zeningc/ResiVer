"""Named values that a contract may refer to.

Facts are derived from the arguments of a call and from the records reachable through identifiers.
Their names double as references inside programs:

=====================  ==================================================================
``a.x``                argument ``x``
``a.xs[j]``            ``j``-th element of a list argument
``@(n).f``             field ``f`` of the record whose identifier is the value of fact ``n``
``n.items[j].f``       field ``f`` of the ``j``-th element of a record list
``n.items<f=l>.g``     field ``g`` of the element whose field ``f`` equals ``l[j]``
``l*m``                element-wise product of two series
``sum(l)``, ``len(l)`` aggregates over a list
``p.c.items[j].f``     record list of a changed entity as observed after the call
=====================  ==================================================================
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from .schema import StateSchema
from .state import Entities, Path, is_number, same_value, value_key

MAX_ALIASES = 3
MAX_DEPTH = 4
MAX_SCALAR_LIST = 12

PostLists = dict[Path, list[dict]]


def _is_container(value: Any) -> bool:
    return isinstance(value, (dict, list))


def _is_record_list(value: Any) -> bool:
    return bool(value) and all(isinstance(item, dict) for item in value)


def _field_name(name: str) -> str:
    """Last field of a fact name: ``a.items[j].sku`` -> ``sku``."""
    return re.split(r"[.>]", re.sub(r"\[[^\]]*\]$", "", name))[-1]


class Facts:
    """Scalars, index-aligned series and numeric aggregates visible to one call."""

    def __init__(
        self, args: Mapping[str, Any], pre: Entities, post: PostLists, schema: StateSchema
    ):
        self.schema = schema
        self.scalars: dict[str, Any] = {}
        self.series: dict[str, list] = {}
        self.aggregates: dict[str, float] = {}
        self._alias: defaultdict[str, dict[str, None]] = defaultdict(dict)
        self._pre = pre
        self._records = self._index(pre)

        for name, value in args.items():
            self._add_argument(f"a.{name}", value)
        for name in list(self.scalars):
            if name.startswith("a."):
                self._follow(name)
        for name in list(self.scalars):
            if name.startswith("@") and name.count("@") == 1:
                self._follow(name)
        for name in list(self.series):
            self._follow_series(name)
        self._add_products()
        self._add_post(post)
        self._finish()

    def with_post(self, post: PostLists) -> Facts:
        """Same call and pre-state, different observed record lists."""
        other = object.__new__(Facts)
        other.schema = self.schema
        other.scalars = self.scalars
        other._alias = self._alias
        other._pre = self._pre
        other._records = self._records
        other.series = {
            name: values for name, values in self.series.items() if not name.startswith("p.")
        }
        other._add_post(post)
        other._finish()
        return other

    # -- construction --------------------------------------------------------------------------

    def _index(self, pre: Entities) -> dict[str, dict]:
        """Records by identifier, including nested entities."""
        records: dict[str, dict] = {}
        for (_, identifier), record in pre.items():
            if isinstance(record, dict):
                records.setdefault(str(identifier), record)
        for record in pre.values():
            if not isinstance(record, dict):
                continue
            for name in self.schema.nested_entities:
                children = record.get(name)
                if isinstance(children, dict) and _is_record_list(list(children.values())):
                    for identifier, child in children.items():
                        records.setdefault(identifier, child)
        return records

    def _referenced(self, name: str, value: Any) -> dict | None:
        """Record whose identifier is ``value``, the value of the fact ``name``."""
        if self.schema.references and isinstance(value, (str, int)) and not isinstance(value, bool):
            collection = self.schema.referenced_collection(_field_name(name))
            record = self._pre.get((collection, str(value))) if collection else None
            if isinstance(record, dict):
                return record
        return self._records.get(value) if isinstance(value, str) else None

    def _set(self, name: str, value: Any) -> None:
        previous = self.scalars.get(name)
        if isinstance(previous, str) and previous != value:
            self._alias[previous].pop(name, None)
        self.scalars[name] = value
        if isinstance(value, str) and name.count("@") <= 1:
            self._alias[value].setdefault(name)

    def _aliases(self, key: str) -> list[str]:
        """Names of facts whose value is ``key``."""
        return [f"[{name}]" for name in list(self._alias.get(key, ()))[:MAX_ALIASES]]

    def _add_argument(self, name: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                self._add_argument(f"{name}.{key}", child)
        elif isinstance(value, list):
            self._set(f"len({name})", len(value))
            if _is_record_list(value):
                for key in value[0]:
                    self.series[f"{name}[j].{key}"] = [item.get(key) for item in value]
            else:
                self.series[f"{name}[j]"] = list(value)
                self._set(name, list(value))
                try:
                    self._set(f"sorted({name})", sorted(value))
                except TypeError:
                    pass
        else:
            self._set(name, value)

    def _follow(self, name: str) -> None:
        """Expose the record that a scalar fact refers to."""
        record = self._referenced(name, self.scalars[name])
        if record is not None:
            self._add_record(f"@({name})", record, 0)

    def _add_record(self, base: str, record: dict, depth: int) -> None:
        for key, value in record.items():
            if self.schema.is_identifier(key):
                suffixes = self._aliases(key)
            else:
                suffixes = [f".{key}"]
                if len(key) > 3 and isinstance(value, (int, float, dict)):
                    suffixes += self._aliases(key)
            for suffix in suffixes:
                self._add_field(base + suffix, value, depth)

    def _add_field(self, name: str, value: Any, depth: int) -> None:
        if isinstance(value, dict):
            if depth < MAX_DEPTH:
                self._add_record(name, value, depth + 1)
        elif not isinstance(value, list):
            self._set(name, value)
        elif _is_record_list(value):
            self._add_record_list(name, value)
        elif len(value) <= MAX_SCALAR_LIST:
            self._set(name, list(value))

    def _add_record_list(self, name: str, items: list[dict]) -> None:
        self._set(f"len({name})", len(items))
        fields = [key for key, value in items[0].items() if not _is_container(value)]
        for key in fields:
            self.series[f"{name}[j].{key}"] = [item.get(key) for item in items]
            self._set(f"{name}[0].{key}", items[0].get(key))
        for argument, wanted in list(self.series.items()):
            if not argument.startswith("a."):
                continue
            for key in items[0]:
                positions = self._match(items, key, wanted, self.schema)
                if any(position is not None for position in positions):
                    for other in fields:
                        self.series[f"{name}<{key}={argument}>.{other}"] = [
                            None if position is None else items[position].get(other)
                            for position in positions
                        ]

    @staticmethod
    def _match(items: list[dict], key: str, wanted: list, schema: StateSchema) -> list[int | None]:
        """Position of the element that carries each wanted identifier, respecting duplicates."""
        used: set[int | None] = set()
        positions: list[int | None] = []
        for value in wanted:
            position = None
            if schema.is_key(key, value):
                position = next(
                    (
                        i
                        for i, item in enumerate(items)
                        if i not in used and same_value(item.get(key), value)
                    ),
                    None,
                )
            positions.append(position)
            used.add(position)
        return positions

    def _follow_series(self, name: str) -> None:
        """Expose the records that the elements of a series refer to."""
        values = self.series[name]
        if name.count("@") > 1:
            return
        size = len(values)
        referenced = [self._referenced(name, value) for value in values]
        columns: defaultdict[str, list] = defaultdict(lambda: [None] * size)
        aligned = [
            (other, items)
            for other, items in self.series.items()
            if other.startswith("a.") and len(items) == size
        ]

        def walk(base: str, record: dict, position: int, depth: int) -> None:
            for key, value in record.items():
                if self.schema.is_identifier(key):
                    suffixes = self._aliases(key)
                    suffixes += [f"[{other}]" for other, items in aligned if items[position] == key]
                else:
                    suffixes = [f".{key}"]
                    if isinstance(value, (int, float)) and len(key) > 3:
                        suffixes += self._aliases(key)
                for suffix in suffixes:
                    if isinstance(value, dict) and depth < MAX_DEPTH:
                        walk(base + suffix, value, position, depth + 1)
                    elif not _is_container(value):
                        columns[base + suffix][position] = value

        for position, record in enumerate(referenced):
            if record is not None:
                walk(f"@({name})", record, position, 0)
        self.series.update(columns)

        # Maps of a referenced record that are keyed by this series, such as payment methods.
        if not any(isinstance(value, str) for value in values):
            return
        for scalar, identifier in list(self.scalars.items()):
            parent = self._referenced(scalar, identifier) if scalar.count("@") <= 1 else None
            if parent is None:
                continue
            for key, children in parent.items():
                if not (isinstance(children, dict) and _is_record_list(list(children.values()))):
                    continue
                hits = [children.get(value) if isinstance(value, str) else None for value in values]
                for field in sorted({field for hit in hits if hit for field in hit}):
                    self.series[f"@({scalar}).{key}[{name}].{field}"] = [
                        hit.get(field) if hit else None for hit in hits
                    ]

    def _add_products(self) -> None:
        """Element-wise products of a numeric argument field and values of the same element.

        Covers line totals such as quantity times price.
        """
        numeric = [
            (name, values)
            for name, values in self.series.items()
            if values and all(is_number(value) for value in values)
        ]
        for name, values in numeric:
            if not name.startswith("a.") or "[j]." not in name:
                continue
            element = name[: name.index("[j].") + 4]
            for other, factors in numeric:
                if other != name and element in other and len(factors) == len(values):
                    if not other.startswith("a.") or name < other:
                        self.series[f"{name}*{other}"] = [a * b for a, b in zip(values, factors)]

    def _add_post(self, post: PostLists) -> None:
        for path, items in post.items():
            if items:
                for key, value in items[0].items():
                    if not _is_container(value):
                        self.series[f"p.{path[0]}.{path[2]}[j].{key}"] = [
                            item.get(key) for item in items
                        ]

    # -- aggregates and reverse lookup ---------------------------------------------------------

    def _finish(self) -> None:
        self.aggregates = self._aggregate()
        self.scalar_names: defaultdict[tuple, list[str]] = defaultdict(list)
        self.series_names: defaultdict[tuple, list[tuple[str, int]]] = defaultdict(list)
        self.aggregate_names: defaultdict[tuple, list[str]] = defaultdict(list)
        for name, value in self.scalars.items():
            self.scalar_names[value_key(value)].append(name)
        for name, values in self.series.items():
            for position, value in enumerate(values):
                self.series_names[value_key(value)].append((name, position))
        for name, value in self.aggregates.items():
            self.aggregate_names[value_key(value)].append(name)

    def _aggregate(self) -> dict[str, float]:
        sums = {
            f"sum({name})": sum(values)
            for name, values in self.series.items()
            if values and all(is_number(value) for value in values)
        }
        tails = {name: re.split(r"[.\[]", name.rstrip(")"))[-1] for name in sums}
        lengths = {
            name: value for name, value in self.scalars.items() if name.startswith("len(") and value
        }
        totals = dict(sums)
        for left in sums:
            from_post = "sum(p." in left
            for right in sums:
                if left == right or tails[left] != tails[right]:
                    continue
                if "a." in left or (from_post and "sum(p." not in right):
                    totals[f"{left}-{right}"] = sums[left] - sums[right]
        for name, value in list(totals.items()):
            for length, count in lengths.items():
                totals[f"{length}*({name})"] = value * count

        numeric = [(name, value) for name, value in self.scalars.items() if is_number(value)]
        for name, value in numeric:
            if not name.startswith("a."):
                continue
            field = "." + name[2:]
            for other, reference in numeric:
                if other.startswith("@") and other.endswith(field):
                    totals[f"({name}-{other})"] = value - reference
                if other.startswith("@(@"):
                    totals[f"{name}*{other}"] = value * reference
        totals.update(lengths)
        return totals
