"""The contract language: address programs, value expressions and their evaluation.

An *address* is a tuple of steps, one per path component. An *expression* computes the value written
at an address. Both are plain tuples of strings and integers, which keeps them hashable, orderable
and directly serialisable.

Address steps
    ``(CONST, name)``          fixed collection or field name
    ``(SCALAR, fact)``         value of a scalar fact
    ``(EACH, series)``         ``j``-th value of a series
    ``(MATCH, field, name)``   position of the list element whose ``field`` equals an argument,
                               either a scalar or the ``j``-th value of a series
    ``(APPEND,)``              ``j``-th position past the end of the list
    ``(OFFSET, k)``            ``k``-th position past the end of the list
    ``(POSITION,)``            ``j``-th position of the list
    ``(OPEN,)``                every key of an open map
    ``(GENERATED,)``           identifier created by the call
    ``(ANY,)``                 not explained

Expressions
    ``(CONST, json)``          constant
    ``(SCALAR, fact)``         scalar fact
    ``(EACH, series)``         ``j``-th value of a series
    ``(SUM, aggregate[, -1])`` aggregate, optionally negated
    ``(ABS, aggregate)``       absolute value of an aggregate
    ``(NEG, fact, kind)``      negated scalar or series value
    ``(SCALE, k, aggregate)``  integer multiple of an aggregate
    ``(ADD, sign, kind, x)``   old value plus or minus a constant, fact, aggregate or series sum
    ``(PUSH, fact)``           old list with one element appended
    ``(EXTEND, fact)``         old list with all elements of another list appended
    ``(INSERT, fact)``         old list with one element appended unless it is present
    ``(REMOVE, fact)``         old list without one element
    ``(NOT,)``                 negation of the old flag
    ``(DELETE,)``              field removed
    ``(GENERATED,)``           identifier created by the call
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from .observation import Observation
from .state import NEW, Path, is_number, lookup, value_key

CONST, SCALAR, EACH = "C", "S", "J"
MATCH, APPEND, OFFSET, POSITION, OPEN, GENERATED, ANY = (
    "MATCH",
    "APP",
    "OFF",
    "POS",
    "KEY",
    "FRESH",
    "ANY",
)
SUM, ABS, NEG, SCALE, ADD, NOT, DELETE = "G", "ABS", "NEG", "K", "ADD", "NOT", "DEL"
PUSH, EXTEND, INSERT, REMOVE = "PUSH", "EXT", "INS", "REM"

Step = tuple
Address = tuple[Step, ...]
Expression = tuple
Program = tuple[Address, Expression]
#: Series positions that lead to one path. ``None`` if the address does not iterate.
Binding = frozenset[int] | None

KEY_SLOT = "{k}"
MAX_NAMES_PER_STEP = 8
MAX_ADDRESSES = 200
MAX_SCALE = 1000


class _Undefined:
    """Result of an expression whose operands are not available."""

    def __repr__(self) -> str:
        return "UNDEFINED"

    def __bool__(self) -> bool:
        return False


UNDEFINED: Any = _Undefined()


def encode_constant(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=False)


# -- cost --------------------------------------------------------------------------------------

_EXPRESSION_COST = {
    CONST: 1.0,
    SCALAR: 0.5,
    EACH: 0.5,
    SUM: 3.0,
    NEG: 1.0,
    ADD: 1.0,
    ABS: 3.5,
    SCALE: 3.5,
    PUSH: 1.0,
    EXTEND: 1.0,
    INSERT: 1.3,
    REMOVE: 1.0,
    NOT: 1.0,
    GENERATED: 0.2,
    DELETE: 0.2,
}


def program_cost(address: Address, expression: Expression) -> float:
    """Description length: operators, reference hops and name lengths."""
    names = " ".join(operand for operand in expression[1:] if isinstance(operand, str))
    cost = _EXPRESSION_COST.get(expression[0], 2.0)
    cost += 0.6 * names.count("@") + 0.01 * len(names)
    if "sum(p." in names or names.startswith("p."):
        cost += 4.0
    for step in address:
        if step[0] in (SCALAR, EACH):
            cost += 0.2 + 0.5 * step[1].count("@") + 0.005 * len(step[1])
        elif step[0] == POSITION:
            cost += 0.6
        elif step[0] == OFFSET:
            cost += 0.7
        elif step[0] == MATCH:
            cost += 0.1 + 0.003 * len(step[2])
    return cost


# -- enumeration -------------------------------------------------------------------------------


def append_offset(call: Observation, path: Path) -> int | None:
    """Distance past the old end of the first list on ``path``.

    ``None`` if the path does not extend an existing list.
    """
    for i, component in enumerate(path):
        if isinstance(component, int):
            size = _list_size(call, path[:i])
            return component - size if size is not None and component >= size else None
    return None


def _list_size(call: Observation, path: Path) -> int | None:
    """Length of a list before the call. A list that an existing record lacks counts as empty."""
    items = lookup(call.pre, path)
    if isinstance(items, list):
        return len(items)
    return 0 if items is None and path[:2] in call.pre else None


def enumerate_addresses(call: Observation, path: Path) -> Iterator[tuple[Address, Binding]]:
    """All addresses that evaluate to ``path``."""
    options = [_step_options(call, path, i) for i in range(len(path))]
    for combination in itertools.islice(itertools.product(*options), MAX_ADDRESSES):
        binding: Binding = None
        for _, positions in combination:
            if positions is not None:
                binding = positions if binding is None else binding & positions
        if binding is None or binding:
            yield tuple(step for step, _ in combination), binding


def _step_options(call: Observation, path: Path, i: int) -> list[tuple[Step, Binding]]:
    component = path[i]
    if i == 0:
        return [((CONST, component), None)]
    if component == NEW:
        return [((GENERATED,), None)]
    if isinstance(component, int):
        return _position_options(call, path, i)
    if path[i - 1] in call.schema.open_maps:
        return [((OPEN,), None)]
    facts = call.facts
    options: list[tuple[Step, Binding]] = []
    is_identifier = call.schema.is_identifier(component)
    if not is_identifier and i > 1:
        options.append(((CONST, component), None))
    if is_identifier or len(component) > 3 or i == 1:
        keys = [value_key(component)]
        if i == 1 and component.isdigit():
            keys.append(value_key(int(component)))
        for key in keys:
            options += [((SCALAR, name), None) for name in facts.scalar_names.get(key, ())]
            positions: defaultdict[str, set[int]] = defaultdict(set)
            for name, position in facts.series_names.get(key, ()):
                if not name.startswith("p."):
                    positions[name].add(position)
            options += [((EACH, name), frozenset(positions[name])) for name in sorted(positions)]
    options = options[:MAX_NAMES_PER_STEP]
    return options if options else [((ANY,), None)]


def _position_options(call: Observation, path: Path, i: int) -> list[tuple[Step, Binding]]:
    position: int = path[i]
    items = lookup(call.pre, path[:i]) or []
    size = _list_size(call, path[:i])
    options: list[tuple[Step, Binding]] = []
    if size is not None and position >= size:
        options.append(((APPEND,), frozenset([position - size])))
        options.append(((OFFSET, position - size), None))
    options.append(((POSITION,), frozenset([position])))
    if position < len(items) and isinstance(items[position], dict):
        for field, value in items[position].items():
            if not call.schema.is_key(field, value):
                continue
            positions: defaultdict[str, list[int]] = defaultdict(list)
            for name, j in call.facts.series_names.get(value_key(value), ()):
                if name.startswith("a."):
                    positions[name].append(j)
            twins = [
                k
                for k, item in enumerate(items)
                if isinstance(item, dict) and item.get(field) == value
            ]
            rank = twins.index(position)
            for name, matches in positions.items():
                if rank < len(matches):
                    options.append(((MATCH, field, name), frozenset([matches[rank]])))
            if rank == 0:
                names = call.facts.scalar_names.get(value_key(value), ())
                options += [((MATCH, field, name), None) for name in names if name.startswith("a.")]
    return options


def enumerate_expressions(
    call: Observation, path: Path, old: Any, new: Any, binding: Binding
) -> set[Expression]:
    """All expressions that evaluate to ``new`` at ``path``."""
    found = _expressions(call, old, new, binding)
    own = f"p.{path[0]}.{path[2]}[j].{path[-1]}" if len(path) > 4 else None
    found = {
        expression
        for expression in found
        if not any(
            isinstance(operand, str)
            and (operand.startswith("p.") or (own is not None and own in operand))
            for operand in expression[1:]
        )
    }
    if len(path) > 2 and path[-2] in call.schema.open_maps:
        suffix = f".{path[-1]}"
        found = {
            (e[0], e[1][: -len(suffix)] + "." + KEY_SLOT)
            if e[0] in (SCALAR, EACH) and e[1].endswith(suffix)
            else e
            for e in found
        }
    return found


def _expressions(call: Observation, old: Any, new: Any, binding: Binding) -> set[Expression]:
    if new is None:
        return {(DELETE,)}
    if new == NEW:
        return {(GENERATED,)}
    facts = call.facts
    key = value_key(new)
    found: set[Expression] = {(CONST, encode_constant(new))}
    found.update((SCALAR, name) for name in facts.scalar_names.get(key, ()))
    if binding:
        found.update((EACH, name) for name, j in facts.series_names.get(key, ()) if j in binding)
    if isinstance(new, bool):
        if isinstance(old, bool):
            found.add((NOT,))
    elif is_number(new):
        found |= _numeric_expressions(call, old, new, binding)
    elif isinstance(new, list) and (old is None or isinstance(old, list)):
        found |= _list_expressions(call, old or [], new)
    return found


def _list_expressions(call: Observation, old: list, new: list) -> set[Expression]:
    names = call.facts.scalar_names
    size = len(old)
    if new[:size] == old and len(new) > size:
        tail = new[size:]
        found: set[Expression] = {(EXTEND, name) for name in names.get(value_key(tail), ())}
        if len(tail) == 1:
            if tail[0] == NEW:
                return found | {(PUSH, NEW)}
            for name in names.get(value_key(tail[0]), ()):
                found.add((PUSH, name))
                if tail[0] not in old:
                    found.add((INSERT, name))
        return found
    dropped = [item for item in old if item not in new]
    if dropped and new == [item for item in old if item != dropped[0]]:
        return {(REMOVE, name) for name in names.get(value_key(dropped[0]), ())}
    return set()


def _numeric_expressions(
    call: Observation, old: Any, new: float, binding: Binding
) -> set[Expression]:
    facts = call.facts
    same, opposite = value_key(new), value_key(-new)
    found: set[Expression] = set()
    found.update((SUM, name) for name in facts.aggregate_names.get(same, ()))
    found.update((SUM, name, -1) for name in facts.aggregate_names.get(opposite, ()))
    if new >= 0:
        found.update(
            (ABS, name) for key in (same, opposite) for name in facts.aggregate_names.get(key, ())
        )
    found.update((NEG, name, SCALAR) for name in facts.scalar_names.get(opposite, ()))
    if binding:
        found.update(
            (NEG, name, EACH) for name, j in facts.series_names.get(opposite, ()) if j in binding
        )
    for name, value in facts.aggregates.items():
        if name[0] == "(" and abs(value) > 1e-9:
            ratio = new / value
            if abs(ratio - round(ratio)) < 1e-9 and 2 <= abs(ratio) <= MAX_SCALE:
                found.add((SCALE, round(ratio), name))
    if is_number(old):
        for sign in (1, -1):
            difference = sign * (new - old)
            key = value_key(difference)
            found.add((ADD, sign, CONST, encode_constant(round(difference, 2))))
            found.update((ADD, sign, SCALAR, name) for name in facts.scalar_names.get(key, ()))
            found.update((ADD, sign, SUM, name) for name in facts.aggregate_names.get(key, ()))
            if binding:
                for name, values in facts.series.items():
                    if all(j < len(values) and is_number(values[j]) for j in binding):
                        if abs(sum(values[j] for j in binding) - difference) < 0.006:
                            found.add((ADD, sign, EACH, name))
    return found


# -- evaluation --------------------------------------------------------------------------------


def evaluate(call: Observation, expression: Expression, binding: Binding, path: Path) -> Any:
    """Value of ``expression`` at ``path``, or ``UNDEFINED``."""
    facts, operator = call.facts, expression[0]
    old = lookup(call.pre, path)
    if operator in (SCALAR, EACH) and expression[1].endswith("." + KEY_SLOT):
        name = expression[1][: -len(KEY_SLOT)] + str(path[-1])
        if operator == SCALAR:
            return facts.scalars.get(name)
        return facts.series[name][min(binding)] if name in facts.series and binding else None
    try:
        value = _evaluate(facts, expression, binding, old)
    except (KeyError, IndexError, TypeError, ValueError):
        return UNDEFINED
    return round(value, 9) if isinstance(value, float) else value


def _evaluate(facts: Any, expression: Expression, binding: Any, old: Any) -> Any:
    operator = expression[0]
    if operator == DELETE:
        return None
    if operator == CONST:
        return json.loads(expression[1])
    if operator == GENERATED:
        return NEW
    if operator == SCALAR:
        return facts.scalars[expression[1]]
    if operator == EACH:
        return facts.series[expression[1]][min(binding)]
    if operator == NOT:
        return not old
    if operator == SUM:
        return facts.aggregates[expression[1]] * (expression[2] if len(expression) > 2 else 1)
    if operator == ABS:
        return abs(facts.aggregates[expression[1]])
    if operator == NEG:
        name = expression[1]
        return -(
            facts.scalars[name] if expression[2] == SCALAR else facts.series[name][min(binding)]
        )
    if operator == SCALE:
        return expression[1] * facts.aggregates[expression[2]]
    if operator in (PUSH, EXTEND, INSERT, REMOVE):
        operand = NEW if expression[1] == NEW else facts.scalars[expression[1]]
        return _edit_list(operator, old or [], operand)
    if operator == ADD:
        if not is_number(old):
            return UNDEFINED
        _, sign, kind, operand = expression
        if kind == CONST:
            amount = float(operand)
        elif kind == SCALAR:
            amount = facts.scalars[operand]
        elif kind == SUM:
            amount = facts.aggregates[operand]
        else:
            amount = sum(facts.series[operand][j] for j in binding)
        return old + sign * amount
    raise ValueError(f"unknown operator {operator!r}")


def _edit_list(operator: str, items: list, operand: Any) -> list:
    if operator == EXTEND:
        return [*items, *operand]
    if operator == REMOVE:
        return [item for item in items if item != operand]
    if operator == INSERT and operand in items:
        return items
    return [*items, operand]


def resolve(
    call: Observation,
    address: Address,
    expressions: Sequence[Expression] = (),
    length_of: str | None = None,
) -> dict[Path, Binding]:
    """Execute an address program: every path it denotes with the series positions leading to it.

    ``length_of`` names a series with as many elements as the address has positions. It is needed if
    neither the address nor the expressions refer to a series.
    """
    keys = _open_keys(call, expressions) if any(step[0] == OPEN for step in address) else None
    found: dict[Path, set[int | None]] = {}
    for j in _iterations(call, address, expressions, length_of):
        path = _resolve_one(call, address, j)
        if path is None:
            continue
        if keys is None:
            found.setdefault(path, set()).add(j)
            continue
        slot = path.index(KEY_SLOT)
        node = lookup(call.pre, path[:slot])
        present = dict.fromkeys(node) if isinstance(node, dict) else {}
        for key in [*present, *(key for key in keys(j) if key not in present)]:
            found.setdefault((*path[:slot], key, *path[slot + 1 :]), set()).add(j)
    return {
        path: None if positions == {None} else frozenset(j for j in positions if j is not None)
        for path, positions in found.items()
    }


def iteration_names(
    call: Observation, address: Address, expressions: Sequence[Expression]
) -> list[str]:
    """Series that determine how often an address is instantiated."""
    series = call.facts.series
    names = [step[-1] for step in address if step[0] in (EACH, MATCH) and "[j]" in step[-1]]
    if names or not any(step[0] in (APPEND, POSITION) for step in address):
        return names
    operands = [operand for e in expressions for operand in e[1:] if isinstance(operand, str)]
    names = [operand for operand in operands if operand in series]
    if not names:
        stems = [
            operand[: -len(KEY_SLOT)] for operand in operands if operand.endswith("." + KEY_SLOT)
        ]
        names = [name for stem in stems for name in series if name.startswith(stem)][:1]
    return names


def _iterations(
    call: Observation, address: Address, expressions: Sequence[Expression], length_of: str | None
) -> Iterable[int | None]:
    names = iteration_names(call, address, expressions)
    if not names and not any(step[0] in (APPEND, POSITION) for step in address):
        return [None]
    if not names:
        if length_of is None:
            return range(1)
        names = [length_of]
    series = call.facts.series
    lengths = [len(series[name]) for name in names if name in series]
    return range(min(lengths, default=0))


def _resolve_one(call: Observation, address: Address, j: int | None) -> Path | None:
    facts = call.facts
    path: list[Any] = []
    for step in address:
        operator = step[0]
        component: Any = None
        if operator == CONST:
            component = step[1]
        elif operator == GENERATED:
            component = NEW
        elif operator == OPEN:
            component = KEY_SLOT
        elif operator == SCALAR:
            component = facts.scalars.get(step[1])
        elif operator == EACH:
            values = facts.series.get(step[1], ())
            component = values[j] if j is not None and j < len(values) else None
        elif operator == POSITION:
            component = j
        elif operator in (APPEND, OFFSET):
            items = lookup(call.pre, tuple(path))
            size = len(items) if isinstance(items, list) else 0
            component = size + ((j or 0) if operator == APPEND else step[1])
        elif operator == MATCH:
            component = _matching_position(call, lookup(call.pre, tuple(path)), step, j)
        if component is None:
            return None
        if len(path) == 1 and is_number(component):
            component = str(component)
        path.append(component)
    return tuple(path)


def _matching_position(call: Observation, items: Any, step: Step, j: int | None) -> int | None:
    _, field, name = step
    if not isinstance(items, list):
        return None
    if name in call.facts.series:
        values = call.facts.series[name]
        if j is None or j >= len(values):
            return None
        wanted, rank = values[j], values[:j].count(values[j])
    else:
        wanted, rank = call.facts.scalars.get(name), 0
    candidates = [
        k for k, item in enumerate(items) if isinstance(item, dict) and item.get(field) == wanted
    ]
    return candidates[rank] if rank < len(candidates) and wanted is not None else None


def _open_keys(call: Observation, expressions: Sequence[Expression]) -> Any:
    """Keys that the value expressions provide for an open map, per iteration."""
    stems = [
        operand[: -len(KEY_SLOT)]
        for expression in expressions
        for operand in expression[1:2]
        if isinstance(operand, str) and operand.endswith("." + KEY_SLOT)
    ]
    facts = call.facts

    def keys(j: int | None) -> list[str]:
        found: dict[str, None] = {}
        for stem in stems:
            for name, values in facts.series.items():
                if name.startswith(stem) and (
                    j is None or (j < len(values) and values[j] is not None)
                ):
                    found.setdefault(name[len(stem) :])
            for name, value in facts.scalars.items():
                if name.startswith(stem):
                    if (
                        not isinstance(value, list)
                        or j is None
                        or (j < len(value) and value[j] is not None)
                    ):
                        found.setdefault(name[len(stem) :])
        return list(found)

    return keys


# -- rendering ---------------------------------------------------------------------------------


def render_address(address: Address) -> str:
    parts = []
    for step in address:
        operator = step[0]
        if operator == CONST:
            parts.append(step[1])
        elif operator in (SCALAR, EACH):
            parts.append(f"{{{step[1]}}}")
        elif operator == MATCH:
            parts.append(f"[{step[1]} = {step[2]}]")
        elif operator == APPEND:
            parts.append("[end+j]")
        elif operator == OFFSET:
            parts.append(f"[end+{step[1]}]" if step[1] else "[end]")
        elif operator == POSITION:
            parts.append("[j]")
        elif operator == OPEN:
            parts.append(KEY_SLOT)
        else:
            parts.append("<new>" if operator == GENERATED else "?")
    return "/".join(parts).replace("/[", "[")


def render_expression(expression: Expression) -> str:
    operator = expression[0]
    if operator in (CONST, SCALAR, EACH, SUM):
        return ("-" if len(expression) > 2 else "") + str(expression[1])
    if operator == ABS:
        return f"abs({expression[1]})"
    if operator == NEG:
        return f"-{expression[1]}"
    if operator == SCALE:
        return f"{expression[1]}*{expression[2]}"
    if operator == ADD:
        operand = f"sum({expression[3]})" if expression[2] == EACH else expression[3]
        return f"old {'+' if expression[1] > 0 else '-'} {operand}"
    if operator in (PUSH, EXTEND, INSERT, REMOVE):
        pattern = {
            PUSH: "old ++ [{}]",
            EXTEND: "old ++ {}",
            INSERT: "old with {}",
            REMOVE: "old without {}",
        }
        return pattern[operator].format(expression[1])
    return {NOT: "not old", DELETE: "<absent>", GENERATED: "<new>"}[operator]
