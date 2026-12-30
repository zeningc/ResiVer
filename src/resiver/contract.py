"""Effect contracts: executable descriptions of what a tool does to the state."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path as FilePath
from typing import Any

from .guards import Guard
from .observation import Delta, Observation
from .programs import (
    ANY,
    UNDEFINED,
    Address,
    Binding,
    Expression,
    Program,
    append_offset,
    evaluate,
    render_address,
    render_expression,
    resolve,
)
from .residual import Discrepancy, Kind, Residual
from .schema import StateSchema
from .state import Path, lookup, same_value, value_key

FORMAT_VERSION = 1


def agrees(value: Any, target: Any) -> bool:
    """Does the computed ``value`` match the ``target`` read from a state?"""
    if value is UNDEFINED:
        return False
    return value is target or same_value(value, target)


@dataclass(frozen=True)
class Rule:
    """One line of a contract: where a tool writes, what it writes, and when."""

    skeleton: Path
    address: Address
    #: Value expressions. Empty if the field is opaque; two if ``branch`` selects between them.
    expressions: tuple[Expression, ...] = ()
    #: Selects ``expressions[0]`` if it holds and ``expressions[1]`` otherwise.
    branch: Guard | None = None
    #: Condition under which the rule fires.
    guard: Guard | None = None
    #: The change must be present whenever the guard holds.
    mandatory: bool = True
    #: Restricts the rule to the ``offset``-th appended record.
    offset: int | None = None
    #: Series with one element per position, for rules such as "every new line has status open".
    length_of: str | None = None
    #: Other programs that explained the samples equally well.
    alternatives: tuple[Program, ...] = ()
    #: Fraction of samples explained, and their number.
    support: float = 0.0
    samples: int = 0
    #: Learned from calls with a single list element and generalised to longer lists.
    stratified: bool = False
    #: Values seen for an opaque field, if few.
    domain: frozenset | None = None
    #: The field changes on every call although its address is not explained.
    always_present: bool = False
    #: Several rules cover the skeleton, for example the two sides of a transfer. Paths outside the
    #: address of this rule are left to the others.
    shares_skeleton: bool = False

    @property
    def opaque(self) -> bool:
        return not self.expressions

    @property
    def addressable(self) -> bool:
        return not any(step[0] == ANY for step in self.address)

    def paths(self, call: Observation) -> dict[Path, Binding]:
        if not self.addressable:
            return {}
        return resolve(call, self.address, self.expressions, self.length_of)

    def values(self, call: Observation, path: Path, binding: Binding) -> list[Any]:
        """Admissible values at ``path``. The first one is the reference."""
        expressions = self.expressions
        if self.branch is not None:
            expressions = (expressions[0] if self.branch.holds(call, binding) else expressions[1],)
        return [evaluate(call, expression, binding, path) for expression in expressions]

    def fires(self, call: Observation, binding: Binding) -> bool:
        return self.guard is None or self.guard.holds(call, binding)

    def admits(self, call: Observation, path: Path, value: Any) -> bool:
        """Does an alternative program produce ``value`` at ``path``?"""
        for address, expression in self.alternatives:
            paths = resolve(call, address, (expression,), self.length_of)
            if path in paths:
                computed = evaluate(call, expression, paths[path], path)
                if computed is not UNDEFINED and same_value(computed, value):
                    return True
        return False

    def names(self) -> set[str]:
        """Names of all facts the rule refers to."""
        programs = [(self.address, expression) for expression in self.expressions or ((),)]
        names = {
            operand
            for address, expression in (*programs, *self.alternatives)
            for part in (*address, expression)
            for operand in part[1:]
            if isinstance(operand, str)
        }
        if self.length_of is not None:
            names.add(self.length_of)
        for guard in (self.guard, self.branch):
            if guard is not None:
                for (name, _, operand), _ in guard.literals:
                    names |= {name, str(operand)}
        return names

    def render(self) -> str:
        target = render_address(self.address)
        if self.offset is not None:
            target += f"  (appended #{self.offset})"
        if self.opaque:
            value = (
                "one of " + ", ".join(sorted(repr(v) for _, v in self.domain))
                if self.domain
                else "<opaque>"
            )
        elif self.branch is not None:
            first, second = map(render_expression, self.expressions)
            value = f"{first} if {self.branch.render()} else {second}"
        else:
            value = " | ".join(map(render_expression, self.expressions))
        text = f"{target} := {value}"
        if self.length_of is not None:
            text += f"  for each {self.length_of}"
        if self.guard is not None:
            text += f"  when {self.guard.render()}"
        if not self.mandatory:
            text += "  (optional)"
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "skeleton": list(self.skeleton),
            "address": [list(step) for step in self.address],
            "expressions": [list(expression) for expression in self.expressions],
            "branch": self.branch.to_dict() if self.branch else None,
            "guard": self.guard.to_dict() if self.guard else None,
            "mandatory": self.mandatory,
            "offset": self.offset,
            "length_of": self.length_of,
            "alternatives": [
                [[list(step) for step in address], list(e)] for address, e in self.alternatives
            ],
            "support": round(self.support, 4),
            "samples": self.samples,
            "stratified": self.stratified,
            "domain": sorted(map(list, self.domain), key=repr) if self.domain is not None else None,
            "always_present": self.always_present,
            "shares_skeleton": self.shares_skeleton,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Rule:
        return cls(
            skeleton=tuple(data["skeleton"]),
            address=tuple(tuple(step) for step in data["address"]),
            expressions=tuple(tuple(expression) for expression in data["expressions"]),
            branch=Guard.from_dict(data["branch"]) if data["branch"] else None,
            guard=Guard.from_dict(data["guard"]) if data["guard"] else None,
            mandatory=data["mandatory"],
            offset=data["offset"],
            length_of=data["length_of"],
            alternatives=tuple(
                (tuple(tuple(step) for step in a), tuple(e)) for a, e in data["alternatives"]
            ),
            support=data["support"],
            samples=data["samples"],
            stratified=data["stratified"],
            domain=frozenset(map(tuple, data["domain"])) if data["domain"] is not None else None,
            always_present=data["always_present"],
            shares_skeleton=data["shares_skeleton"],
        )


@dataclass(frozen=True)
class Contract:
    """The effect of one tool, learned from recorded calls."""

    tool: str
    rules: tuple[Rule, ...] = ()
    samples: int = 0
    #: Arguments that vary between calls but influence neither an address, a value nor a guard.
    ignored_arguments: tuple[str, ...] = ()

    def expected(self, call: Observation) -> Delta:
        """Execute the contract: the reference delta of ``call``."""
        delta: Delta = {}
        for rule in self.rules:
            if not rule.mandatory or rule.opaque:
                continue
            for path, binding in rule.paths(call).items():
                if not rule.fires(call, binding):
                    continue
                value, old = rule.values(call, path, binding)[0], lookup(call.pre, path)
                if value is not UNDEFINED and not agrees(value, old):
                    delta[path] = (old, value)
        call.guard_cache.clear()
        return delta

    def verify(self, call: Observation) -> Residual:
        """Typed residual between the observed delta and the contract."""
        found: list[Discrepancy] = []
        explained: set[Path] = set()
        skeletons = {path: call.schema.skeleton(path) for path in call.delta}
        for rule in self.rules:
            expected = rule.paths(call)
            observed = {
                path: new
                for path, (_, new) in call.delta.items()
                if skeletons[path] == rule.skeleton
                and (rule.offset is None or append_offset(call, path) == rule.offset)
            }
            for path, value in observed.items():
                if path not in explained and (path in expected or not rule.shares_skeleton):
                    explained.add(path)
                    found += self._check_change(rule, call, path, value, expected)
            if rule.always_present and not observed:
                found.append(Discrepancy(Kind.MISSING, rule.skeleton, "<any>", None))
            if rule.mandatory:
                for path, binding in expected.items():
                    if path not in observed:
                        found += self._check_absence(rule, call, path, binding)
        found += [
            Discrepancy(Kind.UNEXPECTED, path, None, new)
            for path, (_, new) in call.delta.items()
            if path not in explained
        ]
        call.guard_cache.clear()
        return Residual(self.tool, tuple(found))

    @staticmethod
    def _check_change(
        rule: Rule, call: Observation, path: Path, value: Any, expected: Mapping[Path, Binding]
    ) -> list[Discrepancy]:
        if rule.opaque:
            if rule.domain is not None and value_key(value) not in rule.domain:
                return [Discrepancy(Kind.MISMATCH, path, "<known value>", value)]
            if expected and rule.mandatory and path not in expected:
                return [Discrepancy(Kind.UNEXPECTED, path, None, value)]
            return []
        if expected and path not in expected:
            if rule.admits(call, path, value):
                return []
            return [Discrepancy(Kind.UNEXPECTED, path, None, value)]
        values = rule.values(call, path, expected.get(path))
        if any(agrees(candidate, value) for candidate in values) or rule.admits(call, path, value):
            return []
        reference = "<undefined>" if values[0] is UNDEFINED else values[0]
        return [Discrepancy(Kind.MISMATCH, path, reference, value)]

    @staticmethod
    def _check_absence(
        rule: Rule, call: Observation, path: Path, binding: Binding
    ) -> list[Discrepancy]:
        old, reference = lookup(call.pre, path), "<any>"
        if not rule.opaque:
            values = rule.values(call, path, binding)
            if any(agrees(value, old) for value in values) or all(
                value is UNDEFINED for value in values
            ):
                return []
            reference = values[0]
        if not rule.fires(call, binding) or rule.admits(call, path, old):
            return []
        return [Discrepancy(Kind.MISSING, path, reference, None)]

    def render(self) -> str:
        lines = [f"{self.tool}  ({self.samples} calls)"]
        lines += [f"  {rule.render()}" for rule in self.rules]
        if self.ignored_arguments:
            lines.append(f"  ignored arguments: {', '.join(self.ignored_arguments)}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "samples": self.samples,
            "ignored_arguments": list(self.ignored_arguments),
            "rules": [rule.to_dict() for rule in self.rules],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Contract:
        return cls(
            tool=data["tool"],
            rules=tuple(Rule.from_dict(rule) for rule in data["rules"]),
            samples=data["samples"],
            ignored_arguments=tuple(data["ignored_arguments"]),
        )


@dataclass
class ContractSet:
    """Contracts of several tools that share a state schema."""

    schema: StateSchema = field(default_factory=StateSchema)
    contracts: dict[str, Contract] = field(default_factory=dict)

    def __contains__(self, tool: str) -> bool:
        return tool in self.contracts

    def __getitem__(self, tool: str) -> Contract:
        return self.contracts[tool]

    def __iter__(self) -> Iterator[Contract]:
        return iter(self.contracts.values())

    def __len__(self) -> int:
        return len(self.contracts)

    def add(self, contract: Contract) -> None:
        self.contracts[contract.tool] = contract

    def observe(self, args: Mapping[str, Any], pre: Any, changes: Iterable[Any]) -> Observation:
        return Observation(args, pre, changes, self.schema)

    def verify(self, tool: str, call: Observation) -> Residual:
        """Residual of ``call``. Tools without a contract yield ``covered=False``."""
        if tool not in self.contracts:
            return Residual(tool, covered=False)
        return self.contracts[tool].verify(call)

    def render(self) -> str:
        return "\n\n".join(contract.render() for contract in self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT_VERSION,
            "schema": self.schema.to_dict(),
            "contracts": [contract.to_dict() for contract in self],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContractSet:
        if data.get("format") != FORMAT_VERSION:
            raise ValueError(f"unsupported contract format: {data.get('format')!r}")
        contracts = [Contract.from_dict(item) for item in data["contracts"]]
        return cls(
            StateSchema.from_dict(data["schema"]),
            {contract.tool: contract for contract in contracts},
        )

    def save(self, path: str | FilePath) -> None:
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        FilePath(path).write_text(text + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | FilePath) -> ContractSet:
        return cls.from_dict(json.loads(FilePath(path).read_text(encoding="utf-8")))


def mentions_argument(rules: Iterable[Rule], argument: str) -> bool:
    """Does any rule refer to ``argument``?"""
    pattern = re.compile(rf"a\.{re.escape(argument)}(?![A-Za-z0-9_])")
    return any(pattern.search(name) for rule in rules for name in rule.names())
