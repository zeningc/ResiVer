"""Contract synthesis from recorded calls.

Changes are grouped by path skeleton. For every group the synthesiser enumerates the programs that
explain each change, counts how many calls each program explains, and keeps the cheapest program
whose support reaches ``1 - tolerance``. The tolerance makes the search robust to faulty calls in
the traces. Groups without a common program are split by append position, explained by two
branches, or recorded as opaque. Finally a guard is fitted for every rule that would otherwise fire
too often.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, NamedTuple

from .contract import Contract, ContractSet, Rule, agrees, mentions_argument
from .guards import Predicate, fit_guard, true_predicates
from .observation import Observation
from .programs import (
    ANY,
    APPEND,
    CONST,
    DELETE,
    EACH,
    GENERATED,
    MATCH,
    NOT,
    OFFSET,
    POSITION,
    SCALAR,
    UNDEFINED,
    Address,
    Binding,
    Expression,
    Program,
    append_offset,
    enumerate_addresses,
    enumerate_expressions,
    iteration_names,
    program_cost,
    resolve,
)
from .schema import StateSchema
from .state import Path, lookup, value_key
from .trace import Trace

_cost = lru_cache(maxsize=1 << 18)(program_cost)


@dataclass(frozen=True)
class SynthesisConfig:
    """Search parameters.

    Parameters
    ----------
    tolerance:
        Fraction of calls a rule may leave unexplained.
    max_samples:
        Calls used per tool.
    relational:
        Allow facts from referenced records. Without it only arguments and constants are used.
    stratified:
        If no program explains all calls, accept one that is exact on calls with one list element.
    max_alternatives:
        Equally supported programs kept per rule.
    support_weight:
        Cost units per unit of support when programs are ranked.
    min_samples:
        Tools with fewer calls get no contract.
    """

    tolerance: float = 0.1
    max_samples: int = 400
    relational: bool = True
    stratified: bool = True
    max_alternatives: int = 12
    support_weight: float = 60.0
    min_samples: int = 10

    alternative_margin: float = 4.0
    min_single_calls: int = 10
    max_domain: int = 3
    min_domain_samples: int = 20


class _Atom(NamedTuple):
    call: Observation
    path: Path
    old: Any
    new: Any
    number: int


class _Group(NamedTuple):
    skeleton: Path
    offset: int | None
    atoms: list[_Atom]


#: Rules that explain a group, and groups that still have to be explained.
_Outcome = tuple[list[Rule], list[_Group]]


def synthesise(
    tool: str, calls: Sequence[Observation], config: SynthesisConfig | None = None
) -> Contract:
    """Learn the contract of one tool."""
    return _Synthesiser(tool, calls, config or SynthesisConfig()).run()


def group_calls(
    traces: Iterable[Trace], schema: StateSchema | None, limit: int
) -> tuple[StateSchema, dict[str, list[Observation]]]:
    """Observations per tool. A missing schema is inferred from the recorded pre-states."""
    hints = getattr(traces, "schema", None)
    traces = list(traces)
    if schema is None:
        schema = StateSchema.infer((trace.pre for trace in traces), hints)
    calls: defaultdict[str, list[Observation]] = defaultdict(list)
    for trace in traces:
        if len(calls[trace.tool]) < limit:
            calls[trace.tool].append(trace.observe(schema))
    return schema, dict(sorted(calls.items()))


def learn_contracts(
    traces: Iterable[Trace],
    schema: StateSchema | None = None,
    config: SynthesisConfig | None = None,
) -> ContractSet:
    """Learn a contract for every tool with enough recorded calls."""
    config = config or SynthesisConfig()
    schema, calls = group_calls(traces, schema, config.max_samples)
    result = ContractSet(schema)
    for tool, observations in calls.items():
        if len(observations) >= config.min_samples:
            result.add(synthesise(tool, observations, config))
    return result


def _is_unary(program: Program) -> bool:
    address, expression = program
    if any(step[0] == EACH and "@" in step[1] for step in address):
        return False
    if expression[0] in (SCALAR, EACH):
        return expression[1].startswith(("a.", "sorted(a."))
    return expression[0] in (CONST, DELETE, GENERATED, NOT)


def _uses(address: Address, *operators: str) -> bool:
    return any(step[0] in operators for step in address)


class _Synthesiser:
    def __init__(self, tool: str, calls: Sequence[Observation], config: SynthesisConfig):
        self.tool = tool
        self.calls = list(calls[: config.max_samples])
        self.config = config
        self.threshold = 1 - config.tolerance
        self.guard_target = 1 - config.tolerance / 2

    def run(self) -> Contract:
        groups: defaultdict[Path, list[_Atom]] = defaultdict(list)
        for index, call in enumerate(self.calls):
            for path, (old, new) in call.delta.items():
                groups[call.schema.skeleton(path)].append(_Atom(call, path, old, new, index))
        pending = [_Group(skeleton, None, atoms) for skeleton, atoms in groups.items()]
        rules: list[Rule] = []
        while pending:
            group = pending.pop(0)
            explained, finer = self._explain(group)
            rules += [self._with_occurrence(self._with_length(rule, group)) for rule in explained]
            pending += finer
        for call in self.calls:
            call.guard_cache.clear()
        return Contract(self.tool, tuple(rules), len(self.calls), self._ignored_arguments(rules))

    # -- one group -----------------------------------------------------------------------------

    def _explain(self, group: _Group) -> _Outcome:
        """Rules for the group, or a finer partition of it. Both are empty if it is negligible."""
        size = len(group.atoms)
        programs = [self._programs(atom, group.offset) for atom in group.atoms]
        support = Counter(program for found in programs for program in found)
        shared = [
            (program, count)
            for program, count in support.items()
            if count >= self.threshold * size
            and (group.offset is not None or not _uses(program[0], OFFSET))
        ]
        stratified = False
        if not shared and self.config.stratified and group.offset is None:
            shared = self._stratified_program(group, programs, support)
            stratified = bool(shared)

        occurrences = len({atom.number for atom in group.atoms})
        rare = occurrences < max(2, 0.34 * self.config.tolerance * len(self.calls))
        offsets = {append_offset(atom.call, atom.path) for atom in group.atoms}
        if shared:
            return self._single_program(
                group, programs, shared, stratified, rare, occurrences, offsets
            )
        if rare:
            return [], []
        if group.offset is None and None not in offsets and 1 < len(offsets) <= 4:
            return [], self._split(group)
        conditional = self._two_branches(group, programs)
        if conditional is not None:
            return [conditional], []
        return self._several_targets(group, programs) or [self._opaque(group, programs)], []

    def _programs(self, atom: _Atom, offset: int | None) -> set[Program]:
        found: set[Program] = set()
        for address, binding in enumerate_addresses(atom.call, atom.path):
            if offset is not None and _uses(address, APPEND, POSITION):
                continue
            for expression in enumerate_expressions(
                atom.call, atom.path, atom.old, atom.new, binding
            ):
                if self.config.relational or _is_unary((address, expression)):
                    found.add((address, expression))
        return found

    def _rank(self, program: Program, count: int, size: int) -> tuple[float, str]:
        return _cost(*program) - self.config.support_weight * count / size, str(program)

    def _single_program(
        self,
        group: _Group,
        programs: list[set[Program]],
        shared: list[tuple[Program, int]],
        stratified: bool,
        rare: bool,
        occurrences: int,
        offsets: set[int | None],
    ) -> _Outcome:
        size = len(group.atoms)
        most = max(count for _, count in shared)
        shared = [(program, count) for program, count in shared if count >= most - 0.01 * size]
        best, count = min(shared, key=lambda item: self._rank(item[0], item[1], size))
        address, expression = best
        if rare and expression[0] == CONST:
            return [], []
        unexplained = {
            atom.number for atom, found in zip(group.atoms, programs) if best not in found
        }
        if len(unexplained) > self.config.tolerance * occurrences and not stratified:
            # The exceptions are few but systematic, such as one extra record per call.
            rules = self._several_targets(group, programs)
            if rules:
                return rules, []
        if group.offset is None and max(offset or 0 for offset in offsets) > 0:
            if self._conflates_appended(address, expression):
                return [], self._split(group)
        limit = _cost(*best) + self.config.alternative_margin
        alternatives = [
            program
            for program, n in shared
            if n >= count and program != best and _cost(*program) <= limit
        ]
        rule = Rule(
            group.skeleton,
            address,
            (expression,),
            offset=group.offset,
            alternatives=self._cheapest(alternatives),
            support=count / size,
            samples=size,
            stratified=stratified,
        )
        return [rule], []

    def _cheapest(self, programs: list[Program]) -> tuple[Program, ...]:
        ordered = sorted(programs, key=lambda program: (_cost(*program), str(program)))
        return tuple(ordered[: self.config.max_alternatives])

    @staticmethod
    def _conflates_appended(address: Address, expression: Expression) -> bool:
        """Several appended records share a program that does not depend on the position."""
        return (
            _uses(address, APPEND)
            and not _uses(address, EACH)
            and expression[0] != CONST
            and not any(
                isinstance(operand, str) and "[j]" in operand and not operand.startswith("sum")
                for operand in expression[1:]
            )
        )

    @staticmethod
    def _split(group: _Group) -> list[_Group]:
        parts: defaultdict[int | None, list[_Atom]] = defaultdict(list)
        for atom in group.atoms:
            parts[append_offset(atom.call, atom.path)].append(atom)
        return [_Group(group.skeleton, offset, atoms) for offset, atoms in parts.items()]

    def _stratified_program(
        self, group: _Group, programs: list[set[Program]], support: Counter
    ) -> list[tuple[Program, int]]:
        """Element-wise program that is exact on single-element calls.

        A tool that mishandles longer lists still behaves correctly on lists of length one, so these
        calls reveal the intended per-element effect.
        """
        single = [i for i, atom in enumerate(group.atoms) if atom.call.cardinality == 1]
        if len(single) < self.config.min_single_calls:
            return []
        counts = Counter(
            program
            for i in single
            for program in programs[i]
            if _uses(program[0], MATCH, EACH) and program[1][0] == EACH
        )
        candidates = [
            (program, count)
            for program, count in counts.items()
            if count >= self.threshold * len(single) and support[program] >= 0.5 * len(group.atoms)
        ]
        if not candidates:
            return []
        best, _ = min(candidates, key=lambda item: (-item[1], _cost(*item[0]), str(item[0])))
        return [(best, support[best])]

    def _two_branches(self, group: _Group, programs: list[set[Program]]) -> Rule | None:
        """Two value expressions on one address, separated by a guard if possible."""
        size = len(group.atoms)
        addresses = self._address_support(group, programs)
        if not addresses:
            return None
        candidates = [a for a, count in addresses.items() if count >= self.threshold * size]
        if not candidates:
            candidates = [min(addresses, key=lambda a: (-addresses[a], str(a)))]
        candidates.sort(key=lambda a: (_cost(a, (CONST,)), str(a)))

        best: tuple[Address, list[Expression], float, list[set[Expression]]] | None = None
        for address in candidates[:4]:
            values = [{expression for a, expression in found if a == address} for found in programs]
            chosen, unexplained = self._cover(values, size)
            covered = 1 - unexplained / size
            if chosen and (best is None or covered > best[2] + 0.01):
                best = (address, chosen, covered, values)
        if best is None or best[2] < self.threshold:
            return None
        address, chosen, covered, values = best
        if covered < 1 and all(expression[0] == CONST for expression in chosen):
            return None
        rule = Rule(
            group.skeleton,
            address,
            tuple(chosen),
            offset=group.offset,
            support=covered,
            samples=size,
        )
        if len(chosen) < 2:
            return rule
        first: list[frozenset[Predicate]] = []
        second: list[frozenset[Predicate]] = []
        for atom, found in zip(group.atoms, values):
            if (chosen[0] in found) != (chosen[1] in found):
                binding = resolve(atom.call, address, chosen).get(atom.path)
                (first if chosen[0] in found else second).append(
                    true_predicates(atom.call, binding)
                )
        if first and second:
            fitted = fit_guard(first, second, self.guard_target)
            if fitted.guard is not None and fitted.accuracy >= self.guard_target:
                return replace(rule, branch=fitted.guard)
        share = sum(chosen[1] in found for found in values) / size
        if chosen[1][0] == CONST and chosen[0][0] != CONST and share < 0.5:
            return None
        return rule

    def _several_targets(self, group: _Group, programs: list[set[Program]]) -> list[Rule]:
        """One program per role if a call writes the same field of several records.

        A transfer lowers the balance of one account and raises that of another. No single program
        explains both changes, but each role has its own.
        """
        size = len(group.atoms)
        calls = {atom.number for atom in group.atoms}

        def share(atoms: set[int]) -> float:
            """Share of calls that contain at least one of the atoms."""
            return len({group.atoms[i].number for i in atoms}) / len(calls)

        covered: defaultdict[Program, set[int]] = defaultdict(set)
        for i, found in enumerate(programs):
            for program in found:
                if not _uses(program[0], ANY, OFFSET):
                    covered[program].add(i)
        candidates = {program: atoms for program, atoms in covered.items() if share(atoms) >= 0.2}
        chosen: list[Program] = []
        remaining = set(range(size))
        while candidates and len(chosen) < 4 and share(remaining) > self.config.tolerance:
            gain = {program: atoms & remaining for program, atoms in candidates.items()}
            best = min(gain, key=lambda program: self._rank(program, len(gain[program]), size))
            if share(gain[best]) < 0.1:
                break
            chosen.append(best)
            remaining -= gain[best]
        if len(chosen) < 2 or share(remaining) > self.config.tolerance:
            return []
        rules = []
        for best in chosen:
            limit = _cost(*best) + self.config.alternative_margin
            alternatives = [
                program
                for program, atoms in candidates.items()
                if program != best and atoms >= candidates[best] and _cost(*program) <= limit
            ]
            rules.append(
                Rule(
                    group.skeleton,
                    best[0],
                    (best[1],),
                    offset=group.offset,
                    alternatives=self._cheapest(alternatives),
                    support=len(candidates[best]) / size,
                    samples=size,
                    shares_skeleton=True,
                )
            )
        return rules

    def _cover(self, values: list[set[Expression]], size: int) -> tuple[list[Expression], int]:
        """Greedy choice of up to two expressions, and the number of unexplained changes."""
        chosen: list[Expression] = []
        remaining = values
        for _ in range(2):
            counts = Counter(expression for found in remaining for expression in found)
            if not counts:
                break
            best = min(counts, key=lambda e: self._rank(((), e), counts[e], size))
            if counts[best] < 0.03 * size:
                break
            chosen.append(best)
            remaining = [found for found in remaining if best not in found]
        return chosen, len(remaining)

    @staticmethod
    def _address_support(group: _Group, programs: list[set[Program]]) -> Counter:
        return Counter(
            address
            for found in programs
            for address in {address for address, _ in found}
            if group.offset is not None or not _uses(address, OFFSET)
        )

    def _opaque(self, group: _Group, programs: list[set[Program]]) -> Rule:
        size = len(group.atoms)
        values = {value_key(atom.new) for atom in group.atoms}
        small = len(values) <= self.config.max_domain and size >= self.config.min_domain_samples
        addresses = self._address_support(group, programs)
        address = (
            min(addresses, key=lambda a: (-addresses[a], _cost(a, (CONST,)), str(a)))
            if addresses
            else tuple((ANY,) for _ in group.skeleton)
        )
        return Rule(
            group.skeleton,
            address,
            offset=group.offset,
            samples=size,
            domain=frozenset(values) if small else None,
        )

    def _with_length(self, rule: Rule, group: _Group) -> Rule:
        """Find out how many list elements a rule writes if its program does not say so."""
        if not _uses(rule.address, POSITION, APPEND):
            return rule
        counts = Counter(atom.number for atom in group.atoms)
        if max(counts.values()) == 1:
            return rule
        calls = {atom.number: atom.call for atom in group.atoms}
        if any(iteration_names(call, rule.address, rule.expressions) for call in calls.values()):
            return rule
        matches = Counter(
            name
            for number, call in calls.items()
            for name, values in call.facts.series.items()
            if len(values) == counts[number] and not name.startswith("p.")
        )
        names = [name for name, count in matches.items() if count >= self.threshold * len(calls)]
        if names:
            name = min(names, key=lambda name: (name.count("@"), len(name), name))
            return replace(rule, length_of=name)
        steps = ((ANY,) if step[0] in (POSITION, APPEND) else step for step in rule.address)
        return replace(rule, address=tuple(steps))

    # -- occurrence ----------------------------------------------------------------------------

    def _with_occurrence(self, rule: Rule) -> Rule:
        """Make sure that the rule only predicts changes that happened.

        If no guard separates the cases, an equally supported program may still do so. Adding a tag
        that is already present, for example, leaves the list as it was.
        """
        fitted = self._fit_occurrence(rule)
        if fitted.mandatory or not rule.addressable:
            return fitted
        for address, expression in rule.alternatives:
            other = self._fit_occurrence(replace(rule, address=address, expressions=(expression,)))
            if other.mandatory and other.guard is None:
                return other
        return fitted

    def _fit_occurrence(self, rule: Rule) -> Rule:
        if not rule.addressable:
            present = sum(
                any(call.schema.skeleton(path) == rule.skeleton for path in call.delta)
                for call in self.calls
            )
            return replace(
                rule, mandatory=False, always_present=present >= self.guard_target * len(self.calls)
            )
        happened: list[tuple[Observation, Binding]] = []
        absent: list[tuple[Observation, Binding]] = []
        for call in self.calls:
            for path, binding in rule.paths(call).items():
                changed = path in call.delta
                if not changed and not rule.opaque:
                    values, old = rule.values(call, path, binding), lookup(call.pre, path)
                    if values[0] is UNDEFINED or any(agrees(value, old) for value in values):
                        continue
                (happened if changed else absent).append((call, binding))
        if len(absent) <= 0.5 * self.config.tolerance * max(1, len(happened)):
            return rule
        if not happened:
            return replace(rule, mandatory=False)
        fitted = fit_guard(
            [true_predicates(call, binding) for call, binding in happened],
            [true_predicates(call, binding) for call, binding in absent],
            self.guard_target,
        )
        if fitted.guard is not None and fitted.accuracy >= self.guard_target:
            return replace(rule, guard=fitted.guard)
        return replace(rule, mandatory=False)

    def _ignored_arguments(self, rules: Sequence[Rule]) -> tuple[str, ...]:
        if any(rule.opaque for rule in rules):
            return ()  # an argument may contribute to a value that is not explained
        ignored = []
        for name in sorted({name for call in self.calls for name in call.args}):
            if mentions_argument(rules, name):
                continue
            values = Counter(repr(call.args.get(name)) for call in self.calls)
            if len(values) > 1 and max(values.values()) <= 0.9 * len(self.calls):
                ignored.append(name)
        return tuple(ignored)
