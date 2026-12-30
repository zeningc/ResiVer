"""Occurrence guards: when does a rule fire?"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .observation import Observation
from .programs import Binding
from .state import is_number, value_key

#: ``(fact, relation, operand)``
Predicate = tuple[str, str, Any]

MAX_LITERAL_LENGTH = 24
_LENGTH_PENALTY = 0.0004
_REFINEMENT_GAIN = 0.005


@dataclass(frozen=True)
class Guard:
    """One literal, or two literals joined by ``and`` / ``or``."""

    literals: tuple[tuple[Predicate, bool], ...]
    disjunctive: bool = False

    def accepts(self, truths: Collection[Predicate]) -> bool:
        outcomes = ((predicate in truths) != negated for predicate, negated in self.literals)
        return any(outcomes) if self.disjunctive else all(outcomes)

    def holds(self, call: Observation, binding: Binding) -> bool:
        return self.accepts(true_predicates(call, binding))

    def render(self) -> str:
        texts = []
        for (name, relation, operand), negated in self.literals:
            right = operand if relation == "same" else repr(operand)
            text = {
                "exists": f"exists {name}",
                "null": f"{name} is absent",
                "==": f"{name} == {right}",
                "same": f"{name} == {right}",
            }.get(relation, f"{name} {relation} {operand}")
            texts.append(f"not ({text})" if negated else text)
        return (" or " if self.disjunctive else " and ").join(texts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "literals": [[list(predicate), negated] for predicate, negated in self.literals],
            "disjunctive": self.disjunctive,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Guard:
        literals = tuple((tuple(predicate), negated) for predicate, negated in data["literals"])
        return cls(literals, data["disjunctive"])


def true_predicates(call: Observation, binding: Binding) -> frozenset[Predicate]:
    """All predicates of the guard vocabulary that hold for one iteration of a call."""
    j = min(binding) if binding else None
    if j not in call.guard_cache:
        call.guard_cache[j] = frozenset(_predicates(call, j))
    return call.guard_cache[j]


def _predicates(call: Observation, j: int | None) -> set[Predicate]:
    facts, is_identifier = call.facts, call.schema.is_identifier

    def categorical(value: Any) -> bool:
        if isinstance(value, bool):
            return True
        return (
            isinstance(value, str) and len(value) <= MAX_LITERAL_LENGTH and not is_identifier(value)
        )

    truths: set[Predicate] = set()
    for name, value in facts.scalars.items():
        if categorical(value):
            truths.add((name, "==", value))
        if name.startswith("a.") and isinstance(value, str):
            field = "." + name[2:]
            for other in facts.scalar_names.get(value_key(value), ()):
                if other.startswith("@") and other.endswith(field):
                    truths.add((name, "same", other))
    if j is not None:
        for name, values in facts.series.items():
            if j >= len(values):
                continue
            value = values[j]
            if value is None:
                truths.add((name, "null", None))
            elif categorical(value):
                truths.add((name, "==", value))
            if "<" in name and value is not None:
                truths.add((name.split(">")[0] + ">", "exists", None))
    for name, value in facts.aggregates.items():
        if name.startswith("sum(p.") or not is_number(value):
            continue
        if value > 1e-9:
            truths.add((name, ">", 0))
        if abs(value) > 1e-9:
            truths.add((name, "!=", 0))
    return truths


@dataclass(frozen=True)
class FittedGuard:
    guard: Guard | None
    accuracy: float


def fit_guard(
    positive: Sequence[frozenset[Predicate]],
    negative: Sequence[frozenset[Predicate]],
    target: float,
) -> FittedGuard:
    """Guard with the best balanced accuracy, refined by a second literal if below ``target``."""
    best = _best_literal(positive, negative)
    if best.guard is None or best.accuracy >= target or not negative:
        return best
    first = best.guard.literals[0]
    for disjunctive in (False, True):
        keep = [s for s in positive if best.guard.accepts(s) != disjunctive]
        drop = [s for s in negative if best.guard.accepts(s) != disjunctive]
        if not keep or not drop:
            continue
        second = _best_literal(keep, drop)
        if second.guard is None:
            continue
        candidate = Guard((first, second.guard.literals[0]), disjunctive)
        accuracy = 0.5 * (
            sum(map(candidate.accepts, positive)) / len(positive)
            + sum(not candidate.accepts(s) for s in negative) / len(negative)
        )
        if accuracy > best.accuracy + _REFINEMENT_GAIN:
            best = FittedGuard(candidate, accuracy)
    return best


def _best_literal(
    positive: Sequence[frozenset[Predicate]], negative: Sequence[frozenset[Predicate]]
) -> FittedGuard:
    in_positive = Counter(predicate for truths in positive for predicate in truths)
    in_negative = Counter(predicate for truths in negative for predicate in truths)
    n_positive, n_negative = max(len(positive), 1), max(len(negative), 1)
    best_score, best, best_accuracy = 0.0, None, 0.0
    for predicate in sorted({*in_positive, *in_negative}, key=repr):
        hits = in_positive[predicate] / n_positive
        rejections = (len(negative) - in_negative[predicate]) / n_negative
        inverse = (
            (len(positive) - in_positive[predicate]) / n_positive,
            in_negative[predicate] / n_negative,
        )
        for negated, (sensitivity, specificity) in enumerate(((hits, rejections), inverse)):
            accuracy = 0.5 * (sensitivity + specificity)
            score = accuracy - _LENGTH_PENALTY * len(predicate[0])
            if score > best_score:
                best_score, best_accuracy = score, accuracy
                best = Guard(((predicate, bool(negated)),))
    return FittedGuard(best, best_accuracy)
