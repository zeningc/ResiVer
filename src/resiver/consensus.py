"""Consensus over the state deltas of independent agent runs.

Several agents attempt the same task on separate copies of the state. Runs that end in the same
delta support each other. How much a run counts depends on the reliability of its agent, which is
estimated without labels from the agreement pattern over past tasks.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .residual import Discrepancy, compare
from .schema import StateSchema
from .state import LENGTH, Change, Entities, EntityKey, Path, State, as_entities, diff_states

#: Outcome class of a run that changed nothing.
EMPTY = 0
#: Marks an agent that did not run on a task.
ABSENT = -1


def episode_delta(
    before: State | Entities, after: State | Entities, schema: StateSchema | None = None
) -> dict[Path, tuple]:
    """Net effect of a whole episode as ``{path: (old, new)}``.

    Records created during the episode are renamed by content, so that two runs with the same effect
    have the same delta even if the store assigned different identifiers.
    """
    schema = schema or StateSchema()
    old, new = as_entities(before), as_entities(after)
    created = [key for key in new if key not in old]
    aliases: dict[EntityKey, str] = {}

    def rename(value: Any, field: str | None = None) -> Any:
        if isinstance(value, dict):
            return {key: rename(child, key) for key, child in value.items()}
        if isinstance(value, list):
            return [rename(child, field) for child in value]
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            return value
        collection = schema.referenced_collection(field) if field else None
        if collection is not None:
            return aliases.get((collection, str(value)), value)
        if isinstance(value, str) and not value.isdigit():
            return next(
                (alias for (_, identifier), alias in aliases.items() if identifier == value), value
            )
        return value

    aliases = dict.fromkeys(created, "<new>")
    content = {key: json.dumps(rename(new[key]), sort_keys=True, default=str) for key in created}
    ranks: Counter[str] = Counter()
    for key in sorted(created, key=lambda key: (key[0], content[key], key[1])):
        ranks[key[0]] += 1
        aliases[key] = f"<new {ranks[key[0]]}>"
    return {
        (path[0], aliases.get(path[:2], path[1]), *path[2:]): (
            before_value,
            rename(value, str(path[-1])),
        )
        for path, before_value, value in diff_states(old, new)
    }


def delta_signature(changes: Iterable[Change | tuple] | Mapping[Path, tuple]) -> str:
    """Canonical text of a delta. Two runs agree if their signatures are equal."""
    if isinstance(changes, Mapping):
        items = [(path, new) for path, (_, new) in changes.items()]
    else:
        items = [(path, new) for path, _, new in changes]
    entries = [[repr(path), _rounded(new)] for path, new in items if path[-1] != LENGTH]
    return json.dumps(sorted(entries, key=lambda entry: entry[0]), default=str) if entries else ""


def outcome_classes(signatures: Sequence[Sequence[Hashable | None]]) -> np.ndarray:
    """Encode signatures as integers per task.

    Rows are tasks and columns are agents. Falsy signatures map to ``EMPTY`` and ``None`` to
    ``ABSENT``.
    """
    encoded = np.empty((len(signatures), len(signatures[0])), dtype=int)
    for row, task in enumerate(signatures):
        classes: dict[Hashable, int] = {}
        for column, signature in enumerate(task):
            if signature is None:
                encoded[row, column] = ABSENT
            elif not signature:
                encoded[row, column] = EMPTY
            else:
                encoded[row, column] = classes.setdefault(signature, len(classes) + 1)
    return encoded


def _sigmoid(x: Any) -> Any:
    return 1 / (1 + np.exp(-x))


class ReliabilityEstimator:
    """Label-free estimate of how often each agent reaches the correct final state.

    A latent-class model is fitted with expectation maximisation. Every task has one unknown
    correct outcome. Agent ``m`` reaches it with probability ``r_m``. A failing run leaves the
    state unchanged with probability ``omission`` and otherwise lands on a wrong outcome that
    another failing run shares with probability ``collision``. Modelling omissions separately keeps
    idle agents from confirming each other.

    Attributes
    ----------
    reliability:
        Estimated ``r_m`` per agent.
    omission, collision, empty_prior:
        Estimated failure pattern, and the prior probability that the correct outcome is empty.
    """

    def __init__(
        self,
        iterations: int = 40,
        model_omissions: bool = True,
        prior: tuple[float, float] = (0.8, 0.15),
    ):
        self.iterations = iterations
        self.model_omissions = model_omissions
        self.prior_mean, self.prior_precision = prior
        self.omission, self.collision, self.empty_prior = 0.3, 0.1, 0.2
        self._logits = np.empty(0)

    @property
    def reliability(self) -> np.ndarray:
        return _sigmoid(self._logits)

    def posterior(
        self, outcomes: Sequence[int] | np.ndarray, agents: Sequence[int] | np.ndarray
    ) -> dict[int, float]:
        """Probability that each observed outcome of one task is correct.

        The key ``ABSENT`` holds the probability that no run found the correct outcome.
        """
        observed = np.asarray(outcomes)
        classes = sorted(set(observed.tolist()))
        nonempty = sum(c > 0 for c in classes)
        hit = np.clip(_sigmoid(self._logits[np.asarray(agents)]), 1e-4, 1 - 1e-4)
        log_hit, log_miss = np.log(hit), np.log1p(-hit)
        scores = []
        for candidate in [*classes, ABSENT]:
            if candidate == EMPTY:
                prior, miss = self.empty_prior, np.full(len(observed), np.log(self.collision))
            else:
                mass = self.collision if candidate > 0 else max(1 - self.collision * nonempty, 0.05)
                prior = (1 - self.empty_prior) * mass
                wrong = np.log((1 - self.omission) * self.collision)
                miss = np.where(observed == EMPTY, np.log(self.omission), wrong)
            scores.append(
                np.log(prior) + np.where(observed == candidate, log_hit, log_miss + miss).sum()
            )
        weights = np.exp(np.array(scores) - max(scores))
        return dict(zip([*classes, ABSENT], (weights / weights.sum()).tolist()))

    def fit(
        self, outcomes: np.ndarray, groups: Sequence[Hashable] | None = None
    ) -> ReliabilityEstimator:
        """Fit the model to a task-by-agent matrix from :func:`outcome_classes`.

        ``groups`` assigns agents to models. Agents of one group share their reliability.
        """
        outcomes = np.asarray(outcomes)
        tasks, agents = outcomes.shape
        labels = (
            np.arange(agents)
            if groups is None
            else np.unique(np.asarray(groups), return_inverse=True)[1]
        )
        self._logits = np.full(agents, self.prior_mean, dtype=float)
        self.omission, self.collision, self.empty_prior = 0.3, 0.1, 0.2
        runs = [(np.flatnonzero(row != ABSENT), row[row != ABSENT]) for row in outcomes]
        for _ in range(self.iterations):
            hits, counts = np.zeros(agents), np.zeros(agents)
            empty_mass = failures = omissions = shared = pairs = 0.0
            for present, observed in runs:
                posterior = self.posterior(observed, present)
                correct = np.array([posterior[c] for c in observed.tolist()])
                hits[present] += correct
                counts[present] += 1
                empty = posterior.get(EMPTY, 0.0)
                empty_mass += empty
                omitted = np.sum(observed == EMPTY) * (1 - empty)
                omissions += omitted
                failures += np.sum((1 - correct)[observed != EMPTY]) * (1 - empty) + omitted
                wrong = [
                    n * (1 - posterior[c])
                    for c, n in Counter(observed[observed != EMPTY].tolist()).items()
                ]
                total = sum(wrong)
                if total > 1:
                    shared += sum(n * max(n - 1, 0.0) for n in wrong)
                    pairs += total * (total - 1)
            self._update_reliability(hits, counts, labels)
            if self.model_omissions:
                self.omission = float(np.clip(omissions / max(failures, 1e-9), 0.02, 0.95))
            else:
                self.omission = max(self.collision, 0.02)
            self.collision = float(np.clip((shared + 1) / (pairs + 10), 0.01, 0.5))
            self.empty_prior = float(np.clip((empty_mass + 1) / (tasks + 5), 0.02, 0.9))
        return self

    def _update_reliability(self, hits: np.ndarray, counts: np.ndarray, labels: np.ndarray) -> None:
        """Newton steps on the penalised log-likelihood of the log-odds."""
        pooled_hits = np.bincount(labels, hits)[labels]
        pooled_counts = np.bincount(labels, counts)[labels]
        logits = self._logits.copy()
        for _ in range(8):
            p = _sigmoid(logits)
            gradient = (
                pooled_hits - pooled_counts * p - self.prior_precision * (logits - self.prior_mean)
            )
            curvature = pooled_counts * p * (1 - p) + self.prior_precision
            logits += np.clip(gradient / curvature, -1, 1)
        self._logits = np.clip(logits, -4, 6)


def self_witness_score(
    outcome: Hashable,
    others: Sequence[Hashable],
    reliability: float,
    other_reliability: Sequence[float],
) -> float:
    """Weighted share of runs that agree with ``outcome``.

    The verified run counts as one vote with weight one. Its own support is its reliability.
    """
    weights = np.asarray(other_reliability, dtype=float)
    agree = np.array([other == outcome for other in others], dtype=bool)
    return float((reliability + weights[agree].sum()) / (1 + weights.sum()))


@dataclass(frozen=True)
class ConsensusVerdict:
    """Result of comparing a run with its shadow replicas."""

    #: Support of the verified run between 0 and 1. For early stops, the lower bound at that point.
    score: float
    accepted: bool
    #: Names of the replicas that were executed, in order.
    replicas: tuple[str, ...]
    #: Reference delta, if a different outcome won with enough weight.
    reference: dict[Path, tuple] | None = None
    #: Name of the replica that produced the reference.
    winner: str | None = None
    discrepancies: tuple[Discrepancy, ...] = ()


class ConsensusVerifier:
    """Verifies a run against replicas of other agents.

    Parameters
    ----------
    reliability:
        Reliability per agent name, for example from :class:`ReliabilityEstimator`.
    threshold:
        Runs with a lower score are rejected.
    min_reference_weight:
        Weight share an outcome needs before it is proposed as the reference.
    """

    def __init__(
        self,
        reliability: Mapping[str, float],
        threshold: float = 0.5,
        min_reference_weight: float = 0.4,
    ):
        self.reliability = dict(reliability)
        self.threshold = threshold
        self.min_reference_weight = min_reference_weight

    def verify(
        self,
        agent: str,
        changes: Iterable[Change | tuple],
        replicas: Mapping[str, Callable[[], Iterable[Change | tuple]] | Iterable[Change | tuple]],
        early_stopping: bool = True,
        diagnose: bool = True,
    ) -> ConsensusVerdict:
        """Compare the delta of ``agent`` with those of ``replicas``.

        Replicas may be given as functions that run an agent on a forked state and return its
        delta. They are executed in order of decreasing reliability. With ``early_stopping``,
        execution ends as soon as the remaining replicas cannot change the decision. With
        ``diagnose``, a rejected run still gets all replicas, so that the proposed reference rests
        on every vote.
        """
        own = _as_delta(changes)
        own_signature = delta_signature(own)
        order = sorted(replicas, key=lambda name: (-self.reliability[name], name))
        weights = {name: self.reliability[name] for name in order}
        remaining = sum(weights.values())
        total = 1 + remaining

        support = self.reliability[agent]
        deltas: dict[str, dict[Path, tuple]] = {}
        votes: dict[str, float] = {own_signature: support}
        voters: dict[str, str] = {}
        for name in order:
            if early_stopping and support / total >= self.threshold:
                break
            if early_stopping and not diagnose and (support + remaining) / total < self.threshold:
                break
            replica = replicas[name]
            deltas[name] = _as_delta(replica() if callable(replica) else replica)
            signature = delta_signature(deltas[name])
            voters.setdefault(signature, name)
            votes[signature] = votes.get(signature, 0.0) + weights[name]
            support = votes[own_signature]
            remaining -= weights[name]

        verdict = ConsensusVerdict(
            support / total, support / total >= self.threshold, tuple(deltas)
        )
        best = max(votes, key=lambda signature: votes[signature])
        share = votes[best] / sum(votes.values())
        if verdict.accepted or best == own_signature or share < self.min_reference_weight:
            return verdict
        winner = voters[best]
        reference = deltas[winner]
        found = tuple(compare(own, reference))
        return replace(verdict, reference=reference, winner=winner, discrepancies=found)


def _as_delta(changes: Iterable[Change | tuple] | Mapping[Path, tuple]) -> dict[Path, tuple]:
    if isinstance(changes, Mapping):
        return dict(changes)
    return {tuple(path): (old, new) for path, old, new in changes}


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return value
