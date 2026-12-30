"""Final states of many agents on the same tasks, encoded for agent-side detection."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import KFold

from resiver import ReliabilityEstimator, delta_signature, outcome_classes

from .paths import fetch
from .replay import Episode


def call_signature(episode: Episode) -> str:
    """Canonical text of the successful writes of an episode, ignoring their order."""
    writes = [[c.tool, c.args] for c in episode.calls if c.write and not c.failed]
    return "\n".join(sorted(json.dumps(write, sort_keys=True) for write in writes))


@dataclass
class Outcomes:
    """Task-by-agent matrices. An agent is one model, or one trial of a model."""

    domain: str
    tasks: list[str]
    agents: list[str]
    #: Model of every agent.
    models: list[str]
    episodes: np.ndarray
    reference: dict[str, dict]
    #: Outcome class of the final state and of the sequence of writes.
    states: np.ndarray = field(init=False)
    writes: np.ndarray = field(init=False)
    failed: np.ndarray = field(init=False)
    #: The dialogue ended regularly and no call reported an error.
    clean: np.ndarray = field(init=False)
    #: Cross-validation fold of every task.
    fold: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.states = outcome_classes(
            [[delta_signature(e.delta) for e in row] for row in self.episodes]
        )
        self.writes = outcome_classes([[call_signature(e) for e in row] for row in self.episodes])
        self.failed = np.array([[not e.correct for e in row] for row in self.episodes])
        self.clean = np.array([[e.surface_clean for e in row] for row in self.episodes])
        self.fold = np.zeros(len(self.tasks), dtype=int)
        for number, (_, test) in enumerate(self.splits()):
            self.fold[test] = number

    @classmethod
    def load(cls, domain: str, trials: bool = False) -> Outcomes:
        records = fetch(f"{'trials' if trials else 'episodes'}_{domain}")
        tasks = sorted({episode.task for episode in records}, key=int)
        runs = sorted({(episode.model, episode.trial) for episode in records})
        grid = np.empty((len(tasks), len(runs)), dtype=object)
        row, column = {t: i for i, t in enumerate(tasks)}, {r: i for i, r in enumerate(runs)}
        for episode in records:
            grid[row[episode.task], column[(episode.model, episode.trial)]] = episode
        names = [f"{model} #{trial + 1}" if trials else model for model, trial in runs]
        return cls(
            domain, tasks, names, [model for model, _ in runs], grid, fetch(f"reference_{domain}")
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self.episodes.shape

    @property
    def accuracy(self) -> np.ndarray:
        return 1 - self.failed.mean(axis=0)

    def splits(self) -> list[tuple[np.ndarray, np.ndarray]]:
        folds = KFold(5, shuffle=True, random_state=0)
        return list(folds.split(np.zeros(len(self.tasks))))

    def estimators(
        self, model_omissions: bool = True, grouped: bool = False
    ) -> list[ReliabilityEstimator]:
        """One estimator per fold, fitted on the tasks of the other folds."""
        groups = self.models if grouped else None
        return [
            ReliabilityEstimator(model_omissions=model_omissions).fit(self.states[train], groups)
            for train, _ in self.splits()
        ]


def replica_draws(
    outcomes: Outcomes, count: int, rng: np.random.Generator
) -> Iterator[tuple[int, int, np.ndarray]]:
    """For every episode, ``count`` other agents on the same task."""
    tasks, agents = outcomes.shape
    for task in range(tasks):
        for agent in range(agents):
            others = rng.choice(agents - 1, count, replace=False)
            yield task, agent, others + (others >= agent)
