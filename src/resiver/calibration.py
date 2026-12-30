"""Calibration from clean data: visibility deadlines and expected false-alarm rates."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from .schema import StateSchema
from .synthesis import SynthesisConfig, group_calls, synthesise
from .trace import Trace


def conformal_quantile(values: Sequence[float], alpha: float) -> float:
    """Upper split-conformal quantile.

    A new value from the same distribution exceeds the result with probability at most ``alpha``.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")
    ordered = sorted(values)
    rank = math.ceil((len(ordered) + 1) * (1 - alpha))
    if rank > len(ordered):
        needed = math.ceil(1 / alpha) - 1
        raise ValueError(f"alpha={alpha} needs at least {needed} values, got {len(ordered)}")
    return ordered[rank - 1]


@dataclass(frozen=True)
class VisibilityDeadline:
    """Time after which a write that is still invisible counts as lost.

    ``seconds`` is chosen such that at most a fraction ``alpha`` of successful writes becomes
    visible later. Reads before the deadline are spaced geometrically, starting at ``first``.
    """

    seconds: float
    alpha: float | None = None
    first: float | None = None
    factor: float = 2.0

    @classmethod
    def calibrate(
        cls, lags: Sequence[float], alpha: float = 0.01, **options: Any
    ) -> VisibilityDeadline:
        """Deadline from observed delays between acknowledgement and visibility of a write."""
        return cls(conformal_quantile(lags, alpha), alpha, **options)

    def schedule(self) -> list[float]:
        """Times of the reads after the write, ending at the deadline."""
        if self.seconds <= 0:
            return [0.0]
        step = self.first if self.first is not None else self.seconds / 64
        times, now = [0.0], 0.0
        while now < self.seconds:
            now = min(now + step, self.seconds)
            times.append(now)
            step *= self.factor
        return times


@dataclass(frozen=True)
class AlarmEstimate:
    """Cross-validated share of recorded calls that a freshly learned contract flags."""

    tool: str
    calls: int
    alarms: int

    @property
    def rate(self) -> float:
        return self.alarms / self.calls if self.calls else 0.0

    @property
    def upper_bound(self) -> float:
        """One-sided 95% Wilson bound on the rate."""
        if not self.calls:
            return 1.0
        z, n, p = 1.6449, self.calls, self.rate
        centre = p + z * z / (2 * n)
        spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return min(1.0, (centre + spread) / (1 + z * z / n))


def estimate_alarms(
    traces: Iterable[Trace],
    schema: StateSchema | None = None,
    config: SynthesisConfig | None = None,
    folds: int = 5,
) -> list[AlarmEstimate]:
    """Expected false-alarm rate per tool, by cross-validation on recorded calls.

    If the traces contain faulty calls, correctly flagged faults count as alarms too, so the
    estimate is an upper bound.
    """
    config = config or SynthesisConfig()
    _, calls = group_calls(traces, schema, config.max_samples)
    estimates = []
    for tool, observations in calls.items():
        if len(observations) < max(config.min_samples, folds):
            continue
        alarms = 0
        for fold in range(folds):
            train = [call for i, call in enumerate(observations) if i % folds != fold]
            contract = synthesise(tool, train, config)
            alarms += sum(bool(contract.verify(call)) for call in observations[fold::folds])
        estimates.append(AlarmEstimate(tool, len(observations), alarms))
    return estimates
