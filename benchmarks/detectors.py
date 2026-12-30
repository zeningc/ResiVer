"""Tool-side detectors under a common interface.

``fit`` receives observations of one tool. ``flag`` decides whether an observation is faulty. None
of the detectors sees labels.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest

from resiver import Contract, Observation, SynthesisConfig, synthesise
from resiver.state import is_number, value_key

from .environments import leaves
from .tcr_state import ResidualDetector


class Detector:
    def fit(self, calls: Sequence[Observation]) -> Detector:
        return self

    def prepare(self, calls: Sequence[Observation]) -> None:
        """Announces the calls whose variants will be passed to :meth:`flag`."""

    def flag(self, call: Observation) -> bool:
        raise NotImplementedError


class StatusCheck(Detector):
    """Trusts the response. All calls in the study reported success."""

    def flag(self, call: Observation) -> bool:
        return False


class StateChanged(Detector):
    """Requires any change."""

    def flag(self, call: Observation) -> bool:
        return call.is_empty


class ArgumentEcho(Detector):
    """Requires arguments that usually show up in the written records to show up."""

    def fit(self, calls: Sequence[Observation]) -> ArgumentEcho:
        counts: Counter[str] = Counter()
        for call in calls:
            visible = self._visible(call)
            counts.update(name for name, value in call.args.items() if self._echoed(value, visible))
        self.expected = [name for name, count in counts.items() if count >= 0.98 * len(calls)]
        return self

    def flag(self, call: Observation) -> bool:
        visible = self._visible(call)
        return any(not self._echoed(call.args.get(name), visible) for name in self.expected)

    @staticmethod
    def _echoed(value: Any, visible: set) -> bool:
        return all(value_key(leaf) in visible for leaf in leaves(value))

    @staticmethod
    def _visible(call: Observation) -> set:
        """Values that were written, and values of the records named by the arguments."""
        named = {leaf for leaf in leaves(call.args) if isinstance(leaf, str)}
        written = [new for _, new in call.delta.values() if new is not None]
        records = [
            record
            for (collection, identifier), record in call.pre.items()
            if identifier in named and collection not in call.schema.static_collections
        ]
        return {value_key(leaf) for value in (*written, *records) for leaf in leaves(value)}


class DeltaTemplate(Detector):
    """Accepts exactly the combinations of changed fields seen in the traces."""

    def fit(self, calls: Sequence[Observation]) -> DeltaTemplate:
        self.known = {self._template(call) for call in calls}
        return self

    def flag(self, call: Observation) -> bool:
        return self._template(call) not in self.known

    @staticmethod
    def _template(call: Observation) -> frozenset:
        return frozenset(call.schema.skeleton(path) for path in call.delta)


class DeltaForest(Detector):
    """Isolation forest over counts and values per changed field.

    Values that are not numbers are encoded by their frequency in the training calls.
    """

    def fit(self, calls: Sequence[Observation]) -> DeltaForest:
        changes = [
            (call.schema.skeleton(path), new)
            for call in calls
            for path, (_, new) in call.delta.items()
        ]
        skeletons = sorted({skeleton for skeleton, _ in changes}, key=str)
        self.columns = {skeleton: i for i, skeleton in enumerate(skeletons)}
        self.totals = Counter(skeleton for skeleton, _ in changes)
        self.values = Counter((skeleton, value_key(new)) for skeleton, new in changes)
        features = np.array([self._features(call) for call in calls])
        self.model = IsolationForest(n_estimators=100, random_state=0).fit(features)
        self.threshold = np.quantile(self.model.score_samples(features), 0.05)
        return self

    def flag(self, call: Observation) -> bool:
        return bool(self.model.score_samples([self._features(call)])[0] < self.threshold)

    def _features(self, call: Observation) -> np.ndarray:
        features = np.zeros(3 * len(self.columns) + 1)
        for path, (old, new) in call.delta.items():
            skeleton = call.schema.skeleton(path)
            column = self.columns.get(skeleton)
            if column is None:
                features[-1] += 1
                continue
            features[3 * column] += 1
            if is_number(new):
                features[3 * column + 1] = new
                features[3 * column + 2] = new - (old if is_number(old) else 0)
            else:
                frequency = self.values[(skeleton, value_key(new))] / self.totals[skeleton]
                features[3 * column + 1] = frequency
        return features


class ContractDetector(Detector):
    """Verification against a synthesised contract."""

    def __init__(self, **options: Any):
        self.config = SynthesisConfig(**options)

    def fit(self, calls: Sequence[Observation]) -> ContractDetector:
        self.contract: Contract = synthesise("tool", calls, self.config)
        return self

    def flag(self, call: Observation) -> bool:
        return bool(self.contract.verify(call))


OURS = "ResiVer"

DETECTORS: dict[str, Callable[[], Detector]] = {
    "Status check": StatusCheck,
    "State-changed": StateChanged,
    "Argument echo": ArgumentEcho,
    "Isolation forest": DeltaForest,
    "Delta template": DeltaTemplate,
    "TCR-State": ResidualDetector,
    "Unary invariants": lambda: ContractDetector(relational=False),
    OURS: ContractDetector,
}


def flags(detector: Detector, calls: Iterable[Observation]) -> np.ndarray:
    return np.array([detector.flag(call) for call in calls], dtype=bool)
