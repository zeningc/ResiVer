"""TCR-State: cross-fitted conditional residuals of the state delta.

Follows the residual construction of TRACE. Every numeric summary of a delta is a target whose
conditional median and conditional absolute deviation are estimated with cross-fitted L1 gradient
boosting from the call and the pre-state. The clipped standardised residuals are aggregated by their
root mean square.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np

from resiver import Observation
from resiver.state import NEW, is_number, value_key

from .environments import leaves

FOLDS = 5
CLIP = 10.0
FALSE_ALARM_RATE = 0.05
MAX_COLUMNS = 150
PARAMETERS = {
    "objective": "l1",
    "n_estimators": 80,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_child_samples": 5,
    "verbose": -1,
    "n_jobs": 1,
    "random_state": 0,
}

warnings.filterwarnings("ignore", message="X does not have valid feature names")


class _Conditional:
    """Median and scale of one target given the call."""

    def __init__(self, features: np.ndarray, target: np.ndarray, fold: np.ndarray):
        spread = 1.4826 * np.median(np.abs(target - np.median(target)))
        self.floor = max(0.1 * (spread if spread > 0 else target.std()), 0.01)
        self.constant = float(np.median(target))
        self.medians: list[lgb.LGBMRegressor] = []
        self.scales: list[lgb.LGBMRegressor] = []
        if np.ptp(target) < 1e-9 or features.shape[1] == 0:
            centre, scale = np.full(len(target), self.constant), np.full(len(target), self.floor)
        else:
            centre = self._cross_fit(features, target, fold, self.medians)
            deviation = self._cross_fit(features, np.abs(target - centre), fold, self.scales)
            scale = np.maximum(1.4826 * deviation, self.floor)
        self.residuals = np.clip((target - centre) / scale, -CLIP, CLIP)

    @staticmethod
    def _cross_fit(features, target, fold, models) -> np.ndarray:
        predictions = np.zeros(len(target))
        for k in range(FOLDS):
            train = fold != k
            model = lgb.LGBMRegressor(**PARAMETERS).fit(features[train], target[train])
            predictions[~train] = model.predict(features[~train])
            models.append(model)
        return predictions

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.medians:
            return np.full(len(features), self.constant), np.full(len(features), self.floor)
        centre = np.mean([model.predict(features) for model in self.medians], axis=0)
        deviation = np.mean([model.predict(features) for model in self.scales], axis=0)
        return centre, np.maximum(1.4826 * deviation, self.floor)


class ResidualDetector:
    def fit(self, calls: Sequence[Observation]) -> ResidualDetector:
        rows = [self._facts(call) for call in calls]
        self._choose_columns(rows)
        skeletons = {call.schema.skeleton(path) for call in calls for path in call.delta}
        self.skeletons = sorted(skeletons, key=str)
        features = self._design(rows)
        targets = np.array([self._targets(call) for call in calls])
        fold = np.random.default_rng(0).permutation(len(calls)) % FOLDS
        self.models = [_Conditional(features, targets[:, i], fold) for i in range(targets.shape[1])]
        residuals = np.column_stack([model.residuals for model in self.models])
        self.threshold = np.quantile(self._score(residuals), 1 - FALSE_ALARM_RATE)
        self._predictions: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        return self

    def prepare(self, calls: Sequence[Observation]) -> None:
        """Predict medians and scales once per call. They do not depend on the observed delta."""
        features = self._design([self._facts(call) for call in calls])
        centres, scales = zip(*(model.predict(features) for model in self.models))
        for call, centre, scale in zip(calls, np.column_stack(centres), np.column_stack(scales)):
            self._predictions[id(call.args)] = centre, scale

    def flag(self, call: Observation) -> bool:
        if id(call.args) not in self._predictions:
            self.prepare([call])
        centre, scale = self._predictions[id(call.args)]
        residuals = np.clip((self._targets(call) - centre) / scale, -CLIP, CLIP)
        return bool(self._score(residuals[None])[0] > self.threshold + 1e-9)

    @staticmethod
    def _score(residuals: np.ndarray) -> np.ndarray:
        return np.sqrt((residuals**2).mean(axis=1))

    @staticmethod
    def _facts(call: Observation) -> dict[str, Any]:
        """Numeric facts, and short text facts prefixed with ``c:``."""
        row: dict[str, Any] = {}
        for name, value in call.facts.scalars.items():
            if isinstance(value, (int, float)):
                row[name] = float(value)
            elif isinstance(value, str) and len(value) <= 24:
                row[f"c:{name}"] = value
        for name, value in call.facts.aggregates.items():
            if "sum(p." not in name:
                row[name] = float(value)
        return row

    def _choose_columns(self, rows: list[dict[str, Any]]) -> None:
        present = Counter(name for row in rows for name in row)
        common = [name for name, count in present.items() if count >= 0.8 * len(rows)]
        self.codes: dict[str, dict[str, int]] = {}
        self.columns: list[str] = []
        for name in sorted(common, key=lambda name: (len(name), name)):
            values = {row[name] for row in rows if name in row}
            if len(values) < 2:
                continue
            if name.startswith("c:"):
                if len(values) > 12:
                    continue
                self.codes[name] = {value: code for code, value in enumerate(sorted(values))}
            self.columns.append(name)
        self.columns = self.columns[:MAX_COLUMNS]

    def _design(self, rows: list[dict[str, Any]]) -> np.ndarray:
        design = np.full((len(rows), len(self.columns)), np.nan)
        for i, row in enumerate(rows):
            for j, name in enumerate(self.columns):
                if row.get(name) is not None:
                    value = row[name]
                    design[i, j] = self.codes[name].get(value, -1) if name in self.codes else value
        return design

    def _targets(self, call: Observation) -> np.ndarray:
        """Count, numeric change, copied arguments and known records per changed field."""
        supplied = {value_key(leaf) for leaf in leaves(call.args)}
        summaries = {skeleton: [0.0] * 4 for skeleton in self.skeletons}
        unknown = 0
        for path, (old, new) in call.delta.items():
            summary = summaries.get(call.schema.skeleton(path))
            if summary is None:
                unknown += 1
                continue
            summary[0] += 1
            if is_number(new):
                summary[1] += new - (old if is_number(old) else 0)
            summary[2] += value_key(new) in supplied
            summary[3] += path[:2] in call.pre or path[1] == NEW
        return np.array([*(x for s in self.skeletons for x in summaries[s]), unknown])
