"""Prevalence of silent failures, decisions at a fixed threshold, diagnosis, repair and ablation."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from resiver import ConsensusVerifier, Kind, self_witness_score
from resiver.residual import compare

from .detectors import OURS
from .episodes import Outcomes, replica_draws
from .field_vote import FIELD_VOTE, elect, field_codes
from .paths import save_table
from .replay import EPISODE_DOMAINS

DETAIL_TOOLS = {
    "get_order_details": "order_id",
    "get_user_details": "user_id",
    "get_reservation_details": "reservation_id",
}
FAILURE_TYPES = {
    Kind.MISSING: "omission",
    Kind.UNEXPECTED: "commission",
    Kind.MISMATCH: "wrong value",
}


def discrepancies(observed: dict, reference: dict) -> set:
    return {(item.kind, item.path) for item in compare(observed, reference)}


# -- prevalence ---------------------------------------------------------------------------------


def prevalence(outcomes: Outcomes) -> tuple[dict, list[dict]]:
    """How many failures leave no trace, overall and per agent model."""
    episodes, silent = outcomes.episodes, outcomes.failed & outcomes.clean
    failures = [episodes[index] for index in zip(*np.nonzero(outcomes.failed))]
    types: Counter[str] = Counter()
    for task, agent in zip(*np.nonzero(silent)):
        found = discrepancies(episodes[task, agent].delta, outcomes.reference[outcomes.tasks[task]])
        kinds = {kind for kind, _ in found}
        types[FAILURE_TYPES[kinds.pop()] if len(kinds) == 1 else "mixed"] += 1
    writes = read_back = 0
    for episode in episodes.ravel():
        for i, call in enumerate(episode.calls):
            if call.write and not call.failed and call.changed:
                writes += 1
                records = {identifier for _, identifier in call.changed}
                read_back += any(
                    not later.failed and later.args.get(DETAIL_TOOLS.get(later.tool, "")) in records
                    for later in episode.calls[i + 1 :]
                )
    summary = {
        "domain": outcomes.domain,
        "episodes": episodes.size,
        "failures": len(failures),
        "failures_without_failed_write": sum(
            not any(call.failed and call.write for call in episode.calls) for episode in failures
        ),
        "surface_clean": int(outcomes.clean.sum()),
        "silent_failures": int(silent.sum()),
        **{name: types[name] for name in (*FAILURE_TYPES.values(), "mixed")},
        "writes": writes,
        "writes_read_back": read_back,
    }
    per_model = [
        {
            "domain": outcomes.domain,
            "model": name,
            "success_rate": outcomes.accuracy[column],
            "failures": int(outcomes.failed[:, column].sum()),
            "silent_failures": int(silent[:, column].sum()),
        }
        for column, name in enumerate(outcomes.agents)
    ]
    return summary, per_model


# -- decisions ----------------------------------------------------------------------------------


class Tally:
    """Collects the decisions of one method on surface-clean episodes."""

    def __init__(self) -> None:
        self.flagged: list[bool] = []
        self.failed: list[bool] = []
        self.repaired: list[bool] = []
        self.fields = np.zeros(3)

    def add(self, failed: bool, flagged: bool, failed_after: bool) -> None:
        self.failed.append(failed)
        self.flagged.append(flagged)
        self.repaired.append(failed_after)

    def diagnose(self, proposed: set, true: set) -> None:
        self.fields += len(proposed & true), len(proposed), len(true)

    def summary(self) -> dict[str, float]:
        failed, after = np.array(self.failed), np.array(self.repaired)
        precision, recall, f1, _ = precision_recall_fscore_support(
            failed, self.flagged, average="binary"
        )
        shared, proposed, true = self.fields
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "field_precision": shared / proposed if proposed else np.nan,
            "field_recall": shared / true if true else np.nan,
            "correct_before": 1 - failed.mean(),
            "correct_after": 1 - after.mean(),
            "failures_repaired": (failed & ~after).sum() / failed.sum(),
            "successes_disturbed": (~failed & after).sum() / (~failed).sum(),
        }


def decisions(outcomes: Outcomes, rng: np.random.Generator) -> list[dict]:
    """Verification at threshold 1/2 with early stopping, diagnosis and repair."""
    estimators, codes = outcomes.estimators(), field_codes(outcomes)
    verifiers = {
        weight: [
            ConsensusVerifier(
                dict(zip(outcomes.agents, e.reliability)), min_reference_weight=weight
            )
            for e in estimators
        ]
        for weight in (0.4, 0.0)
    }
    column = {name: i for i, name in enumerate(outcomes.agents)}
    rows = []
    for count in (3, 5, 7):
        tallies = {name: Tally() for name in (OURS, f"{OURS}, any reference", FIELD_VOTE)}
        majority, used = Tally(), []
        for _ in range(5):
            for task, agent, others in replica_draws(outcomes, count, rng):
                name, failed = outcomes.agents[agent], outcomes.failed[task]
                own = outcomes.episodes[task, agent].delta
                replicas = {outcomes.agents[i]: outcomes.episodes[task, i].delta for i in others}
                fold = outcomes.fold[task]
                quick = verifiers[0.4][fold].verify(name, own, replicas, diagnose=False)
                used.append(len(quick.replicas))
                if not outcomes.clean[task, agent]:
                    continue
                truth = discrepancies(own, outcomes.reference[outcomes.tasks[task]])
                for label, weight in ((OURS, 0.4), (f"{OURS}, any reference", 0.0)):
                    verdict = verifiers[weight][fold].verify(name, own, replicas)
                    winner = agent if verdict.winner is None else column[verdict.winner]
                    tallies[label].add(failed[agent], not verdict.accepted, failed[winner])
                    if not verdict.accepted and failed[agent] and weight == 0.0:
                        proposed = {(item.kind, item.path) for item in verdict.discrepancies}
                        tallies[OURS].diagnose(proposed, truth)
                elected = elect(codes[task], agent, others)
                differs = bool((codes[task][elected] != codes[task][agent]).any())
                tally = tallies[FIELD_VOTE]
                tally.add(failed[agent], differs, failed[elected] if differs else failed[agent])
                if differs and failed[agent]:
                    tally.diagnose(
                        discrepancies(own, outcomes.episodes[task, elected].delta), truth
                    )
                states = outcomes.states[task]
                outvoted = np.mean(states[others] == states[agent]) < 0.5
                majority.add(failed[agent], outvoted, failed[agent])
        keys = {"domain": outcomes.domain, "replicas": count}
        for method, tally in tallies.items():
            replicas_run = np.mean(used) if method == OURS else count
            rows.append({**keys, "method": method, "replicas_run": replicas_run, **tally.summary()})
        rows.append(
            {**keys, "method": "Delta majority", "replicas_run": count, **majority.summary()}
        )
    return rows


def replica_strength(outcomes: Outcomes, rng: np.random.Generator) -> list[dict]:
    """AUROC if strong agents are verified by weaker ones, and the reverse."""
    order = np.argsort(-outcomes.accuracy)
    strong, weak = order[:10], order[10:]
    estimators, rows = outcomes.estimators(), []
    cases = {
        "strong verified by weaker": (strong, weak),
        "strong verified by strong": (strong, strong),
        "weak verified by weak": (weak, weak),
    }
    for name, (targets, pool) in cases.items():
        values = []
        for _ in range(10):
            scores = np.full(outcomes.shape, np.nan)
            for task, states in enumerate(outcomes.states):
                reliability = estimators[outcomes.fold[task]].reliability
                for agent in targets:
                    others = rng.choice([i for i in pool if i != agent], 3, replace=False)
                    scores[task, agent] = -self_witness_score(
                        states[agent], states[others], reliability[agent], reliability[others]
                    )
            chosen = outcomes.clean & ~np.isnan(scores)
            values.append(roc_auc_score(outcomes.failed[chosen], scores[chosen]))
        rows.append({"domain": outcomes.domain, "replicas": name, "auroc": np.mean(values)})
    return rows


def replica_sources(domain: str) -> list[dict]:
    """Three more runs of the same model against three runs of other models."""
    outcomes, rng = Outcomes.load(domain, trials=True), np.random.default_rng(0)
    estimators, models = outcomes.estimators(grouped=True), np.array(outcomes.models)
    rows = []
    for name, repetitions in (("same model", 1), ("other models", 10)):
        ours, majority = [], []
        for _ in range(repetitions):
            weighted, plain = np.zeros(outcomes.shape), np.zeros(outcomes.shape)
            for task, states in enumerate(outcomes.states):
                reliability = estimators[outcomes.fold[task]].reliability
                for agent, model in enumerate(models):
                    if name == "same model":
                        others = np.flatnonzero(
                            (models == model) & (np.arange(len(models)) != agent)
                        )
                    else:
                        others = rng.choice(np.flatnonzero(models != model), 3, replace=False)
                    weighted[task, agent] = -self_witness_score(
                        states[agent], states[others], reliability[agent], reliability[others]
                    )
                    plain[task, agent] = -np.mean(states[others] == states[agent])
            labels = outcomes.failed[outcomes.clean]
            ours.append(roc_auc_score(labels, weighted[outcomes.clean]))
            majority.append(roc_auc_score(labels, plain[outcomes.clean]))
        for method, values in ((OURS, ours), ("Delta majority", majority)):
            rows.append(
                {"domain": domain, "replicas": name, "method": method, "auroc": np.mean(values)}
            )
    return rows


# -- ablation -----------------------------------------------------------------------------------


def ablation(outcomes: Outcomes) -> list[dict]:
    """Contribution of the parts of the consensus score with three replicas."""
    agents, splits = len(outcomes.agents), outcomes.splits()
    fitted = [e.reliability for e in outcomes.estimators()]
    without_omissions = [e.reliability for e in outcomes.estimators(model_omissions=False)]
    uniform = [np.full(agents, 0.7)] * len(splits)
    supervised = [1 - outcomes.failed[train].mean(axis=0) for train, _ in splits]
    variants = {
        "delta majority": (uniform, 0),
        "with self-witness": (uniform, 1),
        "with reliability weights": (fitted, 0),
        "full": (fitted, 1),
        "full, omissions not modelled": (without_omissions, 1),
        "full, supervised accuracies": (supervised, 1),
    }
    rng = np.random.default_rng(11)
    values: dict[str, list[float]] = {name: [] for name in variants}
    for _ in range(10):
        scores = {name: np.zeros(outcomes.shape) for name in variants}
        for task, agent, others in replica_draws(outcomes, 3, rng):
            agree = outcomes.states[task][others] == outcomes.states[task][agent]
            for name, (weights, own) in variants.items():
                w = weights[outcomes.fold[task]]
                share = (own * w[agent] + (w[others] * agree).sum()) / (own + w[others].sum())
                scores[name][task, agent] = -share
        for name, matrix in scores.items():
            labels = outcomes.failed[outcomes.clean]
            values[name].append(roc_auc_score(labels, matrix[outcomes.clean]))
    return [
        {"domain": outcomes.domain, "variant": name, "auroc": np.mean(found), "std": np.std(found)}
        for name, found in values.items()
    ]


def main() -> None:
    tables: dict[str, list[dict]] = {
        name: []
        for name in (
            "prevalence",
            "prevalence_by_model",
            "decisions",
            "replica_strength",
            "replica_sources",
            "ablation",
        )
    }
    for domain in EPISODE_DOMAINS:
        outcomes, rng = Outcomes.load(domain), np.random.default_rng(3)
        summary, per_model = prevalence(outcomes)
        tables["prevalence"].append(summary)
        tables["prevalence_by_model"] += per_model
        tables["decisions"] += decisions(outcomes, rng)
        tables["replica_strength"] += replica_strength(outcomes, rng)
        tables["replica_sources"] += replica_sources(domain)
        tables["ablation"] += ablation(outcomes)
    for name, rows in tables.items():
        save_table(name, pd.DataFrame(rows))
