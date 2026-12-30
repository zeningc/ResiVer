import numpy as np
import pytest

from resiver import (
    ConsensusVerifier,
    ReliabilityEstimator,
    delta_signature,
    episode_delta,
    outcome_classes,
    self_witness_score,
)
from resiver.consensus import ABSENT, EMPTY


def simulate(accuracy, omission, tasks=400, seed=0):
    """Outcome matrix with a known accuracy per agent. Correct outcomes are class 1."""
    rng = np.random.default_rng(seed)
    outcomes = np.ones((tasks, len(accuracy)), dtype=int)
    for column, p in enumerate(accuracy):
        failed = rng.random(tasks) > p
        omitted = rng.random(tasks) < omission
        outcomes[failed & omitted, column] = EMPTY
        wrong = failed & ~omitted
        outcomes[wrong, column] = rng.integers(2, 9, wrong.sum())
    return outcomes


def test_reliability_is_recovered_without_labels():
    accuracy = np.array([0.9, 0.8, 0.65, 0.5, 0.35])
    estimator = ReliabilityEstimator().fit(simulate(accuracy, omission=0.4))
    assert np.abs(estimator.reliability - accuracy).max() < 0.08
    assert estimator.omission == pytest.approx(0.4, abs=0.12)


def test_modelling_omissions_keeps_idle_agents_from_confirming_each_other():
    """Three agents that mostly do nothing outvote two good ones under plain majority."""
    accuracy = [0.85, 0.85, 0.3, 0.3, 0.3]
    estimator = ReliabilityEstimator().fit(simulate(accuracy, omission=0.95))
    assert estimator.reliability[:2].min() > 0.7
    assert estimator.reliability[2:].max() < 0.45


def test_absent_runs_are_skipped_and_groups_share_reliability():
    outcomes = simulate([0.9, 0.9, 0.5, 0.5], omission=0.3)
    outcomes[::3, 1] = ABSENT
    estimator = ReliabilityEstimator().fit(outcomes, groups=["a", "a", "b", "b"])
    r = estimator.reliability
    assert r[0] == r[1] and r[2] == r[3] and r[0] > r[2]


def test_posterior_is_a_distribution():
    estimator = ReliabilityEstimator().fit(simulate([0.9, 0.8, 0.6], omission=0.3))
    posterior = estimator.posterior([1, 1, 0], [0, 1, 2])
    assert sum(posterior.values()) == pytest.approx(1)
    assert max(posterior, key=posterior.get) == 1


def test_outcome_classes():
    encoded = outcome_classes([["x", "x", "", None], ["b", "a", "b", ""]])
    assert encoded.tolist() == [[1, 1, 0, -1], [1, 2, 1, 0]]


def test_self_witness_score():
    assert self_witness_score("a", ["a", "b"], 0.6, [0.9, 0.5]) == pytest.approx((0.6 + 0.9) / 2.4)
    assert self_witness_score("a", [], 0.6, []) == pytest.approx(0.6)


def test_signature_ignores_order_and_rounding():
    left = [(("t", "1", "a"), 0, 1.001), (("t", "1", "b"), 0, "x")]
    right = [(("t", "1", "b"), 5, "x"), (("t", "1", "a"), 0, 1.0)]
    assert delta_signature(left) == delta_signature(right)
    assert delta_signature([]) == ""


def test_episode_delta_does_not_depend_on_generated_identifiers():
    before = {"users": {"u-1": {"orders": []}}, "orders": {}}

    def after(first, second):
        return {
            "users": {"u-1": {"orders": sorted([first, second])}},
            "orders": {first: {"total": 1}, second: {"total": 2}},
        }

    left = episode_delta(before, after("o-100", "o-200"))
    right = episode_delta(before, after("o-300", "o-400"))
    assert delta_signature(left) == delta_signature(right)
    assert ("orders", "<new 1>", "total") in left


RELIABILITY = {"weak": 0.3, "a": 0.9, "b": 0.8, "c": 0.7}
GOOD = [(("t", "1", "x"), 0, 1)]
BAD = [(("t", "1", "x"), 0, 2)]


def test_rejected_run_gets_reference_and_discrepancies():
    verdict = ConsensusVerifier(RELIABILITY).verify("weak", BAD, {"a": GOOD, "b": GOOD, "c": BAD})
    assert not verdict.accepted
    assert verdict.winner == "a"
    (item,) = verdict.discrepancies
    assert (item.kind.value, item.expected, item.observed) == ("mismatch", 1, 2)


def test_replicas_run_lazily_in_order_of_reliability():
    started = []

    def replica(name, delta):
        def run():
            started.append(name)
            return delta

        return run

    replicas = {name: replica(name, GOOD) for name in ("c", "b", "a")}
    verdict = ConsensusVerifier(RELIABILITY).verify("weak", GOOD, replicas)
    assert verdict.accepted
    assert started == ["a", "b"] == list(verdict.replicas)


@pytest.mark.parametrize("seed", range(40))
def test_early_stopping_never_changes_the_decision(seed):
    rng = np.random.default_rng(seed)
    reliability = {name: float(r) for name, r in zip("abcdef", rng.uniform(0.2, 0.95, 6))}
    deltas = {name: [(("t", "1", "x"), 0, int(rng.integers(1, 3)))] for name in "abcdef"}
    own = deltas.pop("a")
    verifier = ConsensusVerifier(reliability)
    full = verifier.verify("a", own, deltas, early_stopping=False)
    fast = verifier.verify("a", own, deltas, diagnose=False)
    assert full.accepted == fast.accepted
    assert len(fast.replicas) <= len(full.replicas) == 5


def test_no_reference_without_enough_weight():
    scattered = {name: [(("t", "1", "x"), 0, i + 10)] for i, name in enumerate("abc")}
    verdict = ConsensusVerifier(RELIABILITY).verify("weak", BAD, scattered)
    assert not verdict.accepted
    assert verdict.reference is None
