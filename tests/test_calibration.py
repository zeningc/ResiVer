import random

import pytest

from resiver import VisibilityDeadline, conformal_quantile, estimate_alarms
from resiver.calibration import AlarmEstimate


def test_conformal_quantile_ranks():
    values = list(range(1, 100))
    assert conformal_quantile(values, 0.1) == 90
    assert conformal_quantile(values, 0.01) == 99


def test_too_small_samples_are_rejected():
    with pytest.raises(ValueError, match="needs at least 99 values"):
        conformal_quantile([1.0] * 50, 0.01)
    with pytest.raises(ValueError, match="between 0 and 1"):
        conformal_quantile([1.0], 0)


def test_coverage_on_new_data():
    rng = random.Random(0)
    exceeded = []
    for _ in range(200):
        deadline = VisibilityDeadline.calibrate(
            [rng.paretovariate(1.5) for _ in range(300)], alpha=0.05
        )
        exceeded += [rng.paretovariate(1.5) > deadline.seconds for _ in range(100)]
    assert sum(exceeded) / len(exceeded) < 0.055


def test_schedule_is_geometric_and_ends_at_the_deadline():
    assert VisibilityDeadline(1.0, first=0.1).schedule() == pytest.approx([0, 0.1, 0.3, 0.7, 1.0])
    assert VisibilityDeadline(0.0).schedule() == [0.0]


def test_alarm_estimates(traces):
    estimates = {estimate.tool: estimate for estimate in estimate_alarms(traces)}
    assert set(estimates) == {"cancel_order", "change_address", "place_order"}
    assert all(estimate.rate == 0 for estimate in estimates.values())
    assert 0 < AlarmEstimate("f", 100, 0).upper_bound < 0.05
    assert AlarmEstimate("f", 0, 0).upper_bound == 1.0
