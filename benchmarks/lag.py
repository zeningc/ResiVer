"""False alarms caused by replication lag, with and without a calibrated deadline.

The latency distributions are the fits to production traffic in Bailis et al., Probabilistically
Bounded Staleness for Practical Partial Quorums, PVLDB 5(8), 2012, Table 3. Times are milliseconds.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from resiver import VisibilityDeadline

from .paths import save_table

REPLICAS = 3
CALIBRATION, REPETITIONS = 2000, 200
Sampler = Callable[[np.random.Generator, tuple[int, ...]], np.ndarray]


def mixture(share: float, scale: float, shape: float, rate: float) -> Sampler:
    """Pareto body with an exponential tail."""

    def sample(rng: np.random.Generator, size: tuple[int, ...]) -> np.ndarray:
        body = scale * (1 - rng.random(size)) ** (-1 / shape)
        return np.where(rng.random(size) < share, body, rng.exponential(1 / rate, size))

    return sample


SSD = mixture(0.9122, 0.235, 10, 1.66)
PROFILES: dict[str, tuple[Sampler, Sampler]] = {
    "LinkedIn SSD": (SSD, SSD),
    "LinkedIn disk": (mixture(0.38, 1.05, 1.51, 0.183), SSD),
    "Yammer": (mixture(0.939, 3, 3.35, 0.0028), mixture(0.982, 1.5, 3.8, 0.0217)),
}


def visibility_lag(profile: str, count: int, rng: np.random.Generator) -> np.ndarray:
    """Wait after the acknowledgement until a read from one replica returns the write.

    Follows the WARS model with three replicas and read and write quorums of one.
    """
    write, other = PROFILES[profile]
    size = (count, REPLICAS)
    w, a, r, s = write(rng, size), other(rng, size), other(rng, size), other(rng, size)
    acknowledged = (w + a).min(axis=1)
    fastest = (r + s).argmin(axis=1)
    rows = np.arange(count)
    return np.maximum(0, w[rows, fastest] - acknowledged - r[rows, fastest])


def read_until_visible(
    lags: np.ndarray, deadline: VisibilityDeadline
) -> tuple[np.ndarray, np.ndarray]:
    """Number of reads and time of the last read under a re-read schedule."""
    schedule = np.array(deadline.schedule())
    reads = np.minimum(np.searchsorted(schedule, lags) + 1, len(schedule))
    return reads, schedule[reads - 1]


def main() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for profile in PROFILES:
        lags = visibility_lag(profile, 200_000, rng)
        rows.append((profile, "immediate", np.mean(lags > 0), 0.0, 1.0, 0.0))
        rows += [(profile, f"fixed {t} ms", np.mean(lags > t), t, 1.0, t) for t in (10, 100)]
        for alpha in (0.05, 0.01, 0.001):
            runs = []
            for _ in range(REPETITIONS):
                sample = visibility_lag(profile, CALIBRATION, rng)
                deadline = VisibilityDeadline.calibrate(sample.tolist(), alpha)
                test = rng.choice(lags, CALIBRATION)
                reads, waited = read_until_visible(test, deadline)
                runs.append(
                    (
                        np.mean(test > deadline.seconds),
                        deadline.seconds,
                        reads.mean(),
                        waited.mean(),
                    )
                )
            rows.append((profile, f"calibrated, alpha={alpha}", *np.mean(runs, axis=0)))
    columns = ["profile", "policy", "false_alarms", "deadline_ms", "reads", "wait_ms"]
    save_table("replication_lag", pd.DataFrame(rows, columns=columns))
