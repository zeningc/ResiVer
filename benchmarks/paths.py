"""Locations of downloads, intermediate files and results."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RESIVER_BENCH_DATA", HERE / "data"))
CACHE = DATA / "cache"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

TRAJECTORIES = DATA / "trajectories"
TAU1 = DATA / "tau-bench"
TAU2 = DATA / "tau2-bench"
TAU2_RELEASE = DATA / "tau2-bench-0.2.0"


def store(name: str, value: Any) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / f"{name}.pkl", "wb") as stream:
        pickle.dump(value, stream, protocol=5)


def fetch(name: str) -> Any:
    path = CACHE / f"{name}.pkl"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `python -m benchmarks replay` first")
    with open(path, "rb") as stream:
        return pickle.load(stream)


def save_table(name: str, table: pd.DataFrame) -> None:
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g")
    print(f"\n{name}\n{table.to_string(index=False, max_rows=60, float_format='{:.3f}'.format)}")


def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv")
