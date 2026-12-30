"""Contract synthesis with few and with faulty traces."""

from __future__ import annotations

import numpy as np
import pandas as pd

from resiver import Fault, Observation, SynthesisConfig, synthesise

from .injection import Corpus, observe
from .paths import save_table
from .replay import CALL_DOMAINS

SIZES = (3, 5, 10, 20, 40, 80, 160)
VARIANTS = {
    "full": SynthesisConfig(),
    "no surviving set": SynthesisConfig(max_alternatives=0),
    "no relational terms": SynthesisConfig(relational=False),
}
NOISE = (0.0, 0.05, 0.1, 0.2, 0.3)
TOLERANCES = (0.0, 0.1, 0.3)
MAX_CALLS, MAX_FAULTY = 40, 80


def _held_out(corpus: Corpus, test, rng) -> tuple[list[Observation], list[Observation]]:
    clean = [observe(trace) for trace in test[:MAX_CALLS]]
    faulty = [
        variant
        for trace, call in zip(test, clean)
        for _, variant in corpus.faulty_variants(trace, call, rng)
    ]
    rng.shuffle(faulty)
    return clean, faulty[:MAX_FAULTY]


def _rates(contract, clean, faulty) -> tuple[float, float]:
    return (
        float(np.mean([bool(contract.verify(call)) for call in clean])),
        float(np.mean([bool(contract.verify(call)) for call in faulty])),
    )


def learning_curve(seeds: int) -> pd.DataFrame:
    """False alarms and recall against the number of training calls."""
    rows = []
    for domain in CALL_DOMAINS:
        corpus = Corpus.load(domain)
        for seed in range(seeds):
            for tool, train, test, rng in corpus.splits(100 + seed, correct_only=True):
                if min(len(train), len(test)) < 10:
                    continue
                clean, faulty = _held_out(corpus, test, rng)
                calls = [observe(trace) for trace in train[: max(SIZES)]]
                for size in SIZES:
                    if size > len(calls):
                        break
                    for name, config in VARIANTS.items():
                        rates = _rates(synthesise(tool, calls[:size], config), clean, faulty)
                        rows.append((domain, seed, tool, size, name, *rates))
            print("learning curve", domain, "seed", seed, flush=True)
    columns = ["domain", "seed", "tool", "traces", "variant", "false_alarms", "recall"]
    return pd.DataFrame(rows, columns=columns)


def contamination(seeds: int) -> pd.DataFrame:
    """Recall when some of the training calls are faulty."""
    rows, faults = [], list(Fault)
    for domain in CALL_DOMAINS:
        corpus = Corpus.load(domain)
        for seed in range(seeds):
            for tool, train, test, rng in corpus.splits(200 + seed, correct_only=True):
                train = train[:80]
                if len(train) < 30 or len(test) < 10:
                    continue
                clean, faulty = _held_out(corpus, test, rng)
                calls = [observe(trace) for trace in train]
                for noise in NOISE:
                    sample = []
                    for trace, call in zip(train, calls):
                        changes = None
                        while rng.random() < noise and changes is None:
                            changes = corpus.injector.inject(trace, rng.choice(faults), rng)
                        sample.append(call if changes is None else call.with_changes(changes))
                    for tolerance in TOLERANCES:
                        contract = synthesise(tool, sample, SynthesisConfig(tolerance=tolerance))
                        rows.append(
                            (domain, seed, tool, noise, tolerance, *_rates(contract, clean, faulty))
                        )
            print("contamination", domain, "seed", seed, flush=True)
    columns = ["domain", "seed", "tool", "faulty_share", "tolerance", "false_alarms", "recall"]
    return pd.DataFrame(rows, columns=columns)


def main(seeds: int = 5) -> None:
    save_table("learning_curve", learning_curve(seeds))
    save_table("contamination", contamination(seeds))
