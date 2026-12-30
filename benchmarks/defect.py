"""Two silent faults that occur naturally in public benchmark environments."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from resiver import audit_arguments, synthesise
from resiver.state import lookup

from .detectors import DETECTORS, OURS, ContractDetector, flags
from .environments import SCHEMA
from .injection import REPLACE_ITEMS, Corpus, is_corrupted, observe
from .paths import fetch, save_table
from .replay import CALL_DOMAINS, EPISODE_DOMAINS

TRAIN = 200


def price_errors(trace) -> list[float]:
    """Absolute errors of the item prices that a corrupted call stored."""
    call = observe(trace)
    errors = []
    for path, (_, new) in call.delta.items():
        if len(path) == 5 and path[2] == "items" and path[4] == "item_id":
            product = lookup(call.pre, (*path[:4], "product_id"))
            correct = call.pre[("products", product)]["variants"][new]["price"]
            old = lookup(call.pre, (*path[:4], "price"))
            stored = call.delta.get((*path[:4], "price"), (old, old))[1]
            errors.append(abs(stored - correct))
    return [error for error in errors if error > 0.005]


def extent(traces, corrupted) -> pd.DataFrame:
    """How far the defect of the item replacement spreads."""
    episodes = fetch("episodes_retail")
    affected = [trace for trace, bad in zip(traces, corrupted) if bad]
    runs = {trace.meta["run"] for trace in affected}
    errors = [error for trace in affected for error in price_errors(trace)]
    facts = {
        "successful calls": len(traces),
        "calls with several items": sum(len(t.args["new_item_ids"]) > 1 for t in traces),
        "corrupted calls": len(affected),
        "affected episodes": len(runs),
        "affected agent models": len({trace.meta["model"] for trace in affected}),
        "affected episodes graded as correct": sum(episodes[run].graded for run in runs),
        "mean price error": np.mean(errors),
        "largest price error": max(errors),
    }
    return pd.DataFrame(facts.items(), columns=["quantity", "value"])


def detection(traces, corrupted) -> pd.DataFrame:
    """Detectors trained on calls that contain the defect."""
    variants = {
        **DETECTORS,
        f"{OURS}, no stratification": lambda: ContractDetector(stratified=False),
    }
    rows = []
    for seed in range(5):
        order = list(range(len(traces)))
        random.Random(seed).shuffle(order)
        train = [observe(traces[i]) for i in order[:TRAIN]]
        test = [observe(traces[i]) for i in order[TRAIN:]]
        bad = np.array([corrupted[i] for i in order[TRAIN:]])
        for name, create in variants.items():
            detector = create().fit(train)
            detector.prepare(test)
            flagged = flags(detector, test)
            rows.append(
                (name, seed, bad.sum(), flagged[bad].mean(), (~bad).sum(), flagged[~bad].mean())
            )
    columns = ["detector", "seed", "corrupted", "recall", "correct", "false_alarms"]
    return pd.DataFrame(rows, columns=columns)


def transfer(traces, corrupted) -> pd.DataFrame:
    """Contract of the original implementation applied to the calls of its successor."""
    earlier = [trace for trace in fetch("legacy_retail") if trace.tool == REPLACE_ITEMS]
    contract = synthesise(REPLACE_ITEMS, [observe(trace) for trace in earlier])
    flagged = np.array([bool(contract.verify(observe(trace))) for trace in traces])
    bad = np.array(corrupted)
    row = (contract.samples, bad.sum(), flagged[bad].mean(), (~bad).sum(), flagged[~bad].mean())
    return pd.DataFrame(
        [row], columns=["training_calls", "corrupted", "recall", "correct", "false_alarms"]
    )


def argument_audit() -> pd.DataFrame:
    """Arguments that never reach the field of the same name."""
    sources = {f"tau-bench {domain}": f"legacy_{domain}" for domain in EPISODE_DOMAINS}
    sources |= {f"tau2-bench {domain}": f"calls_{domain}" for domain in CALL_DOMAINS}
    rows = [
        (source, u.tool, u.argument, u.persisted, u.ignored, u.unchanged)
        for source, name in sources.items()
        for u in audit_arguments(fetch(name), SCHEMA)
    ]
    columns = ["collection", "tool", "argument", "persisted", "ignored", "unchanged"]
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    traces = Corpus.load("retail").by_tool()[REPLACE_ITEMS]
    corrupted = [is_corrupted(trace) for trace in traces]
    save_table("defect_extent", extent(traces, corrupted))
    save_table("defect_detection", detection(traces, corrupted))
    save_table("defect_transfer", transfer(traces, corrupted))
    save_table("argument_audit", argument_audit())
