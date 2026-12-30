"""Injected silent faults: recall and false alarms of tool-side detectors."""

from __future__ import annotations

import random
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from resiver import Fault, FaultInjector, Kind, Observation, Trace, synthesise
from resiver.state import lookup

from .detectors import DETECTORS, OURS
from .environments import ACCUMULATORS, SCHEMA
from .paths import fetch, load_table, save_table
from .replay import CALL_DOMAINS

MAX_TRAIN, MAX_TEST = 150, 100
CLEAN = "clean"
REPLACE_ITEMS = "modify_pending_order_items"


@dataclass
class Corpus:
    """Recorded calls of one domain."""

    domain: str
    traces: list[Trace]
    injector: FaultInjector

    @classmethod
    def load(cls, domain: str) -> Corpus:
        traces = fetch(f"calls_{domain}")
        injector = FaultInjector(traces, SCHEMA, ACCUMULATORS)
        return cls(domain, [trace for trace in traces if trace.changes], injector)

    @property
    def models(self) -> list[str]:
        return sorted({trace.meta["model"] for trace in self.traces})

    def by_tool(self, minimum: int = 25) -> dict[str, list[Trace]]:
        tools: defaultdict[str, list[Trace]] = defaultdict(list)
        for trace in self.traces:
            tools[trace.tool].append(trace)
        return {tool: traces for tool, traces in tools.items() if len(traces) >= minimum}

    def splits(
        self, seed: int, correct_only: bool = False
    ) -> Iterator[tuple[str, list[Trace], list[Trace], random.Random]]:
        """Per tool: calls of 15 agent models for training and of the other 15 for testing."""
        rng = random.Random(seed)
        models = self.models
        rng.shuffle(models)
        training = set(models[:15])
        for tool, traces in self.by_tool().items():
            sample = [t for t in traces if not (correct_only and is_corrupted(t))]
            rng.shuffle(sample)
            train = [trace for trace in sample if trace.meta["model"] in training]
            test = [trace for trace in sample if trace.meta["model"] not in training]
            yield tool, train, test, rng

    def faulty_variants(
        self, trace: Trace, call: Observation, rng: random.Random
    ) -> Iterator[tuple[Fault, Observation]]:
        for fault in Fault:
            changes = self.injector.inject(trace, fault, rng)
            if changes is not None:
                yield fault, call.with_changes(changes)


def observe(trace: Trace) -> Observation:
    return trace.observe(SCHEMA)


def is_corrupted(trace: Trace) -> bool:
    """Ground truth for the defect of ``modify_pending_order_items`` in tau2-bench.

    With several items, the tool stores the price and options of the last item for all of them.
    """
    if trace.tool != REPLACE_ITEMS or len(trace.args["new_item_ids"]) < 2:
        return False
    catalogue = {
        name: variant
        for (collection, _), record in trace.pre.items()
        if collection == "products"
        for name, variant in record["variants"].items()
    }
    written: defaultdict[tuple, dict] = defaultdict(dict)
    for path, _, new in trace.changes:
        if len(path) > 4 and path[2] == "items":
            written[path[:4]][path[4:]] = new
    for item_path, fields in written.items():
        if ("item_id",) not in fields:
            continue
        variant, before = catalogue[fields[("item_id",)]], lookup(trace.pre, item_path)
        options = dict(before["options"])
        for field, value in fields.items():
            if field[0] == "options":
                options[field[1]] = value
        options = {name: value for name, value in options.items() if value is not None}
        price = fields.get(("price",), before["price"])
        if abs(price - variant["price"]) > 0.005 or options != variant["options"]:
            return True
    return False


def evaluation_sets(
    corpus: Corpus, seeds: int
) -> Iterator[tuple[int, str, list[Observation], list[Trace], random.Random]]:
    """Training calls and test traces per seed and tool."""
    for seed in range(seeds):
        for tool, train, test, rng in corpus.splits(seed):
            train, test = train[:MAX_TRAIN], test[:MAX_TEST]
            if min(len(train), len(test)) >= 10:
                yield seed, tool, [observe(trace) for trace in train], test, rng
        print(corpus.domain, "seed", seed, flush=True)


def variants(
    corpus: Corpus, trace: Trace, call: Observation, rng: random.Random
) -> Iterator[tuple[str, Observation]]:
    """The call itself, and one faulty version per applicable fault."""
    if is_corrupted(trace):
        yield "natural", call
        return
    yield CLEAN, call
    for fault, faulty in corpus.faulty_variants(trace, call, rng):
        if faulty.delta != call.delta:
            yield str(fault), faulty


def compare_detectors(corpus: Corpus, seeds: int) -> pd.DataFrame:
    """Flagged calls of every detector."""
    counts: Counter = Counter()
    for seed, tool, train, test, rng in evaluation_sets(corpus, seeds):
        fitted = {name: create().fit(train) for name, create in DETECTORS.items()}
        calls = [observe(trace) for trace in test]
        for detector in fitted.values():
            detector.prepare(calls)
        for trace, call in zip(test, calls):
            for kind, variant in variants(corpus, trace, call, rng):
                for name, detector in fitted.items():
                    key = (corpus.domain, seed, tool, kind, name)
                    counts[(*key, "calls")] += 1
                    counts[(*key, "flagged")] += detector.flag(variant)
    keys = dict.fromkeys(key[:-1] for key in counts)
    return pd.DataFrame(
        [(*key, counts[(*key, "calls")], counts[(*key, "flagged")]) for key in keys],
        columns=["domain", "seed", "tool", "fault", "detector", "calls", "flagged"],
    )


def describe_residuals(corpus: Corpus, seeds: int) -> pd.DataFrame:
    """What the contract residuals say about each fault.

    Counts calls by the kinds of discrepancies, and compares the reported paths with the paths that
    the fault altered.
    """
    counts: Counter = Counter()
    for _, tool, train, test, rng in evaluation_sets(corpus, seeds):
        contract = synthesise(tool, train)
        for trace in test:
            call = observe(trace)
            for kind, variant in variants(corpus, trace, call, rng):
                if kind in (CLEAN, "natural"):
                    continue
                residual = contract.verify(variant)
                absent = (None, "absent")
                altered = {
                    path
                    for path in {*call.delta, *variant.delta}
                    if call.delta.get(path, absent)[1] != variant.delta.get(path, absent)[1]
                }
                counts[kind, "calls"] += 1
                for item in residual.kinds:
                    counts[kind, str(item)] += 1
                counts[kind, "missing and unexpected"] += {
                    Kind.MISSING,
                    Kind.UNEXPECTED,
                } <= residual.kinds
                counts[kind, "paths reported"] += len(residual.paths)
                counts[kind, "paths altered"] += len(altered)
                counts[kind, "paths shared"] += len(residual.paths & altered)
    columns = ["calls", *map(str, Kind), "missing and unexpected"]
    columns += ["paths reported", "paths altered", "paths shared"]
    return pd.DataFrame(
        [(corpus.domain, str(f), *(counts[str(f), name] for name in columns)) for f in Fault],
        columns=["domain", "fault", *(name.replace(" ", "_") for name in columns)],
    )


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Recall over all injected faults and false-alarm rate in percent, averaged over seeds."""
    table = table[table.fault != "natural"]
    kind = np.where(table.fault == CLEAN, "false_alarms", "recall")
    keys = ["detector", "domain", kind, "seed"]
    grouped = table.groupby(keys, sort=False)[["flagged", "calls"]].sum()
    rates = 100 * grouped.flagged / grouped.calls
    return rates.groupby(level=[0, 1, 2], sort=False).mean().unstack([1, 2]).round(1)


def measure_runtime(repetitions: int = 3) -> pd.DataFrame:
    """Synthesis time per tool with 150 traces and verification time per call."""
    rows = []
    for domain in CALL_DOMAINS:
        for tool, train, test, _ in Corpus.load(domain).splits(0):
            calls = [observe(trace) for trace in train[:MAX_TRAIN]]
            others = [observe(trace) for trace in test[:MAX_TEST]]
            if min(len(calls), len(others)) < 10:
                continue
            start = time.perf_counter()
            contract = synthesise(tool, calls)
            synthesis = time.perf_counter() - start
            start = time.perf_counter()
            for call in others * repetitions:
                contract.verify(call)
            check = (time.perf_counter() - start) / (len(others) * repetitions)
            rows.append((domain, tool, len(calls), synthesis, 1000 * check))
    return pd.DataFrame(rows, columns=["domain", "tool", "traces", "synthesis_s", "check_ms"])


def main(seeds: int = 5) -> None:
    tables = [compare_detectors(Corpus.load(domain), seeds) for domain in CALL_DOMAINS]
    save_table("injection", pd.concat(tables))
    table = load_table("injection")
    print(summarise(table).to_string())
    ours = table[(table.detector == OURS) & (table.fault != "natural")]
    print("test calls:", ours.groupby(ours.fault == CLEAN).calls.sum().to_dict())
    tables = [describe_residuals(Corpus.load(domain), seeds) for domain in CALL_DOMAINS]
    save_table("residuals", pd.concat(tables))
    save_table("runtime", measure_runtime())
