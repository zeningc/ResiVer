"""Read-back policies on real episodes with one injected silent fault.

A policy decides when the records changed by the writes of an episode are read again. Reads that the
agent makes itself are not counted.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import pandas as pd

from resiver import Contract, Fault, Observation, Trace, synthesise
from resiver.schema import WILDCARD
from resiver.state import NEW

from .environments import SCHEMA
from .injection import MAX_TRAIN, Corpus, is_corrupted, observe
from .paths import fetch, save_table

EPISODES = {"retail": 600, "airline": 350}
POLICIES = ("eager", "primary record", "end of episode", "claim-gated")


@dataclass
class Write:
    trace: Trace
    call: Observation
    contract: Contract
    position: int
    #: Records the contract expects to change, with the number of changed fields.
    records: Counter


def record_of(path: tuple, index: int) -> tuple[str, str]:
    """Record of a change. Records created by different writes are kept apart."""
    return (path[0], f"{NEW} {index}" if path[1] == NEW else path[1])


def expected_records(call: Observation, contract: Contract, index: int) -> Counter:
    records = Counter(record_of(path, index) for path in contract.expected(call))
    records.update(rule.skeleton[:2] for rule in contract.rules if rule.always_present)
    return Counter(
        {key: n for key, n in records.items() if key[0] not in SCHEMA.static_collections}
    )


def violated_records(write: Write, faulty: Observation, index: int) -> set:
    records = {record_of(path, index) for path in write.contract.verify(faulty).paths}
    collections = {collection for collection, _ in records}
    return records | {key for key in write.records if key[1] == WILDCARD and key[0] in collections}


def plan(policy: str, writes: list[Write], claims: list[int], end: int) -> list[tuple[int, set]]:
    """Rounds of reads as ``(position, records)``."""
    if policy == "eager":
        return [(write.position, set(write.records)) for write in writes]
    if policy == "primary record":
        primary = [
            max(w.records, key=lambda key: (w.records[key], str(key)), default=None) for w in writes
        ]
        return [(write.position, {key} if key else set()) for write, key in zip(writes, primary)]
    if policy == "end of episode":
        return [(end, set().union(*(write.records for write in writes)))]
    rounds, start = [], 0
    for claim in [*claims, end]:
        pending = {key for w in writes if start <= w.position < claim for key in w.records}
        if pending:
            rounds.append((claim, pending))
        start = claim
    return rounds


def first_detection(
    rounds: list[tuple[int, set]],
    writes: list[Write],
    index: int,
    faulty: Observation,
    violated: set,
) -> int | None:
    """Position of the first round that exposes the fault of write ``index``."""
    call, position = writes[index].call, writes[index].position
    altered = {
        path
        for path in {*call.delta, *faulty.delta}
        if call.delta.get(path, (None, "absent"))[1] != faulty.delta.get(path, (None, "absent"))[1]
    }
    for time, records in rounds:
        if time < position or not records & violated:
            continue
        later = [w for w in writes[index + 1 :] if w.position <= time]
        if not altered <= {path for write in later for path in write.call.delta}:
            return time
    return None


def run_domain(domain: str) -> pd.DataFrame:
    corpus, episodes = Corpus.load(domain), fetch(f"episodes_{domain}")
    rng = random.Random(0)
    models = corpus.models
    rng.shuffle(models)
    training = set(models[:15])
    contracts: dict[str, Contract] = {}
    for tool, traces in corpus.by_tool().items():
        sample = [t for t in traces if t.meta["model"] in training and not is_corrupted(t)]
        rng.shuffle(sample)
        if len(sample) >= 10:
            contracts[tool] = synthesise(tool, [observe(trace) for trace in sample[:MAX_TRAIN]])

    runs: defaultdict[int, list[Trace]] = defaultdict(list)
    for trace in corpus.traces:
        runs[trace.meta["run"]].append(trace)
    usable = [
        run
        for run, traces in runs.items()
        if traces[0].meta["model"] not in training
        and all(trace.tool in contracts and not is_corrupted(trace) for trace in traces)
    ]
    rng.shuffle(usable)

    rows = []
    for run in usable[: EPISODES[domain]]:
        episode, traces = episodes[run], runs[run]
        positions = [c.position for c in episode.calls if c.write and not c.failed and c.changed]
        if len(positions) != len(traces):
            continue
        writes = []
        for i, (trace, position) in enumerate(zip(traces, positions)):
            call, contract = observe(trace), contracts[trace.tool]
            records = expected_records(call, contract, i)
            writes.append(Write(trace, call, contract, position, records))
        claims = [i for i, (role, _) in enumerate(episode.messages) if role == "assistant"]
        end = len(episode.messages)
        plans = {policy: plan(policy, writes, claims, end) for policy in POLICIES}
        costs = {
            policy: {"reads": sum(len(records) for _, records in rounds), "rounds": len(rounds)}
            for policy, rounds in plans.items()
        }

        index = rng.randrange(len(writes))
        target = writes[index]
        for fault in Fault:
            changes = corpus.injector.inject(target.trace, fault, rng)
            faulty = target.call.with_changes(changes) if changes is not None else target.call
            if faulty.delta == target.call.delta:
                continue
            violated = violated_records(target, faulty, index)
            visible = bool(violated & set(target.records))
            for policy, rounds in plans.items():
                found = first_detection(rounds, writes, index, faulty, violated)
                limit = end + 1 if found is None else found
                unverified = sum(target.position < claim < limit for claim in claims)
                rows.append(
                    {
                        "domain": domain,
                        "episode": run,
                        "policy": policy,
                        **costs[policy],
                        "fault": str(fault),
                        "visible": visible,
                        "found": found is not None,
                        "unverified_messages": unverified,
                    }
                )
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Cost per episode, and detection of faults that touch a record the policies read."""
    keys = ["domain", "policy"]
    episodes = table.drop_duplicates([*keys, "episode"]).groupby(keys, sort=False)
    visible = table[table.visible].groupby(keys, sort=False)
    return pd.DataFrame(
        {
            "reads_per_episode": episodes.reads.mean(),
            "rounds_per_episode": episodes.rounds.mean(),
            "visible_share": table.groupby(keys, sort=False).visible.mean(),
            "recall": visible.found.mean(),
            "unverified_messages": visible.unverified_messages.mean(),
        }
    ).reset_index()


def main() -> None:
    save_table("readback", summarise(pd.concat([run_domain(domain) for domain in EPISODES])))
