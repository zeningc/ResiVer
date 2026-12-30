"""Deterministic replay of public trajectories.

Every tool call of a trajectory is executed again in the matching environment. This yields the state
before and after each write and the final state of each episode, which the published files lack.
"""

from __future__ import annotations

import json
import random
import uuid
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

from resiver import Trace
from resiver.trace import StateProbe

from .environments import SCHEMA, Database, LegacyDatabase, load_environment, respond, write_tools
from .paths import TAU1, TAU2, TRAJECTORIES, store

EPISODE_DOMAINS = ("retail", "airline")
CALL_DOMAINS = ("retail", "airline", "telecom")


@dataclass
class ReplayedCall:
    tool: str
    args: dict[str, Any]
    failed: bool
    write: bool
    #: Index of the tool message in the transcript.
    position: int
    changed: tuple = ()


@dataclass
class Episode:
    """One run of an agent on a task."""

    model: str
    task: str
    trial: int
    finished: bool
    calls: list[ReplayedCall]
    messages: list[tuple[str, str]]
    #: Net state change ``{path: (old, new)}``.
    delta: dict
    #: The final state equals the state after the reference actions of the task.
    correct: bool
    #: Verdict in the published file.
    graded: bool | None = None

    @property
    def surface_clean(self) -> bool:
        """The episode ended regularly and no tool call reported an error."""
        return self.finished and not any(call.failed for call in self.calls)


@dataclass
class Fidelity:
    """Agreement between published and replayed tool responses."""

    calls: int = 0
    identical: int = 0
    counts: Counter = field(default_factory=Counter)

    def add(self, published: Any, replayed: Any) -> None:
        self.calls += 1
        self.identical += _parsed(published) == _parsed(replayed)


def _parsed(content: Any) -> Any:
    """Decoded JSON, or the content itself if it is not JSON text."""
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return content


def _arguments(call: dict) -> dict:
    return call["arguments"] if isinstance(call["arguments"], dict) else {}


def _read_lines(domain: str) -> Iterator[tuple[str, str, dict]]:
    for path in sorted(TRAJECTORIES.glob("*.jsonl")):
        with open(path) as stream:
            for line in stream:
                record = json.loads(line)
                if record["task_name"] == domain:
                    yield path.stem, record["meta"]["id"].removeprefix(f"{domain}_"), record


def _tool_messages(messages: list[dict]) -> Iterator[tuple[int, dict, dict | None]]:
    """Messages with the call that a tool message answers."""
    queue: list[dict] = []
    for index, message in enumerate(messages):
        if message.get("tool_calls"):
            queue = list(message["tool_calls"])
        call = queue.pop(0) if message["role"] == "tool" and queue else None
        yield index, message, call


def reference_deltas(environment: Any, database: Database, tasks: dict) -> dict[str, dict]:
    """Final delta of the reference actions of every task."""
    deltas = {}
    for name, task in tasks.items():
        database.reset()
        for action in task.evaluation_criteria.actions or []:
            try:
                environment.make_tool_call(
                    action.name, requestor=action.requestor, **action.arguments
                )
            except Exception:  # reference actions may probe for errors
                continue
        database.refresh()
        deltas[name] = database.net_changes()
    return deltas


def _run_episode(environment, database, writes, messages, fidelity) -> tuple[list, list, dict]:
    database.reset()
    calls: list[ReplayedCall] = []
    transcript: list[tuple[str, str]] = []
    for _, message, call in _tool_messages(messages):
        if message["role"] == "system":
            continue
        content = message.get("content") or ""
        if message.get("tool_calls"):
            if content:
                transcript.append((message["role"], content))
            transcript.append(("call", ""))
        elif call is not None:
            args = _arguments(call)
            response = respond(environment, call["name"], args, call.get("requestor", "assistant"))
            fidelity.add(content, response.content)
            write = call["name"] in writes
            changes = database.refresh() if write and not response.error else []
            failed = (
                bool(response.error) or bool(message.get("error")) or content.startswith("Error")
            )
            changed = tuple(dict.fromkeys(path[:2] for path, _, _ in changes))
            calls.append(ReplayedCall(call["name"], args, failed, write, len(transcript), changed))
            transcript.append(("tool", content))
        elif message["role"] != "tool":
            transcript.append((message["role"], content))
    return calls, transcript, database.net_changes()


def replay_episodes(domain: str) -> list[Episode]:
    """One run of every agent model on every task."""
    constructor, tasks = load_environment(domain)
    environment = constructor()
    database, writes = Database(environment), write_tools(environment)
    reference = reference_deltas(environment, database, tasks)
    fidelity, episodes = Fidelity(), []
    for model, task, record in _read_lines(domain):
        calls, transcript, delta = _run_episode(
            environment, database, writes, record["messages"], fidelity
        )
        finished = record["meta"].get("finish_reason") == "user_stop"
        correct, graded = delta == reference.get(task), bool(record["meta"]["is_correct"])
        episodes.append(
            Episode(model, task, 0, finished, calls, transcript, delta, correct, graded)
        )
    _report(f"{domain}, 30 models", fidelity, episodes)
    store(f"reference_{domain}", reference)
    return episodes


def replay_trials(domain: str) -> list[Episode]:
    """Four runs per task of four agent models."""
    constructor, tasks = load_environment(domain)
    environment = constructor()
    database, writes = Database(environment), write_tools(environment)
    reference = reference_deltas(environment, database, tasks)
    fidelity, episodes = Fidelity(), []
    for path in sorted((TAU2 / "data/tau2/results/final").glob(f"*_{domain}_*.json")):
        for run in json.loads(path.read_text())["simulations"]:
            calls, transcript, delta = _run_episode(
                environment, database, writes, run["messages"], fidelity
            )
            check = (run.get("reward_info") or {}).get("db_check") or {}
            episodes.append(
                Episode(
                    model=path.name.split("_")[0],
                    task=run["task_id"],
                    trial=run["trial"],
                    finished="stop" in str(run["termination_reason"]),
                    calls=calls,
                    messages=transcript,
                    delta=delta,
                    correct=delta == reference[run["task_id"]],
                    graded=check.get("db_match"),
                )
            )
    _report(f"{domain}, four trials", fidelity, episodes)
    return episodes


def _report(title: str, fidelity: Fidelity, episodes: list[Episode]) -> None:
    judged = [episode for episode in episodes if episode.graded is not None]
    agreement = sum(episode.graded == episode.correct for episode in judged)
    print(
        f"{title}: {len(episodes)} episodes, {fidelity.calls} calls, "
        f"{fidelity.identical / fidelity.calls:.2%} identical responses, "
        f"verdicts agree for {agreement} of {len(judged)}",
        flush=True,
    )


def collect_calls(domain: str) -> list[Trace]:
    """Successful writes of the 30-model collection."""
    numbers = random.Random(0)
    with mock.patch("uuid.uuid4", lambda: uuid.UUID(int=numbers.getrandbits(128), version=4)):
        # The telecom tools draw identifiers of new bills at random.
        return _collect_calls(domain)


def _collect_calls(domain: str) -> list[Trace]:
    constructor, tasks = load_environment(domain)
    environment = constructor()
    database, writes = Database(environment), write_tools(environment)
    traces: list[Trace] = []
    for run, (model, task, record) in enumerate(_read_lines(domain)):
        messages = record["messages"]
        if domain == "telecom":
            # Every task starts from its own state, and calls of the user change it as well.
            if not any(c["name"] in writes for m in messages for c in m.get("tool_calls") or []):
                continue
            environment, start = constructor(), tasks[task].initial_state
            data = start.initialization_data if start else None
            actions = start.initialization_actions if start else None
            environment.set_state(data, actions, [])
            database = Database(environment)
        else:
            database.reset()
        probe = StateProbe(database, SCHEMA)
        for _, _, call in _tool_messages(messages):
            if call is None:
                continue
            args, requestor = _arguments(call), call.get("requestor", "assistant")
            relevant = call["name"] in writes and requestor == "assistant"
            pre = probe.before(args) if relevant else {}
            response = respond(environment, call["name"], args, requestor)
            if relevant and not response.error:
                meta = {"run": run, "task": task, "model": model}
                traces.append(
                    Trace(call["name"], args, pre, database.refresh(), response.content, meta)
                )
            elif requestor == "user":
                database.refresh()
    print(f"{domain}: {len(traces)} successful writes", flush=True)
    return traces


def collect_legacy_calls(domain: str) -> list[Trace]:
    """Successful writes of the trajectories published with the original tau-bench."""
    database = LegacyDatabase(domain)
    probe = StateProbe(database, SCHEMA)
    traces: list[Trace] = []
    run = 0
    for model in ("gpt-4o", "sonnet-35-new"):
        path: Path = TAU1 / "historical_trajectories" / f"{model}-{domain}.json"
        for episode in json.loads(path.read_text()):
            for message in episode["traj"]:
                for call in message.get("tool_calls") or []:
                    name, args = call["function"]["name"], _parsed(call["function"]["arguments"])
                    if name not in database.writes or not isinstance(args, dict):
                        continue
                    pre = probe.before(args)
                    result = database.call(name, args)
                    if not result.startswith("Error"):
                        meta = {"run": run, "task": episode["task_id"], "model": model}
                        traces.append(Trace(name, args, pre, database.changes(pre), result, meta))
            database.reset()
            run += 1
    print(f"{domain} (original benchmark): {len(traces)} successful writes", flush=True)
    return traces


def main() -> None:
    for domain in EPISODE_DOMAINS:
        store(f"episodes_{domain}", replay_episodes(domain))
        store(f"trials_{domain}", replay_trials(domain))
        store(f"legacy_{domain}", collect_legacy_calls(domain))
    for domain in CALL_DOMAINS:
        store(f"calls_{domain}", collect_calls(domain))
