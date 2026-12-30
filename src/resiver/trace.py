"""Recorded calls: data model, storage and recording."""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path as FilePath
from typing import IO, Any

from .backends.base import StateBackend
from .observation import Observation
from .schema import StateSchema
from .state import (
    Change,
    Entities,
    EntityKey,
    State,
    as_entities,
    as_state,
    diff_records,
    diff_states,
    named_leaves,
)


@dataclass
class Trace:
    """One write call with the relevant part of the state before it and the changes it caused."""

    tool: str
    args: dict[str, Any]
    pre: Entities
    changes: list[Change]
    result: Any = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_states(
        cls,
        tool: str,
        args: Mapping[str, Any],
        before: State | Entities,
        after: State | Entities,
        result: Any = None,
        **meta: Any,
    ) -> Trace:
        """Build a trace from two snapshots."""
        return cls(tool, dict(args), as_entities(before), diff_states(before, after), result, meta)

    def observe(self, schema: StateSchema | None = None) -> Observation:
        return Observation(self.args, self.pre, self.changes, schema)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "tool": self.tool,
            "args": self.args,
            "pre": as_state(self.pre),
            "changes": [[list(path), old, new] for path, old, new in self.changes],
        }
        if self.result is not None:
            data["result"] = self.result
        if self.meta:
            data["meta"] = self.meta
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Trace:
        """Accepts either ``changes`` or a full ``post`` state next to ``pre``."""
        pre = as_entities(data["pre"])
        if "changes" in data:
            changes = [Change(tuple(path), old, new) for path, old, new in data["changes"]]
        elif "post" in data:
            changes = diff_states(pre, data["post"])
        else:
            raise ValueError("a trace needs either 'changes' or 'post'")
        return cls(
            data["tool"], data["args"], pre, changes, data.get("result"), dict(data.get("meta", {}))
        )


class TraceLog(list[Trace]):
    """List of traces with an optional schema, stored as JSON lines.

    The first line may hold ``{"schema": {...}}``. Every other line is one trace. Files ending in
    ``.gz`` are compressed.
    """

    def __init__(self, traces: Iterable[Trace] = (), schema: StateSchema | None = None):
        super().__init__(traces)
        self.schema = schema

    def save(self, path: str | FilePath) -> None:
        with _open(path, "wt") as stream:
            if self.schema is not None:
                stream.write(
                    json.dumps({"schema": self.schema.to_dict()}, ensure_ascii=False) + "\n"
                )
            for trace in self:
                stream.write(json.dumps(trace.to_dict(), ensure_ascii=False, default=str) + "\n")

    @classmethod
    def load(cls, path: str | FilePath) -> TraceLog:
        log = cls()
        with _open(path, "rt") as stream:
            for number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    if set(data) == {"schema"}:
                        log.schema = StateSchema.from_dict(data["schema"])
                    else:
                        log.append(Trace.from_dict(data))
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}, line {number}: {error}") from error
        return log


class StateProbe:
    """Reads the part of a state that one call can affect.

    Starting from the identifiers in the arguments, the probe follows references for ``hops``
    steps. Static collections are read but not expanded. An ``exhaustive`` probe additionally reads
    every other record that is not static, which finds side effects anywhere in the state.
    """

    def __init__(
        self,
        backend: StateBackend,
        schema: StateSchema | None = None,
        hops: int = 2,
        exhaustive: bool = False,
    ):
        self.backend = backend
        self.schema = schema or StateSchema()
        self.hops = hops
        self.exhaustive = exhaustive
        self.reads = 0

    def before(self, args: Mapping[str, Any]) -> Entities:
        """Neighbourhood of a call."""
        entities: Entities = {}
        frontier = self._references(args)
        for hop in range(self.hops + 1):
            following: dict[EntityKey, None] = {}
            for key in frontier:
                if key in entities:
                    continue
                record = self.read(key)
                if record is None:
                    continue
                entities[key] = record
                if hop < self.hops and key[0] not in self.schema.static_collections:
                    following.update(dict.fromkeys(self._references(record)))
            frontier = list(following)
        if self.exhaustive:
            for key in sorted(self.backend.keys() or ()):
                if key not in entities and key[0] not in self.schema.static_collections:
                    entities[key] = self.read(key)
        return entities

    def after(
        self,
        pre: Entities,
        known: set[EntityKey] | None,
        args: Mapping[str, Any],
        result: Any = None,
    ) -> Entities:
        """State of the same records after the call, including created ones.

        ``known`` is the listing taken before the call, if the backend provides one.
        """
        post: Entities = {}
        for key, record in pre.items():
            current = record if key[0] in self.schema.static_collections else self.read(key)
            if current is not None:
                post[key] = current
        for key in self._created(pre, known, args, result):
            record = self.read(key)
            if record is not None:
                post[key] = record
        return post

    def changes(self, pre: Entities, post: Entities) -> list[Change]:
        keys = [*pre, *(key for key in post if key not in pre)]
        return [change for key in keys for change in diff_records(pre.get(key), post.get(key), key)]

    def read(self, key: EntityKey) -> Any:
        self.reads += 1
        return self.backend.read(key)

    def _created(
        self, pre: Entities, known: set[EntityKey] | None, args: Mapping[str, Any], result: Any
    ) -> list[EntityKey]:
        if known is not None:
            return sorted((self.backend.keys() or set()) - known)
        mentioned = self._references(args) + self._references({"result": result})
        return [key for key in dict.fromkeys(mentioned) if key not in pre]

    def _references(self, value: Any) -> list[EntityKey]:
        """Records mentioned anywhere inside a value."""
        found: dict[EntityKey, None] = {}
        for name, leaf in named_leaves(value):
            collection = self.schema.referenced_collection(name) if name else None
            if collection is not None and leaf is not None and not isinstance(leaf, bool):
                found.setdefault((collection, str(leaf)))
            elif isinstance(leaf, str):
                found.update(dict.fromkeys(self.backend.find(leaf)))
        return list(found)


class TraceRecorder:
    """Records the effect of tool calls against a live backend.

    >>> recorder = TraceRecorder(backend)
    >>> cancel = recorder.wrap(cancel_order)
    >>> cancel(order_id="#W1")
    >>> recorder.log.save("traces.jsonl")
    """

    def __init__(
        self,
        backend: StateBackend,
        schema: StateSchema | None = None,
        hops: int = 2,
        exhaustive: bool = False,
    ):
        schema = schema or getattr(backend, "schema", None)
        self.probe = StateProbe(backend, schema, hops, exhaustive)
        self.log = TraceLog(schema=schema)

    def record(
        self, tool: str, args: Mapping[str, Any], invoke: Callable[[], Any], **meta: Any
    ) -> Any:
        """Run ``invoke`` and append its trace. Calls that raise are not recorded."""
        pre, known = self.probe.before(args), self.probe.backend.keys()
        args = json.loads(json.dumps(dict(args), default=str))
        result = invoke()
        post = self.probe.after(pre, known, args, result)
        self.log.append(Trace(tool, dict(args), pre, self.probe.changes(pre, post), result, meta))
        return result

    def wrap(self, function: Callable[..., Any], name: str | None = None) -> Callable[..., Any]:
        import functools

        tool = name or function.__name__

        @functools.wraps(function)
        def recorded(*args: Any, **kwargs: Any) -> Any:
            return self.record(
                tool, bind_arguments(function, args, kwargs), lambda: function(*args, **kwargs)
            )

        return recorded


def bind_arguments(
    function: Callable[..., Any], args: tuple, kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """Arguments by name, including defaults and flattened ``**kwargs``."""
    import inspect

    signature = inspect.signature(function)
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    named: dict[str, Any] = {}
    for name, value in bound.arguments.items():
        if signature.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
            named.update(value)
        elif name != "self":
            named[name] = value
    return named


def _open(path: str | FilePath, mode: str) -> IO[Any]:
    opener: Any = gzip.open if str(path).endswith(".gz") else open
    return opener(path, mode, encoding="utf-8")
