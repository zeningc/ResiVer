"""Verification of live tool calls.

A write reported as successful opens an *obligation*: its effect has to be confirmed by reading the
state. In the default ``deferred`` mode obligations are discharged together by
:meth:`StateGuard.settle`, which an agent loop calls before a message that claims success reaches
the user. A later write to the same records settles earlier obligations first, so every obligation
is checked against its own effect.
"""

from __future__ import annotations

import functools
import inspect
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from .backends.base import StateBackend
from .calibration import VisibilityDeadline
from .contract import ContractSet
from .observation import Observation
from .residual import Discrepancy, Kind, Residual
from .state import LENGTH, Change, Entities, EntityKey, flatten, format_path, lookup
from .trace import StateProbe, bind_arguments


@dataclass(frozen=True)
class Report:
    """Outcome of verifying one call."""

    tool: str
    args: Mapping[str, Any]
    residual: Residual
    #: Changes that would turn the observed state into the state required by the contract.
    corrections: tuple[Change, ...] = ()
    #: Number of times the affected records were read.
    rounds: int = 1

    @property
    def ok(self) -> bool:
        return not self.residual

    def render(self) -> str:
        """Description of the outcome that can be handed to an agent or an operator."""
        call = f"{self.tool}({', '.join(f'{name}={value!r}' for name, value in self.args.items())})"
        if self.ok:
            return f"{call}: verified"
        lines = [f"{call}: reported success, but the state does not match its effect"]
        lines += [f"  {item.render()}" for item in self.residual]
        if self.corrections:
            lines.append("  to repair:")
            lines += [
                f"    {format_path(path)}: {old!r} -> {new!r}"
                for path, old, new in self.corrections
            ]
        return "\n".join(lines)


class SilentFailure(RuntimeError):
    """Raised for failed reports if ``on_failure="raise"``."""

    def __init__(self, reports: list[Report]):
        super().__init__("\n".join(report.render() for report in reports))
        self.reports = reports


@dataclass
class Obligation:
    """A write whose effect has not been confirmed yet."""

    tool: str
    args: dict[str, Any]
    pre: Entities
    known: set[EntityKey] | None
    result: Any = None
    failed: bool = False
    completed_at: float = 0.0
    entities: frozenset[EntityKey] = field(default_factory=frozenset)


class StateGuard:
    """Verifies the effect of tool calls against learned contracts.

    Parameters
    ----------
    contracts:
        Contracts of the tools. Calls of other tools pass through unchecked.
    backend:
        Read access to the state the tools modify.
    mode:
        ``"deferred"`` verifies on :meth:`settle`, ``"immediate"`` after every call.
    on_failure:
        ``"report"`` returns failed reports, ``"raise"`` raises :class:`SilentFailure`. A callable
        is invoked with every failed report.
    deadline:
        Visibility deadline of an eventually consistent store. Discrepancies are re-read until then.
    is_error:
        Recognises results that report a failure, such as ``lambda r: str(r).startswith("Error")``.
        A call that reports a failure must leave the state unchanged.
    hops, exhaustive:
        Part of the state that is compared, see :class:`resiver.trace.StateProbe`.
    """

    def __init__(
        self,
        contracts: ContractSet,
        backend: StateBackend,
        *,
        mode: Literal["deferred", "immediate"] = "deferred",
        on_failure: Literal["report", "raise"] | Callable[[Report], None] = "report",
        deadline: VisibilityDeadline | None = None,
        is_error: Callable[[Any], bool] | None = None,
        hops: int = 2,
        exhaustive: bool = False,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if mode not in ("deferred", "immediate"):
            raise ValueError(f"unknown mode: {mode!r}")
        self.contracts = contracts
        self.probe = StateProbe(backend, contracts.schema, hops, exhaustive)
        self.mode = mode
        self.on_failure = on_failure
        self.deadline = deadline or VisibilityDeadline(0.0)
        self.is_error = is_error or (lambda result: False)
        self.pending: list[Obligation] = []
        self.history: list[Report] = []
        self._unreported: list[Report] = []
        self._clock = clock
        self._sleep = sleep

    # -- instrumenting calls -------------------------------------------------------------------

    def begin(self, tool: str, args: Mapping[str, Any]) -> Obligation | None:
        """Snapshot the state before a call. Returns ``None`` for tools without a contract."""
        if tool not in self.contracts:
            return None
        frozen = json.loads(json.dumps(dict(args), default=str))
        pre = self.probe.before(frozen)
        entities = self._writable(pre)
        if any(entities & obligation.entities for obligation in self.pending):
            overlapping = [item for item in self.pending if entities & item.entities]
            self.pending = [item for item in self.pending if not entities & item.entities]
            self._unreported += [self._discharge(item) for item in overlapping]
            pre = self.probe.before(frozen)
        return Obligation(tool, frozen, pre, self.probe.backend.keys(), entities=entities)

    def complete(
        self, obligation: Obligation | None, result: Any = None, failed: bool = False
    ) -> Report | None:
        """Register the outcome of a call started with :meth:`begin`."""
        if obligation is None:
            return None
        obligation.result = result
        obligation.failed = failed or self.is_error(result)
        obligation.completed_at = self._clock()
        if self.mode == "deferred":
            self.pending.append(obligation)
            return None
        report = self._discharge(obligation)
        self._handle([report])
        return report

    def execute(self, tool: str, args: Mapping[str, Any], invoke: Callable[..., Any]) -> Any:
        """Run ``invoke(**args)`` under verification and return its result."""
        obligation = self.begin(tool, args)
        try:
            result = invoke(**args)
        except Exception:
            self.complete(obligation, failed=True)
            raise
        self.complete(obligation, result)
        return result

    async def execute_async(
        self, tool: str, args: Mapping[str, Any], invoke: Callable[..., Awaitable[Any]]
    ) -> Any:
        """Like :meth:`execute` for coroutine functions."""
        obligation = self.begin(tool, args)
        try:
            result = await invoke(**args)
        except Exception:
            self.complete(obligation, failed=True)
            raise
        self.complete(obligation, result)
        return result

    def wrap(self, function: Callable[..., Any], name: str | None = None) -> Callable[..., Any]:
        """Return ``function`` with verification. Coroutine functions stay coroutine functions."""
        tool = name or function.__name__

        if inspect.iscoroutinefunction(function):

            @functools.wraps(function)
            async def verified_async(*args: Any, **kwargs: Any) -> Any:
                named = bind_arguments(function, args, kwargs)
                return await self.execute_async(tool, named, lambda **_: function(*args, **kwargs))

            return verified_async

        @functools.wraps(function)
        def verified(*args: Any, **kwargs: Any) -> Any:
            named = bind_arguments(function, args, kwargs)
            return self.execute(tool, named, lambda **_: function(*args, **kwargs))

        return verified

    # -- discharging obligations ---------------------------------------------------------------

    def settle(self) -> list[Report]:
        """Verify all pending calls. Call this before the agent reports success.

        Returns the reports of all calls verified since the last time, including those that were
        settled early by an overlapping write.
        """
        obligations, self.pending = self.pending, []
        reports = self._unreported + [self._discharge(obligation) for obligation in obligations]
        self._unreported = []
        self._handle(reports)
        return reports

    def _discharge(self, obligation: Obligation) -> Report:
        """Read the affected records until they are consistent or the deadline has passed."""
        contract = self.contracts[obligation.tool]
        schedule = self.deadline.schedule()
        rounds = 0
        while True:
            elapsed = self._clock() - obligation.completed_at
            post = self.probe.after(
                obligation.pre, obligation.known, obligation.args, obligation.result
            )
            changes = self.probe.changes(obligation.pre, post)
            call = Observation(obligation.args, obligation.pre, changes, self.contracts.schema)
            residual = (
                _untouched(call, obligation.tool) if obligation.failed else contract.verify(call)
            )
            rounds += 1
            upcoming = next((moment for moment in schedule if moment > elapsed), None)
            if not residual or upcoming is None:
                break
            self._sleep(upcoming - elapsed)
        expected = {} if obligation.failed else contract.expected(call)
        report = Report(
            obligation.tool,
            obligation.args,
            residual,
            corrections(call, residual, expected),
            rounds,
        )
        self.history.append(report)
        return report

    def _handle(self, reports: list[Report]) -> None:
        failed = [report for report in reports if not report.ok]
        if not failed:
            return
        if callable(self.on_failure):
            for report in failed:
                self.on_failure(report)
        elif self.on_failure == "raise":
            raise SilentFailure(failed)

    def _writable(self, entities: Entities) -> frozenset[EntityKey]:
        static = self.contracts.schema.static_collections
        return frozenset(key for key in entities if key[0] not in static)


def corrections(call: Observation, residual: Residual, expected: Mapping) -> tuple[Change, ...]:
    """Changes that remove the discrepancies.

    Fields of records created by the call are left out because their identifier is not part of the
    canonical delta, and so are fields whose reference value is unknown.
    """
    changes: list[Change] = []
    for item in residual:
        old, new = call.delta.get(item.path, (None, None))
        if item.path[:2] not in call.pre:
            continue
        if item.kind is Kind.UNEXPECTED and item.path[-1] == LENGTH:
            items = lookup(call.pre, item.path[:-1])
            removed = {(*item.path[:-1], i): items[i] for i in range(new, old)}
            changes += [
                Change(path, None, value)
                for prefix, element in removed.items()
                for path, value in flatten(element, prefix).items()
            ]
        elif item.kind is Kind.UNEXPECTED:
            changes.append(Change(item.path, new, old))
        elif item.path in expected:
            before, after = expected[item.path]
            changes.append(Change(item.path, before if item.kind is Kind.MISSING else new, after))
    return tuple(changes)


def _untouched(call: Observation, tool: str) -> Residual:
    """Residual of a call that must not have any effect."""
    return Residual(
        tool,
        tuple(
            Discrepancy(Kind.UNEXPECTED, path, None, new) for path, (_, new) in call.delta.items()
        ),
    )
