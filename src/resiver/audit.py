"""Static checks on recorded traces that need no contract."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .schema import StateSchema
from .state import same_value
from .trace import Trace


@dataclass
class ArgumentUsage:
    """How often an argument reached the field of the same name on the record it addresses."""

    tool: str
    argument: str
    persisted: int = 0
    ignored: int = 0
    #: The field already had the requested value, so the call says nothing about the tool.
    unchanged: int = 0

    @property
    def suspicious(self) -> bool:
        """The argument never had an effect although it asked for a change."""
        return self.ignored > 0 and self.persisted == 0


def audit_arguments(
    traces: Iterable[Trace], schema: StateSchema | None = None
) -> list[ArgumentUsage]:
    """Find arguments that a tool accepts but does not store.

    An argument that has the same name as a field of a record addressed by the call is expected to
    be written to that field.
    """
    schema = schema or StateSchema()
    table: dict[tuple[str, str], ArgumentUsage] = {}
    for trace in traces:
        identifiers = {value for value in trace.args.values() if isinstance(value, str)}
        targets = [
            (key, record)
            for key, record in trace.pre.items()
            if key[1] in identifiers
            and key[0] not in schema.static_collections
            and isinstance(record, dict)
        ]
        written = {path: new for path, _, new in trace.changes}
        for argument, value in trace.args.items():
            if isinstance(value, (list, dict)) or argument.endswith("_id"):
                continue
            for key, record in targets:
                if argument not in record or value == key[1]:
                    continue
                usage = table.setdefault(
                    (trace.tool, argument), ArgumentUsage(trace.tool, argument)
                )
                if same_value(record[argument], value):
                    usage.unchanged += 1
                elif same_value(written.get((*key, argument)), value):
                    usage.persisted += 1
                else:
                    usage.ignored += 1
    return [table[key] for key in sorted(table)]
