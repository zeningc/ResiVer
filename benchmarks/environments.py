"""Access to the benchmark environments with cheap change tracking."""

from __future__ import annotations

import copy
import importlib
import json
import os
import sys
from collections.abc import Iterable, Iterator
from typing import Any, ClassVar

from resiver import Change, StateSchema, diff_records
from resiver.state import Entities, EntityKey

from .paths import TAU1, TAU2_RELEASE

SCHEMA = StateSchema(
    open_maps=frozenset({"options"}),
    nested_entities=frozenset({"variants"}),
    static_collections=frozenset({"products", "flights", "plans"}),
)
#: Numeric fields that the tools increment.
ACCUMULATORS = ("balance", "amount", "seats", "economy", "business", "total_due", "gb")


def leaves(value: Any) -> Iterator[Any]:
    """All scalar values inside a nested structure."""
    if isinstance(value, dict):
        for child in value.values():
            yield from leaves(child)
    elif isinstance(value, list):
        for child in value:
            yield from leaves(child)
    else:
        yield value


def load_environment(domain: str) -> tuple[Any, dict[str, Any]]:
    """A constructor for the environment of ``domain`` and its tasks by identifier."""
    os.environ["TAU2_DATA_DIR"] = str(TAU2_RELEASE / "data")
    if str(TAU2_RELEASE / "src") not in sys.path:
        sys.path.insert(0, str(TAU2_RELEASE / "src"))
    from loguru import logger

    logger.remove()
    module = importlib.import_module(f"tau2.domains.{domain}.environment")
    name = "get_environment_manual_policy" if domain == "telecom" else "get_environment"
    return getattr(module, name), {task.id: task for task in module.get_tasks()}


def write_tools(environment: Any) -> set[str]:
    tools = environment.tools
    return {name for name in tools.get_tools() if tools.tool_type(name).value == "write"}


def respond(environment: Any, name: str, args: dict, requestor: str) -> Any:
    from tau2.data_model.message import ToolCall

    call = ToolCall(id="call", name=name, arguments=copy.deepcopy(args), requestor=requestor)
    return environment.get_response(call)


class Database:
    """JSON view of an environment database.

    Implements the backend interface of the library. Only records that differ from the last
    :meth:`refresh` are converted again.
    """

    def __init__(self, environment: Any):
        self.environment = environment
        self._cache: dict[EntityKey, tuple[Any, Any]] = {}
        self._index: dict[str, list[EntityKey]] = {}
        self.refresh()
        self._initial = dict(self._cache)

    def refresh(self) -> list[Change]:
        """Changes since the last call."""
        changes: list[Change] = []
        present = set()
        for key, entity in self._entities():
            present.add(key)
            known = self._cache.get(key)
            if known is not None and known[0] == entity:
                continue
            record = json.loads(entity.model_dump_json())
            if known is None:
                self._add_to_index(key, record)
            changes += diff_records(known[1] if known else None, record, key)
            self._cache[key] = (entity.model_copy(deep=True), record)
        for key in [key for key in self._cache if key not in present]:
            changes += diff_records(self._cache.pop(key)[1], None, key)
        return changes

    def reset(self) -> None:
        """Restore the initial content."""
        for key in list(self._cache):
            if self._cache[key] is not self._initial.get(key):
                self._restore(key)

    def net_changes(self) -> dict:
        """Changes since the initial content as ``{path: (old, new)}``."""
        changed = [key for key in self._cache if self._cache[key] is not self._initial.get(key)]
        return {
            path: (old, new)
            for key in changed
            for path, old, new in diff_records(
                self._initial[key][1] if key in self._initial else None, self._cache[key][1], key
            )
        }

    def _restore(self, key: EntityKey) -> None:
        records = getattr(self.environment.tools.db, key[0])
        if key in self._initial:
            records[key[1]] = self._initial[key][0].model_copy(deep=True)
            self._cache[key] = self._initial[key]
        else:
            records.pop(key[1], None)
            del self._cache[key]

    def _entities(self) -> Iterator[tuple[EntityKey, Any]]:
        database = self.environment.tools.db
        for collection in type(database).model_fields:
            records = getattr(database, collection)
            if isinstance(records, dict):
                for identifier, entity in records.items():
                    yield (collection, identifier), entity
            elif isinstance(records, list):
                for entity in records:
                    field = next(name for name in type(entity).model_fields if name.endswith("_id"))
                    yield (collection, getattr(entity, field)), entity

    def _add_to_index(self, key: EntityKey, record: Any) -> None:
        names = [str(key[1])]
        for field in SCHEMA.nested_entities:
            names += record.get(field, {})
        for name in names:
            keys = self._index.setdefault(name, [])
            if key not in keys:
                keys.append(key)

    # -- backend interface --------------------------------------------------------------------

    def find(self, identifier: str) -> list[EntityKey]:
        return [key for key in self._index.get(identifier, ()) if key in self._cache]

    def read(self, key: EntityKey) -> Any:
        return self._cache[key][1] if key in self._cache else None

    def keys(self) -> set[EntityKey]:
        return set(self._cache)


class LegacyDatabase:
    """The plain dictionaries of the original tau-bench environments."""

    WRITES: ClassVar[dict[str, tuple[str, ...]]] = {
        "airline": (
            "book_reservation",
            "cancel_reservation",
            "send_certificate",
            "update_reservation_baggages",
            "update_reservation_flights",
            "update_reservation_passengers",
        ),
        "retail": (
            "cancel_pending_order",
            "exchange_delivered_order_items",
            "modify_pending_order_address",
            "modify_pending_order_items",
            "modify_pending_order_payment",
            "modify_user_address",
            "return_delivered_order_items",
        ),
    }

    def __init__(self, domain: str):
        if str(TAU1) not in sys.path:
            sys.path.insert(0, str(TAU1))
        base = f"tau_bench.envs.{domain}"
        self.data = importlib.import_module(f"{base}.data").load_data()
        tools = importlib.import_module(f"{base}.tools").ALL_TOOLS
        self.tools = {tool.get_info()["function"]["name"]: tool for tool in tools}
        self.writes = self.WRITES[domain]
        self._initial = {
            (collection, identifier): json.dumps(record)
            for collection, records in self.data.items()
            for identifier, record in records.items()
        }
        self._variants = {
            variant: product
            for product, record in self.data.get("products", {}).items()
            for variant in record["variants"]
        }
        self._dirty: set[EntityKey] = set()

    def call(self, name: str, args: dict) -> str:
        try:
            return str(self.tools[name].invoke(self.data, **copy.deepcopy(args)))
        except Exception as error:
            return f"Error: {error}"

    def changes(self, pre: Entities) -> list[Change]:
        """Changes of the records in ``pre`` and of records created by the last call."""
        changes = []
        for collection, records in self.data.items():
            keys = [key for key in pre if key[0] == collection]
            if collection not in SCHEMA.static_collections:
                created = [
                    (collection, name)
                    for name in records
                    if (collection, name) not in self._initial
                ]
                keys += [key for key in created if key not in pre and key not in self._dirty]
            for key in keys:
                found = diff_records(pre.get(key), records[key[1]], key)
                if found:
                    self._dirty.add(key)
                changes += found
        return changes

    def reset(self) -> None:
        for collection, identifier in self._dirty:
            if (collection, identifier) in self._initial:
                self.data[collection][identifier] = json.loads(
                    self._initial[(collection, identifier)]
                )
            else:
                self.data[collection].pop(identifier, None)
        self._dirty = set()

    def find(self, identifier: str) -> Iterable[EntityKey]:
        found = [(name, identifier) for name, records in self.data.items() if identifier in records]
        if not found and identifier in self._variants:
            found = [("products", self._variants[identifier])]
        return found

    def read(self, key: EntityKey) -> Any:
        record = self.data[key[0]].get(key[1])
        return record if key[0] in SCHEMA.static_collections else copy.deepcopy(record)

    def keys(self) -> set[EntityKey]:
        return {(collection, name) for collection, records in self.data.items() for name in records}
