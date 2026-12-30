# Runtime verification

`StateGuard` sits between an agent and its tools. For every call of a tool with a contract it takes a
snapshot of the related records, runs the tool, and later compares the new state with the contract.

```python
guard = StateGuard(contracts, backend)
cancel_order = guard.wrap(cancel_order)

...  # the agent works
reports = guard.settle()  # before a message goes out
failed = [r for r in reports if not r.ok]
```

`report.render()` describes the discrepancies in a form that can be returned to the agent as a tool
message. `report.corrections` lists the changes that would repair the state. Nothing is applied
automatically.

## Connecting an agent framework

Any framework works that lets you intercept a tool call. Use the variant that fits its hook:

```python
# a Python function, sync or async
tool = guard.wrap(tool)

# a dispatcher that receives a name and arguments
result = guard.execute(name, arguments, lambda **args: registry[name](**args))
result = await guard.execute_async(name, arguments, session_call)

# separate hooks before and after a call
obligation = guard.begin(name, arguments)
guard.complete(obligation, result)
```

If tools report errors as text, pass `is_error=lambda result: ...`. A call that reports a failure must
leave the state unchanged, and the guard checks that as well.

## Modes

| | `mode="deferred"` (default) | `mode="immediate"` |
|---|---|---|
| Verification | on `settle()` | after every call |
| Reads | once per claim, or before the next write to the same record | once per write |
| Use | interactive agents | batch jobs, tests, critical tools |

`on_failure` decides what happens with failed reports: `"report"` returns them, `"raise"` raises
`SilentFailure`, and a callable receives them one by one.

A guard keeps the pending writes of one conversation. Create one guard per session; contracts and
backends can be shared.

## Overlapping writes

Two writes to one record could hide each other's faults if only the final state were read. When a call is
about to touch a record of a pending write, the guard therefore settles the pending write first. The
reports appear in the next `settle()`.

## Stores that show writes late

A replicated store may return old data for a while after it acknowledged a write. Reading too early looks
exactly like a lost write. Measure the delay between acknowledgement and visibility for some successful
writes and calibrate a deadline:

```python
deadline = VisibilityDeadline.calibrate(lags_in_seconds, alpha=0.01)
guard = StateGuard(contracts, backend, deadline=deadline)
```

The guard re-reads records with discrepancies at growing intervals and reports a failure only after the
deadline. At most a share `alpha` of successful writes becomes visible later, whatever the distribution of
the delays, as long as the calibration data come from the same distribution. A consistent read ends the
wait at once, so the deadline only costs time for real failures.

## What is compared

By default, the guard reads the records named by the arguments and follows references for two steps
(`hops`). Side effects outside this neighbourhood stay unnoticed. With `exhaustive=True` it compares every
record that is not in a static collection, which is practical for tests and small databases.

## Backends

A backend has three methods:

```python
class MyBackend:
    def find(self, identifier): ...  # keys (collection, id) of records with this identifier
    def read(self, key): ...  # snapshot of one record, or None
    def keys(self): ...  # all keys, or None if a listing is too expensive
```

If `keys()` returns `None`, created records are found through identifiers in the tool result.

`DictBackend` covers nested dictionaries. `SQLiteBackend` maps tables with a single-column primary key to
collections, reads foreign keys as references, decodes `JSON` columns, and can embed the rows of a child
table in their parent (`embed={"order_items": ("orders", "items")}`).

## Recording traces

`TraceRecorder` uses the same backends to record the calls contracts are learned from:

```python
recorder = TraceRecorder(backend)
cancel_order = recorder.wrap(cancel_order)
...
recorder.log.save("traces.jsonl")
```

Traces can also be produced elsewhere. Every line of the file is one call:

```json
{"tool": "cancel_order", "args": {"order_id": "order-7"},
 "pre":  {"orders": {"order-7": {"status": "placed", "user_id": "user-1"}}},
 "post": {"orders": {"order-7": {"status": "cancelled", "user_id": "user-1"}}}}
```

`pre` and `post` hold the records related to the call. An optional first line `{"schema": {...}}` carries
schema hints.
