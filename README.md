# ResiVer

ResiVer detects tool calls that report success without having done their job.

If a tool answers `"success"` although the write was lost, an argument was ignored, or the wrong record
changed, nothing in the transcript shows it, and the agent tells the user that everything is done. ResiVer
looks at the state instead of the message. It computes which changes a call should have caused, reads which
changes it did cause, and reports the difference.

![Overview](assets/overview.png)

What it offers:

- Contracts for tools, learned from a few dozen recorded calls and printed as readable rules. There are no
  specifications to write.
- A guard for agent loops that checks writes before a claim reaches the user, waits for stores that show
  writes late, and proposes corrections.
- Verification of the agent itself by comparing final states with replicas of other agents, weighted by a
  reliability that is estimated without labels.
- Backends for dictionaries and SQLite. Any other store needs three methods.
- Trace recording, fault injection, an argument audit and a command line tool.

The package is typed, pure Python, and depends on NumPy only.

## Installation

```bash
git clone <repository-url> resiver
pip install ./resiver
```

Python 3.10 or later is required.

## Quickstart

```python
from resiver import DictBackend, StateGuard, TraceRecorder, learn_contracts

accounts = {f"acc-{i}": {"owner": f"user-{i}", "balance": 500.0} for i in range(8)}
backend = DictBackend({"accounts": accounts})


def transfer(source, target, amount):
    accounts[source]["balance"] -= amount
    accounts[target]["balance"] += amount
    return "success"


# 1. Record calls that work.
recorder = TraceRecorder(backend)
recorded = recorder.wrap(transfer)
for i in range(30):
    recorded(f"acc-{i % 8}", f"acc-{(3 * i + 1) % 8}", 10.0 + i)

# 2. Learn what the tool does.
contracts = learn_contracts(recorder.log)
print(contracts.render())


# 3. Verify a version that loses the credit and still reports success.
def broken_transfer(source, target, amount):
    accounts[source]["balance"] -= amount
    return "success"


guard = StateGuard(contracts, backend)
guard.wrap(broken_transfer, name="transfer")("acc-1", "acc-2", 25.0)

for report in guard.settle():
    print(report.render())
```

```
transfer  (30 calls)
  accounts/{a.source}/balance := old - a.amount
  accounts/{a.target}/balance := old + a.amount
transfer(source='acc-1', target='acc-2', amount=25.0): reported success, but the state does not match its effect
  missing     accounts/acc-2/balance: expected 529.0, field unchanged
  to repair:
    accounts/acc-2/balance: 504.0 -> 529.0
```

Rules can also follow references and aggregate over lists. These were learned from an online shop in
[`examples/quickstart.py`](examples/quickstart.py):

```
cancel_order  (70 calls)
  orders/{a.order_id}/status := "cancelled"
  orders/{a.order_id}/cancel_reason := a.reason
  users/{@(a.order_id).user_id}/credit := old + @(a.order_id).total
  products/{@(a.order_id).items[j].sku}/stock := old + sum(@(a.order_id).items[j].quantity)
```

`@(a.order_id).total` is the total of the order the call refers to, so the last two lines say that the
buyer gets the money back and every item returns to stock.

## In an agent loop

```python
guard = StateGuard(contracts, backend)

while True:
    message = agent.step()
    if message.tool_calls:
        for call in message.tool_calls:
            result = guard.execute(call.name, call.arguments, tools[call.name])
            agent.add_tool_result(call.id, result)
        continue
    failed = [report for report in guard.settle() if not report.ok]
    if failed:
        agent.add_feedback("\n".join(report.render() for report in failed))
        continue
    send_to_user(message)
    break
```

`settle()` reads the records behind all writes since the last message once. There are hooks for async tools
and for frameworks with separate callbacks before and after a call, and a
[calibrated deadline](docs/runtime.md#stores-that-show-writes-late) keeps replication lag from looking like a
lost write.

## Verifying the agent

A contract shows that a tool did what it was told. Whether the agent told it the right thing is a different
question. ResiVer answers it by comparing the final state with those of other agents that solve the same
task on forks of the state:

```python
verdict = ConsensusVerifier(reliability).verify("agent-a", delta, replicas)
verdict.accepted  # does the run have enough support?
verdict.discrepancies  # which fields differ from the outcome with the most support?
```

`ReliabilityEstimator` learns from past tasks how far to trust each agent, using only the agreement between
their results. See [`examples/shadow_replicas.py`](examples/shadow_replicas.py).

## Command line

```bash
resiver learn traces.jsonl -o contracts.json     # synthesise contracts from recorded calls
resiver show contracts.json cancel_order         # print them
resiver validate traces.jsonl                    # cross-validated false-alarm rate per tool
resiver check contracts.json new.jsonl           # verify recorded calls, exit status 1 on failures
resiver audit traces.jsonl                       # arguments that a tool accepts but never stores
```

`resiver check` turns contracts into regression tests: learn them from the current release of a tool and run
them against the next one. The [trace format](docs/runtime.md#recording-traces) is one JSON object per line.

## Results

The [benchmarks](benchmarks) replay public trajectories of 30 agent models on tau-bench and tau2-bench.

### Tool faults

Share of 40,146 injected faults that were found, and share of 7,217 correct calls that were flagged. The
study covers 17 tools and five random splits into agent models for learning and for testing.

| Detector | Retail | | Airline | | Telecom | |
|---|--:|--:|--:|--:|--:|--:|
| | found | false alarms | found | false alarms | found | false alarms |
| State-changed | 16.2% | 0.0% | 17.8% | 0.0% | 23.3% | 0.0% |
| Argument echo | 36.2% | 0.0% | 25.9% | 0.1% | 16.7% | 0.0% |
| Isolation forest | 14.5% | 5.0% | 18.8% | 5.2% | 16.5% | 2.2% |
| Delta template | 59.7% | 0.3% | 52.4% | 2.0% | 60.9% | 0.0% |
| TCR-State | 86.5% | 3.6% | 52.2% | 4.8% | 73.4% | 1.9% |
| Unary invariants | 96.1% | 0.3% | 90.4% | 5.8% | 98.0% | 3.0% |
| **ResiVer** | **99.9%** | **0.3%** | **100.0%** | **2.0%** | **98.3%** | **0.1%** |

The benchmark itself contains such a fault. In tau2-bench, `modify_pending_order_items` stores the price and
options of the last item for all items of a call. This affects 95 of the 912 recorded calls. None of them
raised an error, and 48 of the 95 episodes were graded as correct. Contracts learned from these very traces
flag every corrupted call in the held-out part without a false alarm.

### Agent faults

AUROC for failed episodes among those that end without any visible error:

| Detector | Retail | Airline |
|---|--:|--:|
| Success claim in the last messages | 0.581 | 0.360 |
| TF-IDF transcript classifier (supervised) | 0.705 | 0.729 |
| Agreement of closing messages, 5 replicas | 0.686 | 0.574 |
| BASTION-FieldVote, 5 replicas | 0.914 | 0.875 |
| Majority of deltas, 5 replicas | 0.943 | 0.901 |
| **ResiVer, 3 replicas** | **0.935** | **0.889** |
| **ResiVer, 5 replicas** | **0.959** | **0.913** |

The full tables are in [`benchmarks/results`](benchmarks/results).

## Documentation

- [Concepts](docs/concepts.md): silent failures, deltas, residuals, and the two kinds of reference
- [The contract language](docs/contract-language.md): notation, synthesis, tuning, schema hints
- [Runtime verification](docs/runtime.md): integration, modes, replication lag, backends, trace format
- [Replica consensus](docs/consensus.md): reliability, score, early stopping, repair

| Example | Shows |
|---|---|
| [`quickstart.py`](examples/quickstart.py) | learning contracts and catching a faulty release |
| [`agent_loop.py`](examples/agent_loop.py) | holding back a claim until its writes are confirmed, with a lagging store |
| [`sqlite_orders.py`](examples/sqlite_orders.py) | tools that write to a relational database |
| [`shadow_replicas.py`](examples/shadow_replicas.py) | reliability estimation and consensus |

## Development

```bash
pip install -e ".[dev]"
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
