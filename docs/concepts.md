# Concepts

## Silent failures

A tool call fails silently if it reports success although the state it left behind is not the state the
call asked for. Nothing in the transcript shows the problem, so the agent passes the wrong claim on to the
user. There are two sources:

- The tool is wrong. A write is lost, an argument is ignored, a value is computed from the wrong record, or
  a second record changes as well.
- The agent is wrong. The tools do what they are told, but the agent called the wrong one, called it with
  wrong arguments, or did not call it at all.

ResiVer detects both by comparing states instead of messages.

## State, delta, residual

A *state* is a set of identifiable records: `{collection: {identifier: record}}`. The *delta* of a call
lists every leaf that changed, with its old and new value:

```
orders/order-1074/status:        "placed" -> "cancelled"
users/user-3/credit:             12.0 -> 156.54
```

Before deltas are compared, incidental variation is removed. Identifiers that the call generated become
`<new>`, and a shortened list is recorded as one change of its length.

The *residual* is the difference between the observed delta and a *reference delta*. Every discrepancy
has a kind:

| Kind | Meaning | Typical causes |
|---|---|---|
| `missing` | A change of the reference did not happen | lost write, partial write, ignored argument |
| `mismatch` | The change happened with another value | wrong value, wrong element of a list |
| `unexpected` | A change is not part of the reference | wrong target, duplicate write, side effect |

A consistent call has an empty residual. The question is where the reference comes from.

## Reference A: contracts

For tool faults, the reference is computed by a *contract*: a small program per written field that maps
the arguments and the state before the call to the new value. Contracts are synthesised from recorded
calls, so nobody has to write them down. [The contract language](contract-language.md) describes the
programs and the search.

A contract answers whether a tool did what it usually does for these arguments. It needs no labels, and
the search tolerates a share of faulty calls in the recordings.

## Reference B: replicas

A contract cannot tell that an agent cancelled the wrong order, because the tool cancelled exactly the
order it was given. For agent faults, the reference is the outcome that independent runs of the same task
agree on. The runs work on forks of the state and are compared by their net deltas. How much a run counts
depends on the reliability of its agent, which is estimated without labels.
[Replica consensus](consensus.md) has the details.

## When to look

Reading the state after every write doubles the number of calls. Reading it at the end lets wrong claims
through. ResiVer reads *before a claim*: writes are collected, and the records they touched are read once
before the next message leaves the system. [Runtime verification](runtime.md) explains how this works
with overlapping writes and with stores that show writes late.
