# Replica consensus

Contracts verify tools. To verify an agent, let other agents attempt the same task on forks of the state
and compare the resulting deltas.

```python
start = backend.fork().state
delta = episode_delta(start, state_after_the_run)

verdict = ConsensusVerifier(reliability).verify(
    "agent-a",
    delta,
    {"agent-b": run_b, "agent-c": run_c, "agent-d": run_d},  # functions that return a delta
)
if not verdict.accepted:
    print(verdict.discrepancies)
```

`episode_delta` renames records created during the episode by content, so that two runs with the same
effect agree even if the store assigned different identifiers.

## Reliability without labels

`ReliabilityEstimator` learns how often each agent reaches the correct state from past tasks, using only
the agreement between runs:

```python
signatures = [[delta_signature(delta) for delta in runs] for runs in past_tasks]
estimator = ReliabilityEstimator().fit(outcome_classes(signatures))
reliability = dict(zip(agents, estimator.reliability))
```

The model assumes one unknown correct outcome per task. A run of agent *m* reaches it with probability
*r<sub>m</sub>*. A failing run leaves the state unchanged with probability `omission`; otherwise it lands on
a wrong outcome, which another failing run shares with probability `collision`. All parameters are fitted
with expectation maximisation.

The separate omission term matters. Agents often fail by doing nothing, and all runs that do nothing have
the same empty delta. A plain majority vote would count this as agreement.

Runs of one model make the same mistakes. Use replicas of different models where possible, and pass
`groups` if several columns belong to one model.

## Score

The score of a run is the weighted share of runs with the same delta. Every replica *i* votes with weight
*r<sub>i</sub>*, and the verified run supports itself with its own reliability:

```
score = (r_own + sum of r_i over agreeing replicas) / (1 + sum of all r_i)
```

A run is accepted if the score is at least 1/2.

## Cost

Replicas are given as functions and run one after the other, most reliable first. Execution stops as soon
as the remaining votes cannot change the decision, which saves about 40% of the runs with five replicas. A
rejected run still gets all replicas, because the proposed reference should rest on every vote. Pass
`diagnose=False` if the decision is all you need.

If another outcome holds at least 40% of the weight, it becomes the reference. The verdict then contains
the discrepancies between the two deltas, and the name of the replica whose result could replace the
rejected one.
