# Benchmarks

Experiments on public trajectories of [tau-bench](https://github.com/sierra-research/tau-bench) and
[tau2-bench](https://github.com/sierra-research/tau2-bench). Every recorded tool call is executed again in
the matching environment, which yields the state before and after each write. All numbers come from these
replays; no model is called.

## Running

```bash
pip install -e ".[benchmarks]"          # from the repository root
python -m benchmarks download           # environments and trajectories, about 1.5 GB
python -m benchmarks all                # two to three hours on two CPU cores with 8 GB of memory
```

Single experiments run by name, for example `python -m benchmarks replay defect`. `replay` comes first,
because the others read its output. `RESIVER_BENCH_DATA` moves downloads and intermediate files out of
`benchmarks/data/`. Tables are written to `results/`, figures to `figures/`. The figures only need the
tables, so `python -m benchmarks figures` works in a fresh clone.

## Data

| Collection | Content | Used for |
|---|---|---|
| [AgentSuite trajectories](https://huggingface.co/datasets/AgentSuite/tau2-bench-trajectories) | 30 agent models, one run on each of the 278 tasks of tau2-bench | all experiments |
| tau2-bench, `results/final` | 4 agent models, four runs per task | replicas of the same model |
| tau-bench, `historical_trajectories` | 2 agent models on the original environments | natural faults |

Replaying in release 0.2.0 of the environments reproduces 99.5% (retail), 99.9% (airline) and 100% (four
trials) of the published tool responses. The verdict on the final state agrees with the published one for
7,532 of 7,544 episodes.

## Experiments

| Name | Question | Tables | Figure |
|---|---|---|---|
| `defect` | Do contracts find faults that occur in real benchmark tools? | `defect_*`, `argument_audit` | |
| `injection` | How many injected faults of seven kinds are found, at how many false alarms? | `injection`, `residuals`, `runtime` | `injection` |
| `learning` | How many traces are needed, and how many of them may be faulty? | `learning_curve`, `contamination` | `synthesis` |
| `lag` | How long to wait before a write counts as lost? | `replication_lag` | `readback` |
| `readback` | When should written records be read again? | `readback` | `readback` |
| `agent_side` | Can silent failures be recognised from the outcome of an episode? | `detection`, `reliability` | `detection`, `reliability` |
| `decisions` | How common are silent failures, and what do diagnosis and repair achieve? | `prevalence*`, `decisions`, `replica_*`, `ablation` | `prevalence` |
| `llm_judge` | How well does a small language model judge the read-back? (optional) | `llm_judge` | |

## Baselines

Tool side (`detectors.py`): status check, state-changed check, argument echo, delta templates, isolation
forest, unary invariants, and TCR-State (`tcr_state.py`), which applies the cross-fitted conditional
residuals of TRACE to state deltas.

Agent side (`agent_side.py`): completion claims, three supervised transcript classifiers, agreement of
closing messages, call sequences and deltas, the Dawid-Skene posterior, and BASTION-FieldVote
(`field_vote.py`), which applies the position-wise consistency voting of BASTION to state fields.

## Files

| File | Content |
|---|---|
| `environments.py` | access to the environments with change tracking |
| `replay.py` | episodes and calls with their state changes |
| `injection.py` | data splits and fault injection, shared by the tool-side experiments |
| `episodes.py` | outcome matrices and replica draws, shared by the agent-side experiments |
