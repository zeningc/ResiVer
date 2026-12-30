"""Verify a whole episode against replicas run by other agents.

Contracts check that a tool did what it was asked. They cannot tell whether the agent asked for the
right thing. Replicas can: other agents solve the same task on forks of the state, and the resulting
deltas vote. The agents here are simulated with different error rates.
"""

import random

from shop import Shop, new_state

from resiver import (
    ConsensusVerifier,
    DictBackend,
    ReliabilityEstimator,
    delta_signature,
    episode_delta,
    outcome_classes,
)

ERROR_RATES = {"agent-a": 0.10, "agent-b": 0.20, "agent-c": 0.30, "agent-d": 0.45, "agent-e": 0.60}


def run_agent(name: str, start: dict, task: dict, rng: random.Random) -> dict:
    """Let an agent work on a fork of ``start`` and return the net effect."""
    fork = DictBackend(start).fork().state
    request = dict(task)
    if rng.random() < ERROR_RATES[name]:
        if rng.random() < 0.4:
            return {}  # claims success without calling the tool
        request["items"] = [{**item, "quantity": item["quantity"] + 1} for item in task["items"]]
        if rng.random() < 0.5:
            request["address"] = "address on file"
    Shop(fork).place_order(**request)
    return episode_delta(start, fork)


def random_task(state: dict, rng: random.Random) -> dict:
    return {
        "user_id": rng.choice(sorted(state["users"])),
        "items": [{"sku": rng.choice(sorted(state["products"])), "quantity": rng.randint(1, 3)}],
        "address": f"{rng.randint(1, 99)} Oak Street",
    }


def main() -> None:
    rng = random.Random(3)
    state, names = new_state(), list(ERROR_RATES)

    # Reliability from past tasks. Nobody knows which of these runs were correct.
    history = []
    for _ in range(120):
        task = random_task(state, rng)
        history.append([delta_signature(run_agent(name, state, task, rng)) for name in names])
    estimator = ReliabilityEstimator().fit(outcome_classes(history))
    reliability = dict(zip(names, estimator.reliability))
    print("agent      estimated  true")
    for name in names:
        print(f"{name}    {reliability[name]:.2f}       {1 - ERROR_RATES[name]:.2f}")

    # Verify new runs of the weakest agent.
    verifier = ConsensusVerifier(reliability)
    for _ in range(3):
        task = random_task(state, rng)
        delta = run_agent("agent-e", state, task, rng)
        replicas = {
            name: lambda name=name, task=task: run_agent(name, state, task, rng)
            for name in names
            if name != "agent-e"
        }
        verdict = verifier.verify("agent-e", delta, replicas)
        print(
            f"\n{'accepted' if verdict.accepted else 'rejected'} with score {verdict.score:.2f}"
            f" after {len(verdict.replicas)} replicas"
        )
        for item in verdict.discrepancies:
            print(f"  {item.render()}")


if __name__ == "__main__":
    main()
