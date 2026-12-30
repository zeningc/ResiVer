"""Verify writes before an agent tells the user that they succeeded.

The agent is scripted, so the example runs without a model. The state store is eventually
consistent: reads may return old data for a short time after a write.
"""

import copy
import random

from shop import RegressedShop, Shop, new_state, random_call

from resiver import DictBackend, StateGuard, TraceRecorder, VisibilityDeadline, learn_contracts


class Clock:
    """Simulated time, so that the example does not wait."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class LaggingBackend(DictBackend):
    """Serves the previous version of a record until ``lag`` seconds after a write."""

    def __init__(self, state: dict, clock: Clock, lag: float):
        super().__init__(state)
        self.clock, self.lag = clock, lag
        self.visible = copy.deepcopy(state)
        self.changed_at: dict = {}

    def read(self, key):
        collection, identifier = key
        current = self.state[collection].get(identifier)
        if current != self.visible[collection].get(identifier):
            if self.clock() - self.changed_at.setdefault(key, self.clock()) < self.lag:
                return copy.deepcopy(self.visible[collection].get(identifier))
            self.visible[collection][identifier] = copy.deepcopy(current)
            del self.changed_at[key]
        return copy.deepcopy(current)


def learn(state: dict, rng: random.Random):
    shop, recorder = Shop(state), TraceRecorder(DictBackend(state))
    for _ in range(150):
        tool, args = random_call(state, rng)
        recorder.record(tool, args, lambda tool=tool, args=args: getattr(shop, tool)(**args))
    return learn_contracts(recorder.log)


def main() -> None:
    rng = random.Random(1)
    state = new_state(seed=1)
    contracts = learn(state, rng)
    order_id = next(key for key, order in state["orders"].items() if order["status"] == "placed")

    # Delays measured in production between acknowledgement and visibility of a write, in seconds.
    lags = [rng.expovariate(4) for _ in range(500)]
    clock = Clock()
    guard = StateGuard(
        contracts,
        LaggingBackend(state, clock, lag=0.4),
        deadline=VisibilityDeadline.calibrate(lags, alpha=0.01),
        clock=clock,
        sleep=clock.sleep,
    )
    print(f"visibility deadline: {guard.deadline.seconds:.2f} s\n")

    shop = RegressedShop(state)
    script = [
        ("user", f"Please send {order_id} to 5 Harbour Road and order a rug for me as well."),
        ("tool", shop.change_address, {"order_id": order_id, "address": "5 Harbour Road"}),
        (
            "tool",
            shop.place_order,
            {
                "user_id": state["orders"][order_id]["user_id"],
                "items": [{"sku": "sku-104", "quantity": 1}],
                "address": "5 Harbour Road",
            },
        ),
        ("agent", "Both done! Your order goes to 5 Harbour Road and the rug is on its way."),
    ]
    for step in script:
        if step[0] == "tool":
            _, tool, args = step
            print(f"tool   {tool.__name__} -> {guard.execute(tool.__name__, args, tool)}")
        elif step[0] == "agent":
            # The claim is held back until every write behind it is confirmed.
            failed = [report for report in guard.settle() if not report.ok]
            if failed:
                print("\nclaim withheld, feedback for the agent:")
                print("\n".join(report.render() for report in failed))
            else:
                print(f"agent  {step[1]}")
        else:
            print(f"user   {step[1]}")


if __name__ == "__main__":
    main()
