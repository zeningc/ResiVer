"""Learn what tools do from recorded calls, then catch a release that breaks them silently."""

import random

from shop import RegressedShop, Shop, new_state, random_call

from resiver import DictBackend, StateGuard, TraceRecorder, learn_contracts


def main() -> None:
    rng = random.Random(0)

    # 1. Record calls of the current release.
    state = new_state()
    shop = Shop(state)
    recorder = TraceRecorder(DictBackend(state))
    for _ in range(200):
        tool, args = random_call(state, rng)
        recorder.record(tool, args, lambda tool=tool, args=args: getattr(shop, tool)(**args))

    # 2. Learn one contract per tool.
    contracts = learn_contracts(recorder.log)
    print(contracts.render(), end="\n\n")

    # 3. Verify calls of the next release. All of them report success.
    shop = RegressedShop(state)
    guard = StateGuard(contracts, DictBackend(state), mode="immediate")
    place, change, cancel = map(
        guard.wrap, (shop.place_order, shop.change_address, shop.cancel_order)
    )

    items = [{"sku": "sku-101", "quantity": 2}, {"sku": "sku-104", "quantity": 1}]
    order_id = place(user_id="user-3", items=items, address="12 Oak Street")["order_id"]
    change(order_id=order_id, address="7 Mill Lane")
    cancel(order_id=order_id, reason="no longer needed")

    for report in guard.history:
        print(report.render(), end="\n\n")


if __name__ == "__main__":
    main()
