"""Daily inventory simulation of an (s, Q) or (R, S) policy with lost sales.

Each day: receive orders due today, serve demand from stock (unmet demand is lost), then
review. Lead times are drawn per order from a normal distribution, rounded, at least one day.
The books always balance: start + receipts - sold = end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .inventory import order_now


@dataclass
class SimResult:
    days: int
    demand: int
    sold: int
    lost: int
    start: int
    end: int
    receipts: int
    orders: int
    stockout_days: int
    avg_on_hand: float
    pipeline_end: int

    @property
    def fill_rate(self) -> float:
        return self.sold / self.demand if self.demand else 1.0


def simulate(demand, levels, q: int, *, policy: str = "sQ", review_days: int = 7,
             lt_mean: float = 7.0, lt_sd: float = 0.0, start_inventory: int | None = None,
             moq: int = 1, case_pack: int = 1, rng: np.random.Generator | None = None) -> SimResult:
    """``levels`` is the reorder point (sQ) or order-up-to level (RS) for each day, or one number."""
    demand = np.asarray(demand, dtype=int)
    n = len(demand)
    levels = np.broadcast_to(np.asarray(levels, dtype=float), (n,))
    rng = rng or np.random.default_rng(0)
    on_hand = int(start_inventory if start_inventory is not None else levels[0] + q // 2)
    start = on_hand
    arrivals: dict[int, int] = {}
    pipeline = receipts = sold = lost = orders = stockout_days = 0
    inv_sum = 0.0
    for d in range(n):
        got = arrivals.pop(d, 0)
        on_hand += got
        receipts += got
        pipeline -= got
        want = int(demand[d])
        served = min(on_hand, want)
        on_hand -= served
        sold += served
        if served < want:
            lost += want - served
            stockout_days += 1
        if policy == "sQ" or d % review_days == 0:
            qty = order_now(policy, int(levels[d]), q, on_hand + pipeline, moq, case_pack)
            if qty > 0:
                lt = max(1, int(round(rng.normal(lt_mean, lt_sd)))) if lt_sd > 0 else max(1, int(round(lt_mean)))
                arrivals[d + lt] = arrivals.get(d + lt, 0) + qty
                pipeline += qty
                orders += 1
        inv_sum += on_hand
    return SimResult(n, int(demand.sum()), sold, lost, start, on_hand, receipts, orders,
                     stockout_days, inv_sum / max(n, 1), pipeline)
