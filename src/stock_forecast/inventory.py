"""Safety stock, reorder point, EOQ and order rounding.

Notation (all demand figures per planning period):
    mu       mean demand per period (from the forecast)
    sigma    forecast error standard deviation per period (from backtest errors)
    L, sL    lead time mean and standard deviation, in periods
    R        review period (0 for continuous review)

Lead-time demand over a protection interval P = L + R:
    mean_P = mu * P
    sd_P   = sqrt(P * sigma^2 + mu^2 * sL^2)

Cycle service level alpha:  SS = z * sd_P,  z = Phi^-1(alpha)
Fill rate beta:             find k with G(k) = (1 - beta) * Q / sd_P,  SS = k * sd_P
                            (Q = order quantity for (s, Q); Q = mu * R for (R, S))
EOQ:                        sqrt(2 * D * S / (h * c)),  D annual demand, S order cost,
                            h annual holding rate, c unit cost
"""

from __future__ import annotations

import math

import numpy as np

from .stats import inverse_normal_loss, norm_ppf


def ltd_sd(mu: float, sigma: float, periods: float, periods_sd: float) -> float:
    return math.sqrt(max(periods, 0.0) * sigma ** 2 + mu ** 2 * periods_sd ** 2)


def safety_stock_csl(sd: float, alpha: float) -> float:
    return norm_ppf(alpha) * sd


def safety_stock_fill(sd: float, beta: float, cycle_demand: float) -> float:
    """Safety stock for a fill-rate target. Never negative: when the order quantity alone
    reaches the target, no safety stock is held."""
    if sd <= 0:
        return 0.0
    k = inverse_normal_loss((1.0 - beta) * cycle_demand / sd)
    return max(0.0, k * sd)


def eoq(annual_demand: float, order_cost: float, unit_cost: float, holding_rate: float) -> float:
    h = unit_cost * holding_rate
    if annual_demand <= 0 or h <= 0:
        return 0.0
    return math.sqrt(2.0 * annual_demand * order_cost / h)


def round_order(q: float, moq: int = 1, case_pack: int = 1) -> int:
    """Round up to at least the MOQ, then up to a whole number of cases."""
    case_pack = max(1, int(case_pack))
    q = max(float(q), float(moq), 1.0)
    return int(math.ceil(q / case_pack - 1e-9) * case_pack)


def bootstrap_ltd_quantile(history, lt_mean: float, lt_sd: float, alpha: float,
                           rng: np.random.Generator, n: int = 2000, window: int = 52) -> float:
    """alpha-quantile of lead-time demand by resampling recent periods (lead time in periods,
    itself drawn from a normal). Used for intermittent items under a cycle service level,
    where a normal lead-time demand is a poor fit."""
    hist = np.asarray(history, dtype=float)[-window:]
    hist = hist[np.isfinite(hist)]
    if hist.size == 0:
        return 0.0
    lts = np.maximum(rng.normal(lt_mean, lt_sd, n), 0.05)
    whole = np.ceil(lts).astype(int)
    draws = rng.choice(hist, size=(n, int(whole.max())), replace=True)
    mask = np.arange(draws.shape[1]) < whole[:, None]
    totals = (draws * mask).sum(axis=1) * (lts / whole)
    return float(np.quantile(totals, alpha))


def policy_params(mu: float, sigma: float, lt_periods: float, lt_sd_periods: float, *,
                  annual_demand: float, item, service: float, service_type: str = "fill",
                  policy: str = "sQ", review_periods: float = 1.0, intermittent: bool = False,
                  history=None, rng: np.random.Generator | None = None) -> dict:
    """Reorder point (s, Q) or order-up-to level (R, S), with safety stock and lot size."""
    q = round_order(eoq(annual_demand, item.order_cost, item.unit_cost, item.holding_rate),
                    item.moq, item.case_pack)
    protect = lt_periods + (review_periods if policy == "RS" else 0.0)
    mean = mu * protect
    sd = ltd_sd(mu, sigma, protect, lt_sd_periods)
    cycle = q if policy == "sQ" else mu * review_periods
    if service_type == "csl" and intermittent and history is not None:
        level = bootstrap_ltd_quantile(history, protect, lt_sd_periods, service,
                                       rng or np.random.default_rng(0))
        ss = max(0.0, level - mean)
    elif service_type == "csl":
        ss = max(0.0, safety_stock_csl(sd, service))
    else:
        ss = safety_stock_fill(sd, service, cycle)
    level = int(math.ceil(mean + ss - 1e-9))
    return {"q": q, "mean_ltd": mean, "sd_ltd": sd, "ss": ss, "rop": level, "protect": protect}


def order_now(policy: str, level: int, q: int, inv_position: float, moq: int, case_pack: int) -> int:
    """Units to order today given the inventory position."""
    if policy == "sQ":
        if inv_position > level:
            return 0
        return int(q * (math.floor((level - inv_position) / q) + 1))
    gap = level - inv_position
    return round_order(gap, moq, case_pack) if gap > 0 else 0
