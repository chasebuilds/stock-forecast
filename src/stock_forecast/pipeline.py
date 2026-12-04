"""End-to-end: classify, backtest and select, forecast with intervals, plan, simulate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .backtest import (
    BacktestConfig,
    BacktestResult,
    backtest,
    bootstrap_quantiles,
    candidates,
    detect_season,
    empirical_quantiles,
    error_sigma,
)
from .classify import abc_classes, classify_series, xyz_class
from .data import (
    DAYS_PER_PERIOD,
    PERIODS_PER_YEAR,
    SEASON_CANDIDATE,
    Item,
    Sales,
    Series,
    build_series,
    daily_demand,
    n_periods,
    target_freq,
)
from .inventory import order_now, policy_params
from .methods import METHODS
from .sim import SimResult, simulate

DEFAULT_H = {"D": 14, "W": 4, "M": 3}
DEFAULT_STEP = {"D": 7, "W": 2, "M": 1}
DEFAULT_HORIZON = {"D": 56, "W": 13, "M": 6}
INTERVAL_Q = (0.05, 0.5, 0.95)


@dataclass
class Config:
    freq: str | None = None
    stockouts: str = "impute"
    service: float = 0.95
    service_type: str = "fill"  # "fill" (beta) or "csl" (alpha)
    policy: str = "sQ"  # "sQ" or "RS"
    review_days: int = 7
    horizon: int | None = None
    n_origins: int = 12
    seed: int = 0


@dataclass
class SkuResult:
    sku: str
    name: str
    freq: str
    starts: list
    history: np.ndarray
    censored: int
    sbc: str
    adi: float
    cv2: float
    seasonal: bool
    m: int
    method: str
    short_history: bool
    backtest: BacktestResult | None
    forecast: np.ndarray
    quantiles: dict = field(default_factory=dict)
    sigma: float = float("nan")
    xyz: str = "Z"
    abc: str = "C"
    annual_qty: float = 0.0
    annual_value: float = 0.0


def _cfg_bt(freq: str, cfg: Config) -> BacktestConfig:
    return BacktestConfig(h=DEFAULT_H[freq], n_origins=cfg.n_origins, step=DEFAULT_STEP[freq], seed=cfg.seed)


def analyze_series(s: Series, item: Item | None, cfg: Config) -> SkuResult:
    freq = s.freq
    y = s.filled()
    sbc, adi, cv2 = classify_series(s.demand)
    m = SEASON_CANDIDATE[freq]
    intermittent = sbc in ("intermittent", "lumpy")
    seasonal = (not intermittent) and detect_season(y, m)
    bt_cfg = _cfg_bt(freq, cfg)
    horizon = cfg.horizon or DEFAULT_HORIZON[freq]
    short = len(y) < max(2 * bt_cfg.h, 8) + bt_cfg.h + bt_cfg.step
    interval = "bootstrap" if intermittent else "empirical"
    bt = None
    if short:
        method = "ses" if len(y) >= 3 else "naive"
    else:
        bt = backtest(y, s.demand, m, candidates(sbc, seasonal), bt_cfg, interval)
        method = bt.best
    fit = METHODS[method](y, m)
    f = fit.forecast(horizon)
    rng = np.random.default_rng(cfg.seed)
    if interval == "bootstrap":
        qs = bootstrap_quantiles(y, f, INTERVAL_Q, 500, rng)
    elif bt is not None:
        qs = empirical_quantiles(bt.scores[method].errors, f, INTERVAL_Q)
    else:
        res = fit.residuals(y)
        qs = empirical_quantiles(res.reshape(-1, 1), f, INTERVAL_Q)
    if bt is not None:
        sigma = error_sigma(bt.scores[method].errors)
    else:
        res = fit.residuals(y)
        sigma = float(np.sqrt(np.mean(res ** 2))) if res.size > 1 else float(np.sqrt(max(f[0], 1.0)))
    if not np.isfinite(sigma):
        sigma = float(np.sqrt(max(f[0], 1.0)))
    ppy = PERIODS_PER_YEAR[freq]
    recent = y[-int(ppy):]
    annual_qty = float(np.mean(recent) * ppy) if recent.size else 0.0
    cost = item.unit_cost if item else 1.0
    return SkuResult(
        sku=s.sku, name=item.name if item else "", freq=freq, starts=s.starts, history=y,
        censored=int(s.censored.sum()), sbc=sbc, adi=adi, cv2=cv2, seasonal=seasonal, m=m,
        method=method, short_history=short, backtest=bt, forecast=f, quantiles=qs, sigma=sigma,
        xyz=xyz_class(s.demand), annual_qty=annual_qty, annual_value=annual_qty * cost,
    )


def analyze(sales: Sales, items: dict[str, Item], cfg: Config, end: int | None = None) -> list[SkuResult]:
    series = build_series(sales, cfg.freq, cfg.stockouts, end=end)
    results = [analyze_series(s, items.get(sku), cfg) for sku, s in series.items()]
    abc = abc_classes({r.sku: r.annual_value for r in results})
    for r in results:
        r.abc = abc[r.sku]
    return results


def _item(items: dict[str, Item], sku: str) -> Item:
    return items.get(sku) or Item(sku=sku)


def _params_at(r: SkuResult, item: Item, cfg: Config, offset: int = 0, rng=None) -> dict:
    pdays = DAYS_PER_PERIOD[r.freq]
    lt, lt_sd = item.lead_time_mean / pdays, item.lead_time_sd / pdays
    review = cfg.review_days / pdays if cfg.policy == "RS" else 0.0
    span = max(1, int(math.ceil(lt + review)))
    window = r.forecast[offset: offset + span]
    mu = float(np.mean(window)) if window.size else float(r.forecast[-1])
    annual = float(np.mean(r.forecast)) * PERIODS_PER_YEAR[r.freq]
    return policy_params(mu, r.sigma, lt, lt_sd, annual_demand=annual, item=item, service=cfg.service,
                         service_type=cfg.service_type, policy=cfg.policy,
                         review_periods=cfg.review_days / pdays,
                         intermittent=r.sbc in ("intermittent", "lumpy"), history=r.history, rng=rng)


def plan(results: list[SkuResult], items: dict[str, Item], cfg: Config) -> list[dict]:
    """The reorder table: one row per SKU, sorted with the orders to place first."""
    rows = []
    for r in results:
        item = _item(items, r.sku)
        p = _params_at(r, item, cfg, rng=np.random.default_rng(cfg.seed))
        ip = None if item.on_hand is None else item.on_hand + item.on_order
        qty = 0 if ip is None else order_now(cfg.policy, p["rop"], p["q"], ip, item.moq, item.case_pack)
        if ip is None:
            reason = "on_hand not given"
        elif qty > 0:
            reason = f"position {ip:g} at or below {'reorder point' if cfg.policy == 'sQ' else 'order-up-to'} {p['rop']}"
        else:
            reason = "enough stock"
        rows.append({
            "sku": r.sku, "name": r.name, "class": r.sbc, "abc_xyz": r.abc + r.xyz, "method": r.method,
            "forecast_next": round(float(r.forecast[0]), 2), "sigma": round(r.sigma, 2),
            "lead_time_days": item.lead_time_mean, "safety_stock": round(p["ss"], 1),
            "reorder_point" if cfg.policy == "sQ" else "order_up_to": p["rop"], "lot_size": p["q"],
            "on_hand": item.on_hand, "on_order": item.on_order, "order_qty": qty,
            "order_value": round(qty * item.unit_cost, 2), "reason": reason,
        })
    rows.sort(key=lambda d: (-d["order_value"], d["sku"]))
    return rows


@dataclass
class SimSummary:
    sku: str
    sbc: str
    abc: str
    result: SimResult
    target: float
    unit_cost: float


def simulate_holdout(sales: Sales, items: dict[str, Item], cfg: Config, holdout: int | None = None,
                     truth: Sales | None = None, results: list[SkuResult] | None = None
                     ) -> tuple[list[SkuResult], list[SimSummary]]:
    """Fit on everything before the last ``holdout`` periods, then run the daily policy
    simulation over the holdout against the demand that actually happened. ``truth`` lets
    an evaluation use true demand instead of imputed sales."""
    freq = target_freq(sales.freq, cfg.freq)
    holdout = holdout or DEFAULT_HORIZON[freq]
    total = n_periods(sales, cfg.freq)
    end = total - holdout
    if end < 8:
        raise ValueError("not enough history for a holdout simulation")
    run_cfg = Config(**{**cfg.__dict__, "horizon": holdout + 12})
    results = results or analyze(sales, items, run_cfg, end=end)
    out = []
    for r in results:
        item = _item(items, r.sku)
        dem = daily_demand(truth or sales, r.sku, cfg.freq, end, total)
        rng = np.random.default_rng(cfg.seed)
        per_day = int(round(DAYS_PER_PERIOD[freq]))
        levels, q = [], None
        n_hold = int(np.ceil(len(dem) / per_day))
        for w in range(n_hold):
            p = _params_at(r, item, run_cfg, offset=w, rng=rng)
            q = q or p["q"]
            levels += [p["rop"]] * per_day
        levels = np.asarray(levels[: len(dem)], dtype=float)
        if cfg.policy == "sQ":
            start = int(levels[0] + q // 2)
        else:
            start = int(max(0, levels[0] - float(r.forecast[0]) * cfg.review_days / DAYS_PER_PERIOD[freq] / 2))
        res = simulate(dem, levels, q, policy=cfg.policy, review_days=cfg.review_days,
                       lt_mean=item.lead_time_mean, lt_sd=item.lead_time_sd, start_inventory=start,
                       moq=item.moq, case_pack=item.case_pack, rng=rng)
        out.append(SimSummary(r.sku, r.sbc, r.abc, res, cfg.service, item.unit_cost))
    return results, out


def sim_table(sims: list[SimSummary]) -> dict:
    demand = sum(s.result.demand for s in sims)
    sold = sum(s.result.sold for s in sims)
    by_class: dict[str, list[SimSummary]] = {}
    for s in sims:
        by_class.setdefault(s.sbc, []).append(s)

    def agg(group):
        d = sum(x.result.demand for x in group)
        return {
            "skus": len(group),
            "fill_volume": (sum(x.result.sold for x in group) / d) if d else 1.0,
            "fill_mean": float(np.mean([x.result.fill_rate for x in group])),
            "met_target": sum(x.result.fill_rate >= x.target for x in group),
            "avg_inv_value": float(sum(x.result.avg_on_hand * x.unit_cost for x in group)),
            "stockout_days": sum(x.result.stockout_days for x in group),
        }

    return {
        "target": sims[0].target if sims else None,
        "overall": {**agg(sims), "fill_volume": sold / demand if demand else 1.0},
        "by_class": {k: agg(v) for k, v in sorted(by_class.items())},
    }


def backtest_table(results: list[SkuResult]) -> dict:
    """Mean MASE (and other metrics) by demand class and method, over SKUs that ran it."""
    table: dict[str, dict[str, list]] = {}
    for r in results:
        if r.backtest is None:
            continue
        for name, sc in r.backtest.scores.items():
            cell = table.setdefault(r.sbc, {}).setdefault(name, [])
            cell.append((sc.mase, sc.rmsse, sc.bias, sc.spl))
        sel = r.backtest.scores[r.method]
        table.setdefault(r.sbc, {}).setdefault("selected", []).append((sel.mase, sel.rmsse, sel.bias, sel.spl))
    out = {}
    for cls, methods in table.items():
        out[cls] = {}
        for name, vals in methods.items():
            a = np.array(vals, dtype=float)
            out[cls][name] = {"n": len(vals), "mase": float(np.nanmean(a[:, 0])), "rmsse": float(np.nanmean(a[:, 1])),
                              "bias": float(np.nanmean(a[:, 2])), "spl": float(np.nanmean(a[:, 3]))}
    return out
