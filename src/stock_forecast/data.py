"""Reading sales and item CSVs, detecting granularity, stockout handling and aggregation.

Stockout handling (sales on a stockout day are censored: you only see what was on the shelf):

* ``impute``: replace a stockout day with an estimate of what demand would have been, the
  mean of the same weekday over the previous four uncensored weeks (weekly or monthly
  input: the mean of up to two uncensored neighbours each side), and never below the sales
  actually recorded. Use this when stockouts are frequent, so dropping them would throw
  away a lot of history, and when demand is regular enough for a neighbour average to mean
  something.
* ``exclude``: drop stockout days. A period's demand is then estimated from the rate on its
  uncensored days (sum over uncensored days times days-in-period over uncensored days); a
  period with no uncensored days becomes missing, is skipped when scoring accuracy and is
  carried forward for the smoothing recursions. Use this when you do not trust any
  estimate of lost sales; it adds no invented numbers, at the cost of noisier periods.
* ``none``: treat sales as demand. Biased low whenever stockouts happen; kept for
  comparison.
"""

from __future__ import annotations

import calendar
import csv
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np

FREQS = ("D", "W", "M")
PERIODS_PER_YEAR = {"D": 365.0, "W": 52.0, "M": 12.0}
SEASON_CANDIDATE = {"D": 7, "W": 52, "M": 12}
DAYS_PER_PERIOD = {"D": 1.0, "W": 7.0, "M": 365.25 / 12.0}
STOCKOUT_MODES = ("impute", "exclude", "none")
TRUE_WORDS = {"1", "true", "yes", "y", "t"}


@dataclass
class Item:
    sku: str
    name: str = ""
    lead_time_mean: float = 7.0  # days
    lead_time_sd: float = 0.0  # days
    unit_cost: float = 1.0
    holding_rate: float = 0.25  # per year, fraction of unit cost
    order_cost: float = 20.0
    moq: int = 1
    case_pack: int = 1
    on_hand: float | None = None
    on_order: float = 0.0


@dataclass
class Sales:
    freq: str
    starts: list[date]
    qty: dict[str, np.ndarray]
    stockout: dict[str, np.ndarray]
    price: dict[str, float] = field(default_factory=dict)


@dataclass
class Series:
    sku: str
    freq: str
    starts: list[date]
    demand: np.ndarray  # NaN marks a missing (fully censored, excluded) period
    sales: np.ndarray
    censored: np.ndarray

    def filled(self) -> np.ndarray:
        """Demand with missing periods carried forward (and back-filled at the start)."""
        y = self.demand.astype(float).copy()
        ok = np.isfinite(y)
        if not ok.any():
            return np.zeros_like(y)
        idx = np.where(ok, np.arange(len(y)), 0)
        np.maximum.accumulate(idx, out=idx)
        out = y[idx]
        first = int(np.argmax(ok))
        out[:first] = y[first]
        return out


def parse_date(s: str) -> date:
    s = s.strip().replace("/", "-")
    parts = s.split("-")
    if len(parts) == 2:
        return date(int(parts[0]), int(parts[1]), 1)
    return date(int(parts[0]), int(parts[1]), int(parts[2][:2]))


def _norm(row: dict) -> dict:
    return {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}


def detect_granularity(dates) -> str:
    """'M' if dates are at least 28 days apart, 'W' if they share a weekday and are at
    least 7 days apart, otherwise 'D'."""
    ds = sorted(set(dates))
    if len(ds) < 2:
        return "D"
    gaps = [(b - a).days for a, b in zip(ds, ds[1:], strict=False)]
    if min(gaps) >= 28:
        return "M"
    if min(gaps) >= 7 and len({d.weekday() for d in ds}) == 1:
        return "W"
    return "D"


def _month_index(d: date) -> int:
    return d.year * 12 + d.month - 1


def _source_index(d: date, freq: str, d0: date) -> int:
    if freq == "M":
        return _month_index(d) - _month_index(d0)
    days = (d - d0).days
    return days // 7 if freq == "W" else days


def read_sales(path: str | Path) -> Sales:
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for raw in csv.DictReader(fh):
            r = _norm(raw)
            qty = r.get("qty", r.get("quantity", ""))
            if not r.get("date") or not r.get("sku") or qty == "":
                continue
            rows.append((parse_date(r["date"]), r["sku"], float(qty),
                         r.get("stockout", "").lower() in TRUE_WORDS, r.get("price", "")))
    if not rows:
        raise ValueError(f"no sales rows in {path}")
    freq = detect_granularity(d for d, *_ in rows)
    if freq == "M":
        rows = [(d.replace(day=1), *rest) for d, *rest in rows]
    d0 = min(r[0] for r in rows)
    d1 = max(r[0] for r in rows)
    n = _source_index(d1, freq, d0) + 1
    if freq == "D":
        starts = [d0 + timedelta(days=i) for i in range(n)]
    elif freq == "W":
        starts = [d0 + timedelta(days=7 * i) for i in range(n)]
    else:
        starts = [date((_month_index(d0) + i) // 12, (_month_index(d0) + i) % 12 + 1, 1) for i in range(n)]
    qty: dict[str, np.ndarray] = {}
    stock: dict[str, np.ndarray] = {}
    price: dict[str, list[float]] = {}
    for d, sku, q, so, p in rows:
        if sku not in qty:
            qty[sku] = np.zeros(n)
            stock[sku] = np.zeros(n, dtype=bool)
        i = _source_index(d, freq, d0)
        qty[sku][i] += q
        stock[sku][i] |= so
        if p:
            price.setdefault(sku, []).append(float(p))
    return Sales(freq, starts, qty, stock, {k: float(np.mean(v)) for k, v in price.items()})


def read_items(path: str | Path) -> dict[str, Item]:
    items = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for raw in csv.DictReader(fh):
            r = _norm(raw)
            if not r.get("sku"):
                continue

            def f(key, default, r=r):
                v = r.get(key, "")
                return float(v) if v != "" else default

            on_hand = r.get("on_hand", "")
            items[r["sku"]] = Item(
                sku=r["sku"], name=r.get("name", ""),
                lead_time_mean=f("lead_time_mean", 7.0), lead_time_sd=f("lead_time_sd", 0.0),
                unit_cost=f("unit_cost", 1.0), holding_rate=f("holding_rate", 0.25),
                order_cost=f("order_cost", 20.0), moq=int(f("moq", 1)), case_pack=max(1, int(f("case_pack", 1))),
                on_hand=float(on_hand) if on_hand != "" else None, on_order=f("on_order", 0.0),
            )
    return items


# ---------------------------------------------------------------- stockouts

def handle_stockouts(qty: np.ndarray, flags: np.ndarray, freq: str, mode: str) -> np.ndarray:
    """Return a demand estimate at source granularity. In ``exclude`` mode stockout
    entries become NaN; aggregation then rescales from the uncensored entries."""
    if mode not in STOCKOUT_MODES:
        raise ValueError(f"stockout mode must be one of {STOCKOUT_MODES}")
    y = qty.astype(float).copy()
    if mode == "none" or not flags.any():
        return y
    if mode == "exclude":
        y[flags] = np.nan
        return y
    out = y.copy()
    for i in np.flatnonzero(flags):
        if freq == "D":
            same_day = [j for j in range(i - 7, max(-1, i - 29), -7) if j >= 0 and not flags[j]]
            pool = same_day or [j for j in range(max(0, i - 28), i) if not flags[j]] \
                or [j for j in range(i + 1, min(len(y), i + 29)) if not flags[j]]
        else:
            left = [j for j in range(i - 1, -1, -1) if not flags[j]][:2]
            right = [j for j in range(i + 1, len(y)) if not flags[j]][:2]
            pool = left + right
        if pool:
            out[i] = max(y[i], float(np.mean(y[pool])))
    return out


# ---------------------------------------------------------------- aggregation

def period_start(d: date, freq: str) -> date:
    if freq == "W":
        return d - timedelta(days=d.weekday())
    if freq == "M":
        return d.replace(day=1)
    return d


def target_freq(source: str, requested: str | None) -> str:
    if requested in (None, "", "auto"):
        return "M" if source == "M" else "W"
    if FREQS.index(requested) < FREQS.index(source):
        raise ValueError(f"cannot disaggregate {source} data to {requested}")
    return requested


def _bucket_map(sales: Sales, freq: str) -> tuple[list[date], np.ndarray]:
    """Map each source period to a target period; drop incomplete target periods at the ends."""
    if freq == sales.freq:
        return list(sales.starts), np.arange(len(sales.starts))
    keys = [period_start(d, freq) for d in sales.starts]
    uniq = sorted(set(keys))
    pos = {k: i for i, k in enumerate(uniq)}
    idx = np.array([pos[k] for k in keys])
    counts = np.bincount(idx, minlength=len(uniq))
    if sales.freq == "D":
        full = [7 if freq == "W" else calendar.monthrange(k.year, k.month)[1] for k in uniq]
    else:
        full = [4] * len(uniq)
    keep = [i for i in range(len(uniq)) if counts[i] >= full[i] or 0 < i < len(uniq) - 1]
    remap = {old: new for new, old in enumerate(keep)}
    idx = np.array([remap.get(i, -1) for i in idx])
    return [uniq[i] for i in keep], idx


def _aggregate(values: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    """Sum per target period. NaN entries are excluded and the period total rescaled by
    entries / uncensored entries; a period with no finite entries is NaN."""
    ok = (idx >= 0) & np.isfinite(values)
    sums = np.bincount(idx[ok], weights=values[ok], minlength=n)
    cnt_ok = np.bincount(idx[ok], minlength=n)
    cnt = np.bincount(idx[idx >= 0], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt_ok > 0, sums * cnt / np.maximum(cnt_ok, 1), np.nan)
    return out


def build_series(sales: Sales, freq: str | None = None, stockouts: str = "impute",
                 end: int | None = None) -> dict[str, Series]:
    """Aggregate every SKU to the planning bucket. ``end`` (in target periods) cuts the data
    to the first ``end`` periods, used to hold out the tail for simulation."""
    tf = target_freq(sales.freq, freq)
    starts, idx = _bucket_map(sales, tf)
    n = len(starts)
    out = {}
    for sku in sorted(sales.qty):
        q, so = sales.qty[sku], sales.stockout[sku]
        demand = _aggregate(handle_stockouts(q, so, sales.freq, stockouts), idx, n)
        raw = _aggregate(q.astype(float), idx, n)
        cens = np.bincount(idx[(idx >= 0) & so], minlength=n) > 0
        nz = np.flatnonzero(np.nan_to_num(raw) > 0)
        if nz.size == 0:
            continue
        first = int(nz[0])
        stop = n if end is None else min(end, n)
        if stop - first < 1:
            continue
        sl = slice(first, stop)
        out[sku] = Series(sku, tf, starts[sl], demand[sl], raw[sl], cens[sl])
    return out


def n_periods(sales: Sales, freq: str | None = None) -> int:
    return len(_bucket_map(sales, target_freq(sales.freq, freq))[0])


def daily_demand(sales: Sales, sku: str, freq: str | None, start: int, stop: int) -> np.ndarray:
    """Daily demand over target periods [start, stop), for the inventory simulation.
    Daily input uses imputed demand; weekly or monthly input is spread evenly over days."""
    tf = target_freq(sales.freq, freq)
    starts, idx = _bucket_map(sales, tf)
    q, so = sales.qty[sku], sales.stockout[sku]
    if sales.freq == "D":
        y = handle_stockouts(q, so, "D", "impute")
        sel = (idx >= start) & (idx < stop)
        return np.round(y[sel]).astype(int)
    per = _aggregate(handle_stockouts(q, so, sales.freq, "impute"), idx, len(starts))
    days = []
    for p in range(start, min(stop, len(starts))):
        k = int(round(DAYS_PER_PERIOD[tf])) if tf != "M" else calendar.monthrange(starts[p].year, starts[p].month)[1]
        total = int(round(np.nan_to_num(per[p])))
        base = np.full(k, total // k)
        base[: total - base.sum()] += 1
        days.extend(base.tolist())
    return np.asarray(days, dtype=int)
