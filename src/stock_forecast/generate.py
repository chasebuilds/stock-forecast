"""Synthetic sales and item data for a small shop, cafe and parts counter.

Every name, brand and number is made up. Each SKU follows one archetype so the portfolio
covers every demand class: smooth, trend, weekly and annual seasonality, promotions,
erratic bulk orders, intermittent and lumpy demand, and new products with short history.
Stockout episodes zero out sales (the flag is set) while the true demand is kept for
evaluation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ARCHETYPES = {  # share of the portfolio
    "smooth": 0.14, "trend": 0.10, "weekly": 0.10, "annual": 0.16, "promo": 0.10,
    "erratic": 0.10, "intermittent": 0.12, "lumpy": 0.10, "new": 0.08,
}
BRANDS = ["Marrowby", "Quillstone", "Ambergate", "Thistlecombe", "Oakhaven", "Bramblewick",
          "Copperfen", "Wrenfield", "Hollowmere", "Saltmarsh", "Fernhollow", "Ivybridge Works"]
PRODUCTS = {
    "CAF": ["Oat Milk 1L", "House Espresso Beans 1kg", "Chai Syrup 750ml", "Paper Cups 12oz",
            "Cocoa Powder 500g", "Lemon Shortbread", "Loose Leaf Earl Grey", "Cup Lids 12oz",
            "Vanilla Syrup 750ml", "Almond Croissant (frozen)"],
    "RTL": ["Beeswax Candle", "Linen Tea Towel", "Stoneware Mug", "Notebook A5",
            "Wool Socks", "Gift Wrap Roll", "Pressed Flower Card", "Cotton Tote",
            "Holiday Ornament", "Sun Hat"],
    "PRT": ["Hex Bolt M8 (box 50)", "Brake Pad Set", "Oil Filter", "Wiper Blade 22in",
            "Spark Plug", "Hose Clamp (bag 10)", "Fuse Assortment", "Coolant 1gal",
            "Snow Brush", "Drive Belt"],
}


@dataclass
class Generated:
    start: date
    days: int
    truth: dict[str, np.ndarray]  # true daily demand
    sales: dict[str, np.ndarray]  # observed daily sales
    stockout: dict[str, np.ndarray]
    items: list[dict]
    archetype: dict[str, str]


def _archetype_list(n: int) -> list[str]:
    names = list(ARCHETYPES)
    counts = {k: int(np.floor(v * n)) for k, v in ARCHETYPES.items()}
    i = 0
    while sum(counts.values()) < n:
        counts[names[i % len(names)]] += 1
        i += 1
    return [k for k in names for _ in range(counts[k])]


def _daily_demand(kind: str, days: int, t0: date, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(days)
    dow = np.array([(t0 + timedelta(days=int(i))).weekday() for i in range(7)])
    level = float(np.exp(rng.uniform(np.log(2.0), np.log(25.0))))
    week = np.ones(7)
    week[dow >= 5] = 1.08
    lam = np.full(days, level)
    if kind == "weekly":
        prof = rng.uniform(0.6, 1.0, 7)
        prof[dow >= 5] *= rng.uniform(1.6, 2.2)
        week = prof / prof.mean()
    lam = lam * week[t % 7]
    if kind in ("annual", "weekly", "promo") or (kind == "smooth" and rng.random() < 0.3):
        amp = rng.uniform(0.35, 0.65) if kind == "annual" else rng.uniform(0.05, 0.2)
        lam = lam * (1 + amp * np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 2 * np.pi)))
    if kind == "trend":
        g = rng.choice([-1, 1], p=[0.3, 0.7]) * rng.uniform(0.15, 0.5)
        lam = lam * np.maximum(0.2, 1 + g * t / 365.25)
    if kind == "promo":
        for wk in rng.choice(days // 7, size=rng.integers(4, 8), replace=False):
            lam[wk * 7: wk * 7 + 7] *= rng.uniform(2.0, 3.0)
    if kind == "erratic":
        base = rng.poisson(lam * 0.6)
        bulk = (rng.random(days) < rng.uniform(0.04, 0.08)) * \
            np.round(rng.lognormal(np.log(level * 6), 0.7, days)).astype(int)
        return base + bulk
    if kind == "intermittent":
        p = rng.uniform(0.02, 0.06)
        return (rng.random(days) < p) * (1 + rng.poisson(0.6, days))
    if kind == "lumpy":
        p = rng.uniform(0.012, 0.04)
        return (rng.random(days) < p) * np.maximum(1, np.round(rng.lognormal(np.log(8), 1.0, days))).astype(int)
    if kind == "new":
        lam = lam * np.maximum(0.2, 1 + rng.uniform(0.0, 0.6) * t / 365.25)
        y = rng.poisson(lam)
        y[: days - int(rng.integers(18, 34)) * 7] = 0
        return y
    return rng.poisson(lam)


def generate(n_skus: int = 60, days: int = 1092, seed: int = 7, start: date = date(2023, 1, 2),
             stockout_share: float = 0.35) -> Generated:
    """``start`` is a Monday and ``days`` a multiple of 7, so weekly buckets are complete."""
    rng = np.random.default_rng(seed)
    kinds = _archetype_list(n_skus)
    rng.shuffle(kinds)
    truth, sales, stock, items, arch = {}, {}, {}, [], {}
    for i, kind in enumerate(kinds):
        prefix = ("CAF", "RTL", "PRT")[i % 3]
        sku = f"{prefix}-{i + 1:03d}"
        name = f"{BRANDS[(i * 7) % len(BRANDS)]} {PRODUCTS[prefix][(i // 3) % len(PRODUCTS[prefix])]}"
        y = _daily_demand(kind, days, start, rng).astype(int)
        s = y.copy()
        flag = np.zeros(days, dtype=bool)
        if kind not in ("intermittent", "lumpy") and rng.random() < stockout_share:
            active = np.flatnonzero(y > 0)
            for _ in range(int(rng.integers(1, 5))):
                if active.size < 30:
                    break
                d0 = int(rng.choice(active[: max(1, active.size - 20)]))
                flag[d0: d0 + int(rng.integers(3, 11))] = True
            s[flag] = 0
        truth[sku], sales[sku], stock[sku], arch[sku] = y, s, flag, kind
        unit_cost = round(float(np.exp(rng.uniform(np.log(1.5), np.log(60.0)))), 2)
        daily = max(y[-182:].mean(), 0.05)
        lt = float(rng.choice([3, 5, 7, 10, 14, 21]))
        case = int(rng.choice([1, 6, 12, 24])) if unit_cost < 20 else int(rng.choice([1, 2, 4]))
        items.append({
            "sku": sku, "name": name, "lead_time_mean": lt,
            "lead_time_sd": round(lt * float(rng.uniform(0.0, 0.3)), 1),
            "unit_cost": unit_cost, "holding_rate": 0.25,
            "order_cost": float(rng.choice([15, 20, 25, 35])),
            "moq": case * int(rng.choice([1, 1, 2])), "case_pack": case,
            "on_hand": int(rng.poisson(daily * rng.uniform(4, 25))), "on_order": 0,
            "price": round(unit_cost * float(rng.uniform(1.4, 2.2)), 2),
        })
    return Generated(start, days, truth, sales, stock, items, arch)


def write_csvs(g: Generated, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sales_path, items_path = out / "sales.csv", out / "items.csv"
    price = {it["sku"]: it["price"] for it in g.items}
    with open(sales_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "sku", "qty", "price", "stockout"])
        for d in range(g.days):
            day = (g.start + timedelta(days=d)).isoformat()
            for sku in g.sales:
                q, so = int(g.sales[sku][d]), bool(g.stockout[sku][d])
                if q > 0 or so or d in (0, g.days - 1):
                    w.writerow([day, sku, q, price[sku], int(so)])
    with open(items_path, "w", newline="", encoding="utf-8") as fh:
        cols = ["sku", "name", "lead_time_mean", "lead_time_sd", "unit_cost", "holding_rate",
                "order_cost", "moq", "case_pack", "on_hand", "on_order"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(g.items)
    return sales_path, items_path


def as_sales(g: Generated, truth: bool = False):
    """The generated data as a :class:`Sales` object (observed sales, or true demand with no
    stockouts), without a round trip through CSV."""
    from .data import Item, Sales

    starts = [g.start + timedelta(days=d) for d in range(g.days)]
    src = g.truth if truth else g.sales
    qty = {k: v.astype(float) for k, v in src.items()}
    flags = {k: (np.zeros(g.days, dtype=bool) if truth else g.stockout[k].copy()) for k in src}
    items = {it["sku"]: Item(**{k: v for k, v in it.items() if k in Item.__dataclass_fields__}) for it in g.items}
    return Sales("D", starts, qty, flags, {it["sku"]: it["price"] for it in g.items}), items
