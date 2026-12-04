"""Command line: generate, classify, forecast, backtest, plan, simulate, report."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date, timedelta
from pathlib import Path

from .data import DAYS_PER_PERIOD, read_items, read_sales
from .generate import generate, write_csvs
from .pipeline import Config, analyze, backtest_table, plan, sim_table, simulate_holdout
from .report import build_data, write_report


def _write_csv(path: str, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        if not rows:
            return
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _print_table(rows: list[dict], cols: list[str], limit: int = 40) -> None:
    if not rows:
        print("(no rows)")
        return
    width = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows[:limit])) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for r in rows[:limit]:
        print("  ".join(str(r.get(c, "")).ljust(width[c]) for c in cols))
    if len(rows) > limit:
        print(f"... {len(rows) - limit} more rows")


def _cfg(a) -> Config:
    return Config(freq=a.freq, stockouts=a.stockouts, service=a.service, service_type=a.service_type,
                  policy=a.policy, review_days=a.review_days, horizon=getattr(a, "horizon", None), seed=a.seed)


def _load(a):
    sales = read_sales(a.sales)
    items = read_items(a.items) if a.items and Path(a.items).exists() else {}
    return sales, items


def cmd_generate(a) -> None:
    g = generate(a.skus, a.days, a.seed)
    s, i = write_csvs(g, a.out)
    print(f"wrote {s} and {i} ({a.skus} SKUs, {a.days} days)")


def cmd_classify(a) -> None:
    sales, items = _load(a)
    res = analyze(sales, items, _cfg(a))
    rows = [{"sku": r.sku, "name": r.name, "class": r.sbc, "adi": round(r.adi, 3), "cv2": round(r.cv2, 3),
             "seasonal": r.seasonal, "abc": r.abc, "xyz": r.xyz, "periods": len(r.history)} for r in res]
    if a.out:
        _write_csv(a.out, rows)
    _print_table(rows, ["sku", "class", "adi", "cv2", "seasonal", "abc", "xyz", "periods"])


def cmd_forecast(a) -> None:
    sales, items = _load(a)
    res = analyze(sales, items, _cfg(a))
    rows = []
    for r in res:
        last = r.starts[-1]
        for k, v in enumerate(r.forecast, start=1):
            step = DAYS_PER_PERIOD[r.freq] * k
            when = last + timedelta(days=round(step)) if r.freq != "M" else \
                date(last.year + (last.month - 1 + k) // 12, (last.month - 1 + k) % 12 + 1, 1)
            rows.append({"sku": r.sku, "period_start": when.isoformat(), "step": k, "method": r.method,
                         "forecast": round(float(v), 3), "lo90": round(float(r.quantiles[0.05][k - 1]), 3),
                         "hi90": round(float(r.quantiles[0.95][k - 1]), 3)})
    if a.out:
        _write_csv(a.out, rows)
        print(f"wrote {len(rows)} rows to {a.out}")
    _print_table([x for x in rows if x["step"] == 1], ["sku", "period_start", "method", "forecast", "lo90", "hi90"])


def cmd_backtest(a) -> None:
    sales, items = _load(a)
    res = analyze(sales, items, _cfg(a))
    rows = []
    for r in res:
        if r.backtest is None:
            continue
        for name, sc in r.backtest.scores.items():
            rows.append({"sku": r.sku, "class": r.sbc, "method": name, "mase": round(sc.mase, 4),
                         "rmsse": round(sc.rmsse, 4), "bias": round(sc.bias, 4), "spl": round(sc.spl, 4),
                         "selected": name == r.method})
    if a.out:
        _write_csv(a.out, rows)
    table = backtest_table(res)
    out = [{"class": c, "method": m, "skus": v["n"], "mase": round(v["mase"], 3), "rmsse": round(v["rmsse"], 3),
            "bias": round(v["bias"], 3), "spl": round(v["spl"], 3)} for c, ms in table.items() for m, v in ms.items()]
    _print_table(out, ["class", "method", "skus", "mase", "rmsse", "bias", "spl"], limit=200)


def cmd_plan(a) -> None:
    sales, items = _load(a)
    cfg = _cfg(a)
    rows = plan(analyze(sales, items, cfg), items, cfg)
    if a.out:
        _write_csv(a.out, rows)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"config": cfg.__dict__, "rows": rows}, indent=2), encoding="utf-8")
    level = "reorder_point" if cfg.policy == "sQ" else "order_up_to"
    _print_table([r for r in rows if r["order_qty"] > 0] or rows,
                 ["sku", "class", "method", "forecast_next", "safety_stock", level, "lot_size", "on_hand", "order_qty"])


def cmd_simulate(a) -> None:
    sales, items = _load(a)
    cfg = _cfg(a)
    _, sims = simulate_holdout(sales, items, cfg, a.holdout)
    summary = sim_table(sims)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = [{"class": k, "skus": v["skus"], "fill_volume": f"{v['fill_volume']:.3f}", "fill_mean": f"{v['fill_mean']:.3f}",
             "met_target": v["met_target"], "stockout_days": v["stockout_days"]} for k, v in summary["by_class"].items()]
    o = summary["overall"]
    rows.append({"class": "ALL", "skus": o["skus"], "fill_volume": f"{o['fill_volume']:.3f}",
                 "fill_mean": f"{o['fill_mean']:.3f}", "met_target": o["met_target"], "stockout_days": o["stockout_days"]})
    print(f"policy {cfg.policy}, target {cfg.service_type} {cfg.service}")
    _print_table(rows, ["class", "skus", "fill_volume", "fill_mean", "met_target", "stockout_days"])


def cmd_report(a) -> None:
    sales, items = _load(a)
    cfg = _cfg(a)
    results = analyze(sales, items, cfg)
    rows = plan(results, items, cfg)
    _, sims = simulate_holdout(sales, items, cfg, a.holdout)
    meta = {
        "title": a.title,
        "subtitle": "Demand classified, methods chosen by rolling-origin backtest, safety stock set for the "
                    "service target, and the policy checked in a daily simulation over a held-out period.",
        "date": sales.starts[-1].isoformat(),
        "chip": f"{len(results)} SKUs, {sales.starts[0].isoformat()} to {sales.starts[-1].isoformat()}",
        "source": f"{Path(a.sales).name}: {len(results)} SKUs, {sales.freq} input, stockouts {cfg.stockouts}",
        "sim_note": "Models refit on data before the holdout, then a day-by-day simulation of the policy against "
                    "the demand that followed (stockout days imputed). Lost sales, random lead times.",
    }
    data = build_data(results, rows, sims, sim_table(sims), backtest_table(results), cfg, meta)
    print(f"wrote {write_report(a.out, data)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stock-forecast",
                                description="Inventory demand forecasting and reorder planning (inventory, not equities).")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, items=True):
        sp.add_argument("--sales", default="data/sales.csv", help="sales history CSV (date, sku, qty[, price, stockout])")
        if items:
            sp.add_argument("--items", default="data/items.csv", help="items CSV (lead times, costs, MOQ, case pack)")
        sp.add_argument("--freq", default="auto", choices=["auto", "D", "W", "M"], help="planning bucket")
        sp.add_argument("--stockouts", default="impute", choices=["impute", "exclude", "none"])
        sp.add_argument("--service", type=float, default=0.95)
        sp.add_argument("--service-type", default="fill", choices=["fill", "csl"])
        sp.add_argument("--policy", default="sQ", choices=["sQ", "RS"])
        sp.add_argument("--review-days", type=int, default=7)
        sp.add_argument("--seed", type=int, default=0)

    g = sub.add_parser("generate", help="write synthetic sales.csv and items.csv")
    g.add_argument("--out", default="data")
    g.add_argument("--skus", type=int, default=60)
    g.add_argument("--days", type=int, default=1092)
    g.add_argument("--seed", type=int, default=7)
    g.set_defaults(fn=cmd_generate)

    for name, fn, helptext in [("classify", cmd_classify, "Syntetos-Boylan and ABC-XYZ classes"),
                               ("forecast", cmd_forecast, "forecast every SKU with intervals"),
                               ("backtest", cmd_backtest, "rolling-origin backtest by class and method"),
                               ("plan", cmd_plan, "reorder table: what to order this week"),
                               ("simulate", cmd_simulate, "daily inventory sim over a holdout"),
                               ("report", cmd_report, "self-contained HTML report")]:
        sp = sub.add_parser(name, help=helptext)
        common(sp)
        sp.set_defaults(fn=fn)
        if name in ("classify", "forecast", "backtest", "plan"):
            sp.add_argument("--out", default=None, help="CSV output path")
        if name == "forecast":
            sp.add_argument("--horizon", type=int, default=None)
        if name == "plan":
            sp.add_argument("--json", default=None, help="JSON output path")
        if name in ("simulate", "report"):
            sp.add_argument("--holdout", type=int, default=None, help="periods held out for the sim")
        if name == "simulate":
            sp.add_argument("--out", default=None, help="JSON summary path")
        if name == "report":
            sp.add_argument("--out", default="out/report.html")
            sp.add_argument("--title", default="Reorder plan")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if getattr(a, "freq", None) == "auto":
        a.freq = None
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
