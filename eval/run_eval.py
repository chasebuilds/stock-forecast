"""Evaluation on a synthetic portfolio. Run from the repo root:

    python eval/run_eval.py            # about 100 SKUs, writes eval/results.md and results.json

The data is synthetic and the same author wrote the generator and the models, so these
numbers show the pipeline works end to end; they are not evidence about real shops.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stock_forecast.data import build_series, n_periods  # noqa: E402
from stock_forecast.generate import as_sales, generate  # noqa: E402
from stock_forecast.methods import METHODS  # noqa: E402
from stock_forecast.metrics import mase, scaled_pinball  # noqa: E402
from stock_forecast.pipeline import Config, analyze, backtest_table, sim_table, simulate_holdout  # noqa: E402

N_SKUS, SEED, HOLDOUT = 100, 42, 13
CLASSES = ("smooth", "erratic", "intermittent", "lumpy")
METHOD_ORDER = ("naive", "snaive", "ma", "ses", "holt", "holt_damped", "hw_add", "hw_mul", "croston", "sba", "tsb")


def holdout_scores(results, truth_series, end):
    """Out-of-sample MASE on the 13 held-out weeks against true demand."""
    rows = []
    for r in results:
        t = truth_series[r.sku]
        pos = {d: i for i, d in enumerate(t.starts)}
        idx = [pos[d] for d in r.starts if d in pos]
        if not idx:
            continue
        a = t.demand[idx[-1] + 1: idx[-1] + 1 + HOLDOUT]
        if len(a) < HOLDOUT:
            continue
        train = r.history
        row = {"sku": r.sku, "cls": r.sbc, "method": r.method, "short": r.short_history}
        row["selected"] = mase(a, r.forecast[:HOLDOUT], train)
        for name in ("snaive", "naive", "ses"):
            row[name] = mase(a, METHODS[name](train, r.m).forecast(HOLDOUT), train)
        row["spl"] = scaled_pinball(a, {q: v[:HOLDOUT] for q, v in r.quantiles.items()}, train)
        rows.append(row)
    return rows


def summarize_holdout(rows):
    out = {}
    for cls in (*CLASSES, "all"):
        g = [x for x in rows if cls == "all" or x["cls"] == cls]
        if not g:
            continue
        # Ratios need both errors above zero (an all-zero holdout gives MASE 0 for a zero forecast).
        rel = np.array([x["selected"] / x["snaive"] for x in g if x["snaive"] > 0 and x["selected"] > 0])
        out[cls] = {
            "n": len(g),
            "selected": float(np.mean([x["selected"] for x in g])),
            "snaive": float(np.mean([x["snaive"] for x in g])),
            "naive": float(np.mean([x["naive"] for x in g])),
            "ses": float(np.mean([x["ses"] for x in g])),
            "geo_rel_snaive": float(np.exp(np.mean(np.log(rel)))) if rel.size else float("nan"),
            "beats_snaive": int(sum(x["selected"] < x["snaive"] for x in g)),
            "spl": float(np.mean([x["spl"] for x in g])),
        }
    return out


def main() -> None:
    t0 = time.time()
    g = generate(N_SKUS, 1092, seed=SEED)
    sales, items = as_sales(g)
    truth, _ = as_sales(g, truth=True)
    total = n_periods(sales)
    end = total - HOLDOUT
    truth_series = build_series(truth, stockouts="none")

    cfg = Config(stockouts="impute", service=0.95, service_type="fill", policy="sQ")
    results, sims_sq = simulate_holdout(sales, items, cfg, HOLDOUT, truth=truth)
    _, sims_rs = simulate_holdout(sales, items, Config(**{**cfg.__dict__, "policy": "RS"}), HOLDOUT,
                                  truth=truth, results=results)
    _, sims_csl = simulate_holdout(sales, items, Config(**{**cfg.__dict__, "service_type": "csl"}), HOLDOUT,
                                   truth=truth, results=results)
    bt = backtest_table(results)
    hold = summarize_holdout(holdout_scores(results, truth_series, end))

    # Stockout handling: holdout MASE on SKUs that had stockouts in training, per mode.
    stock_skus = {k for k in g.stockout if g.stockout[k][: end * 7].any()}
    modes = {}
    for mode in ("none", "exclude", "impute"):
        res_m = results if mode == "impute" else analyze(sales, items, Config(stockouts=mode), end=end)
        rows = [x for x in holdout_scores(res_m, truth_series, end) if x["sku"] in stock_skus]
        fc_bias, hist_gap = [], []
        for r in res_m:
            if r.sku in stock_skus:
                t = truth_series[r.sku]
                a = t.demand[len(t.demand) - HOLDOUT:]
                fc_bias.append((r.forecast[:HOLDOUT].sum() - a.sum()) / max(a.sum(), 1))
                pos = {d: i for i, d in enumerate(t.starts)}
                true_hist = t.demand[[pos[d] for d in r.starts]]
                hist_gap.append(abs(r.history.sum() - true_hist.sum()) / max(true_hist.sum(), 1))
        modes[mode] = {"n": len(rows), "mase": float(np.mean([x["selected"] for x in rows])),
                       "bias": float(np.mean(fc_bias)), "hist_gap": float(np.mean(hist_gap))}

    out = {
        "skus": len(results), "holdout_weeks": HOLDOUT, "seed": SEED,
        "classes": {c: sum(r.sbc == c for r in results) for c in CLASSES},
        "archetypes": {a: sum(v == a for v in g.archetype.values()) for a in sorted(set(g.archetype.values()))},
        "methods_selected": {m: sum(r.method == m for r in results) for m in METHOD_ORDER if any(r.method == m for r in results)},
        "backtest": bt, "holdout": hold, "stockout_modes": modes,
        "sim": {"sQ_fill": sim_table(sims_sq), "RS_fill": sim_table(sims_rs), "sQ_csl": sim_table(sims_csl)},
        "seconds": round(time.time() - t0, 1),
    }
    here = Path(__file__).resolve().parent
    (here / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (here / "results.md").write_text(render_md(out), encoding="utf-8")
    print(render_md(out))


def f(v, nd=3):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def render_md(o) -> str:
    L = ["# Evaluation results", "",
         f"Synthetic portfolio: {o['skus']} SKUs, three years of daily sales aggregated to weeks, seed {o['seed']}. "
         f"Models are fit on everything before the last {o['holdout_weeks']} weeks; the holdout is scored "
         "against the generator's true demand (sales on stockout days are censored in the training data).",
         "", "**Honesty note.** The data is synthetic and one author wrote both the generator and the models. "
         "The generator's archetypes (Poisson noise, sine seasonality, Bernoulli intermittency) are exactly the "
         "patterns these methods were designed for, so real shop data will be harder. Treat this as a check that "
         "the pipeline is wired correctly, not as a benchmark.", "",
         f"Demand classes found: {', '.join(f'{k} {v}' for k, v in o['classes'].items())}. "
         f"Methods selected: {', '.join(f'{k} {v}' for k, v in o['methods_selected'].items())}.", "",
         "## 1. Holdout accuracy (out of sample, 13 weeks)", "",
         "Mean MASE per SKU (scaled by the in-sample naive error). `geo rel` is the geometric mean of "
         "selected / seasonal naive; below 1 means the selected method beats the seasonal naive baseline.", "",
         "| Class | SKUs | Selected | Seasonal naive | Naive | SES | geo rel vs snaive | Beats snaive | Scaled pinball |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c, v in o["holdout"].items():
        L.append(f"| {c} | {v['n']} | {f(v['selected'])} | {f(v['snaive'])} | {f(v['naive'])} | {f(v['ses'])} | "
                 f"{f(v['geo_rel_snaive'])} | {v['beats_snaive']}/{v['n']} | {f(v['spl'])} |")
    L += ["", "## 2. Rolling-origin backtest MASE by class and method", "",
          "Twelve origins, two weeks apart, four-week horizon, before the holdout. `selected` is scored on the same "
          "windows it was chosen on, so it is optimistic by construction; section 1 is the fair number.", "",
          "| Class | " + " | ".join(METHOD_ORDER) + " | selected |", "|---|" + "---:|" * (len(METHOD_ORDER) + 1)]
    for c in CLASSES:
        if c not in o["backtest"]:
            continue
        m = o["backtest"][c]
        L.append(f"| {c} (n={m['snaive']['n']}) | " + " | ".join(f(m[k]["mase"]) if k in m else "-" for k in METHOD_ORDER)
                 + f" | {f(m['selected']['mase'])} |")
    L += ["", "## 3. Inventory simulation over the holdout", "",
          "Daily simulation, lost sales, normal random lead times, target 95%. Policy parameters come from the "
          "pre-holdout forecast and are not refit during the holdout.", "",
          "| Policy, target | Fill by volume | Mean fill per SKU | SKUs at target | Avg stock at cost | Stockout days |",
          "|---|---:|---:|---:|---:|---:|"]
    names = {"sQ_fill": "(s, Q), fill rate 95%", "RS_fill": "(R, S) weekly, fill rate 95%", "sQ_csl": "(s, Q), cycle service 95%"}
    for k, v in o["sim"].items():
        a = v["overall"]
        L.append(f"| {names[k]} | {f(a['fill_volume'])} | {f(a['fill_mean'])} | {a['met_target']}/{a['skus']} | "
                 f"${a['avg_inv_value']:,.0f} | {a['stockout_days']} |")
    L += ["", "Fill rate by class, (s, Q) with a 95% fill-rate target:", "",
          "| Class | SKUs | Fill by volume | Mean fill | At target |", "|---|---:|---:|---:|---:|"]
    for c, v in o["sim"]["sQ_fill"]["by_class"].items():
        L.append(f"| {c} | {v['skus']} | {f(v['fill_volume'])} | {f(v['fill_mean'])} | {v['met_target']}/{v['skus']} |")
    L += ["", "## 4. Stockout handling", "",
          "SKUs that had stockouts in training. `History gap` is how far the cleaned training history is from "
          "the true demand in total; `bias` is (sum of forecast - sum of true demand) / true demand over the holdout.", "",
          "| Mode | SKUs | History gap | Holdout MASE | Holdout bias |", "|---|---:|---:|---:|---:|"]
    for k, v in o["stockout_modes"].items():
        L.append(f"| {k} | {v['n']} | {f(v['hist_gap'])} | {f(v['mase'])} | {f(v['bias'])} |")
    L += ["", "Imputing or excluding stockout days removes most of the downward bias in the history. The effect on "
          "the 13-week forecast is small here because the generated stockout episodes are short (3 to 10 days) and "
          "spread over three years, so few of them sit in the recent data the smoothing methods weight most. "
          "Differences in holdout MASE between modes are within the noise of per-SKU method selection."]
    L += ["", f"Runtime: {o['seconds']} s on one desktop core.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
