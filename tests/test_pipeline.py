import json

import numpy as np

from stock_forecast.backtest import BacktestConfig, backtest, detect_season, empirical_quantiles
from stock_forecast.cli import main
from stock_forecast.data import read_items, read_sales
from stock_forecast.generate import generate, write_csvs
from stock_forecast.pipeline import Config, analyze, plan, sim_table, simulate_holdout


def test_detect_season():
    t = np.arange(156)
    rng = np.random.default_rng(0)
    assert detect_season(100 + 30 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 5, 156), 52)
    assert not detect_season(100 + rng.normal(0, 5, 156), 52)
    assert not detect_season(np.ones(60), 52)  # too short


def test_backtest_picks_croston_family_for_intermittent():
    rng = np.random.default_rng(2)
    y = ((rng.random(120) < 0.25) * rng.integers(1, 4, 120)).astype(float)
    res = backtest(y, y, 52, ("naive", "croston", "sba", "tsb"), BacktestConfig())
    assert res.best in ("croston", "sba", "tsb")
    assert len(res.origins) == 6 and res.scores["naive"].errors.shape == (6, 4)


def test_empirical_quantiles_widen_with_horizon():
    errors = np.random.default_rng(0).normal(0, 3, (6, 4))
    q = empirical_quantiles(errors, np.full(8, 50.0), (0.05, 0.95))
    width = q[0.95] - q[0.05]
    assert np.all(np.diff(width) > 0)


def test_generator_deterministic_and_covers_classes():
    a, b = generate(18, 364, seed=11), generate(18, 364, seed=11)
    assert all(np.array_equal(a.sales[k], b.sales[k]) for k in a.sales)
    assert a.items == b.items
    assert set(a.archetype.values()) == {"smooth", "trend", "weekly", "annual", "promo", "erratic",
                                         "intermittent", "lumpy", "new"}
    for k in a.sales:  # observed sales never exceed true demand; stockout days sell zero
        assert np.all(a.sales[k] <= a.truth[k]) and np.all(a.sales[k][a.stockout[k]] == 0)


def test_pipeline_end_to_end_deterministic(tmp_path):
    g = generate(12, 728, seed=5)
    s, i = write_csvs(g, tmp_path / "d")
    sales, items = read_sales(s), read_items(i)
    cfg = Config(n_origins=3)
    r1 = plan(analyze(sales, items, cfg), items, cfg)
    r2 = plan(analyze(sales, items, cfg), items, cfg)
    assert r1 == r2 and len(r1) == 12
    for row in r1:
        assert row["lot_size"] >= 1 and row["order_qty"] % 1 == 0
        assert row["order_qty"] == 0 or row["order_value"] > 0
    _, sims = simulate_holdout(sales, items, cfg, holdout=8)
    summary = sim_table(sims)
    assert 0 < summary["overall"]["fill_volume"] <= 1
    for x in sims:
        r = x.result
        assert r.start + r.receipts - r.sold == r.end
        assert r.days == 56


def test_cli_commands(tmp_path, capsys):
    d = tmp_path / "data"
    assert main(["generate", "--out", str(d), "--skus", "9", "--days", "728", "--seed", "4"]) == 0
    args = ["--sales", str(d / "sales.csv"), "--items", str(d / "items.csv")]
    for cmd in ("classify", "backtest"):
        assert main([cmd, *args]) == 0
    assert main(["forecast", *args, "--out", str(tmp_path / "f.csv"), "--horizon", "5"]) == 0
    assert main(["plan", *args, "--out", str(tmp_path / "p.csv"), "--json", str(tmp_path / "p.json"),
                 "--policy", "RS", "--service-type", "csl"]) == 0
    plan_json = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert len(plan_json["rows"]) == 9 and "order_up_to" in plan_json["rows"][0]
    assert main(["simulate", *args, "--holdout", "8", "--out", str(tmp_path / "s.json")]) == 0
    out = tmp_path / "r" / "report.html"
    assert main(["report", *args, "--holdout", "8", "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert "<svg" in page and "backdrop-filter" in page and "<script src" not in page
    assert chr(0x2014) not in page  # no em dashes in the report
    assert "wrote" in capsys.readouterr().out
