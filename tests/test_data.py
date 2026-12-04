from datetime import date, timedelta

import numpy as np
import pytest

from stock_forecast.data import (
    Sales,
    build_series,
    detect_granularity,
    handle_stockouts,
    read_items,
    read_sales,
    target_freq,
)


def _days(start, n, step=1):
    return [start + timedelta(days=i * step) for i in range(n)]


def test_detect_granularity():
    assert detect_granularity(_days(date(2024, 1, 1), 30)) == "D"
    assert detect_granularity(_days(date(2024, 1, 1), 20, 7)) == "W"
    assert detect_granularity([date(2024, m, 1) for m in range(1, 13)]) == "M"
    assert detect_granularity([date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31)]) == "M"
    # sparse daily sales (gaps of several days, mixed weekdays) are still daily
    assert detect_granularity([date(2024, 1, 1), date(2024, 1, 3), date(2024, 1, 10), date(2024, 1, 11)]) == "D"


def _write(path, header, rows):
    path.write_text(header + "\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n", encoding="utf-8")
    return path


def test_read_daily_csv_and_aggregate_weekly(tmp_path):
    start = date(2024, 1, 3)  # a Wednesday: the first partial week is dropped
    rows = [(d.isoformat(), "A-1", 2, 5.0, 0) for d in _days(start, 40)]
    p = _write(tmp_path / "s.csv", "Date,SKU,Qty,Price,Stockout", rows)
    sales = read_sales(p)
    assert sales.freq == "D" and len(sales.starts) == 40
    s = build_series(sales)["A-1"]
    assert s.freq == "W"
    assert s.starts[0] == date(2024, 1, 8) and s.starts[0].weekday() == 0
    assert np.all(s.demand == 14)  # complete weeks only
    assert sales.price["A-1"] == 5.0


def test_read_weekly_and_monthly(tmp_path):
    rows = [(d.isoformat(), "B", i % 3) for i, d in enumerate(_days(date(2024, 1, 7), 10, 7))]
    sales = read_sales(_write(tmp_path / "w.csv", "date,sku,qty", rows))
    assert sales.freq == "W" and target_freq("W", None) == "W"
    rows = [(f"2023-{m:02d}", "C", m) for m in range(1, 13)]
    sales = read_sales(_write(tmp_path / "m.csv", "date,sku,quantity", rows))
    assert sales.freq == "M"
    s = build_series(sales)["C"]
    assert s.demand.tolist() == list(range(1, 13))
    with pytest.raises(ValueError):
        target_freq("M", "W")


def test_read_items(tmp_path):
    p = _write(tmp_path / "i.csv", "sku,name,lead_time_mean,lead_time_sd,unit_cost,moq,case_pack,on_hand",
               [("X", "Fictional Widget", 10, 2, 3.5, 12, 6, ""), ("Y", "Other", "", "", "", "", "", 4)])
    items = read_items(p)
    assert items["X"].case_pack == 6 and items["X"].on_hand is None
    assert items["Y"].lead_time_mean == 7.0 and items["Y"].on_hand == 4.0


def _stockout_sales():
    start = date(2024, 1, 1)  # Monday
    n = 35
    qty = np.full(n, 10.0)
    flags = np.zeros(n, dtype=bool)
    flags[30:32] = True  # two stockout days in week 5
    qty[flags] = 0
    return Sales("D", _days(start, n), {"S": qty}, {"S": flags})


def test_stockout_modes():
    sales = _stockout_sales()
    assert build_series(sales, stockouts="none")["S"].demand[-1] == 50
    assert build_series(sales, stockouts="impute")["S"].demand[-1] == 70
    exc = build_series(sales, stockouts="exclude")["S"]
    assert exc.demand[-1] == pytest.approx(70)  # rate from 5 uncensored days scaled to 7
    assert exc.censored.tolist() == [False] * 4 + [True]


def test_exclude_fully_censored_period_is_missing():
    q = np.array([5.0, 6.0, 0.0, 7.0])
    f = np.array([False, False, True, False])
    sales = Sales("W", _days(date(2024, 1, 1), 4, 7), {"S": q}, {"S": f})
    s = build_series(sales, stockouts="exclude")["S"]
    assert np.isnan(s.demand[2])
    assert s.filled().tolist() == [5, 6, 6, 7]
    assert handle_stockouts(q, f, "W", "impute")[2] == pytest.approx((5 + 6 + 7) / 3)
