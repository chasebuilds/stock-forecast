"""Forecast accuracy metrics. All scaled metrics divide by the in-sample mean absolute
(or squared) one-step naive change, as in the M5 competition, so they compare across SKUs.
NaN actuals (excluded stockout periods) are ignored."""

from __future__ import annotations

import numpy as np

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def naive_scale(train, m: int = 1, squared: bool = False) -> float:
    t = np.asarray(train, dtype=float)
    if t.size <= m:
        return float("nan")
    d = t[m:] - t[:-m]
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    s = float(np.mean(d ** 2)) if squared else float(np.mean(np.abs(d)))
    if s == 0:
        # A constant history: fall back to the mean level so the ratio stays finite.
        level = float(np.nanmean(np.abs(t)))
        s = (level ** 2 if squared else level) or 1.0
    return s


def mase(actual, forecast, train, m: int = 1) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    ok = np.isfinite(a)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(a[ok] - f[ok])) / naive_scale(train, m))


def rmsse(actual, forecast, train, m: int = 1) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    ok = np.isfinite(a)
    if not ok.any():
        return float("nan")
    return float(np.sqrt(np.mean((a[ok] - f[ok]) ** 2) / naive_scale(train, m, squared=True)))


def scaled_bias(actual, forecast, train, m: int = 1) -> float:
    """Mean of (forecast - actual), scaled. Positive means over-forecasting."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    ok = np.isfinite(a)
    if not ok.any():
        return float("nan")
    return float(np.mean(f[ok] - a[ok]) / naive_scale(train, m))


def pinball(actual, qforecast, q: float) -> float:
    a, f = np.asarray(actual, float), np.asarray(qforecast, float)
    ok = np.isfinite(a)
    d = a[ok] - f[ok]
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def scaled_pinball(actual, qforecasts: dict[float, np.ndarray], train, m: int = 1) -> float:
    """Mean pinball loss over the given quantiles divided by the naive scale."""
    scale = naive_scale(train, m)
    return float(np.mean([pinball(actual, qf, q) for q, qf in qforecasts.items()]) / scale)
