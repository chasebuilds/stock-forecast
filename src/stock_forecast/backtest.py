"""Seasonality detection, rolling-origin backtest, model selection and prediction intervals."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .methods import METHODS
from .metrics import QUANTILES, mase, rmsse, scaled_bias, scaled_pinball

SMOOTH_METHODS = ("naive", "snaive", "ma", "ses", "holt", "holt_damped")
SEASONAL_METHODS = ("hw_add", "hw_mul")
INTERMITTENT_METHODS = ("naive", "snaive", "ma", "ses", "croston", "sba", "tsb")


def acf(y, max_lag: int) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = y - y.mean()
    denom = float(x @ x)
    if denom == 0:
        return np.zeros(max_lag + 1)
    return np.array([1.0] + [float(x[k:] @ x[:-k]) / denom for k in range(1, max_lag + 1)])


def detect_season(y, m: int, min_acf: float = 0.3) -> bool:
    """Seasonal at period m if there are two full seasons and the autocorrelation of the
    linearly detrended series at lag m clears both 0.3 and the 95% white-noise bound."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if m < 2 or n < 2 * m + 2:
        return False
    t = np.arange(n)
    slope, intercept = np.polyfit(t, y, 1)
    r = acf(y - (slope * t + intercept), m)
    return bool(r[m] > max(min_acf, 1.96 / np.sqrt(n)))


def candidates(sbc: str, seasonal: bool) -> tuple[str, ...]:
    if sbc in ("intermittent", "lumpy"):
        return INTERMITTENT_METHODS
    return SMOOTH_METHODS + (SEASONAL_METHODS if seasonal else ())


@dataclass
class BacktestConfig:
    h: int = 4
    n_origins: int = 6
    step: int = 2
    n_boot: int = 300
    seed: int = 0
    quantiles: tuple[float, ...] = QUANTILES


@dataclass
class MethodScore:
    method: str
    mase: float
    rmsse: float
    bias: float
    spl: float
    errors: np.ndarray  # origins x h, actual - forecast


@dataclass
class BacktestResult:
    origins: list[int]
    scores: dict[str, MethodScore] = field(default_factory=dict)
    best: str = "ses"


def empirical_quantiles(errors: np.ndarray, f: np.ndarray, quantiles) -> dict[float, np.ndarray]:
    """Quantile forecasts from backtest errors. Errors at step k are divided by sqrt(k) and
    pooled, then the pooled quantile is scaled back by sqrt(k)."""
    h = len(f)
    errors = np.asarray(errors, dtype=float).reshape(-1, errors.shape[-1] if errors.ndim > 1 else 1)
    k = np.sqrt(np.arange(1, errors.shape[1] + 1))
    pool = (errors / k).ravel()
    pool = pool[np.isfinite(pool)]
    steps = np.sqrt(np.arange(1, h + 1))
    if pool.size < 2:
        return {q: np.asarray(f, float).copy() for q in quantiles}
    return {q: np.maximum(f + steps * np.quantile(pool, q), 0.0) for q in quantiles}


def error_sigma(errors: np.ndarray) -> float:
    """Per-period forecast error standard deviation (RMSE of sqrt(k)-scaled errors)."""
    errors = np.asarray(errors, dtype=float)
    k = np.sqrt(np.arange(1, errors.shape[-1] + 1))
    pool = (errors / k).ravel()
    pool = pool[np.isfinite(pool)]
    return float(np.sqrt(np.mean(pool ** 2))) if pool.size else float("nan")


def bootstrap_quantiles(history, f: np.ndarray, quantiles, n_boot: int, rng: np.random.Generator,
                        window: int = 52) -> dict[float, np.ndarray]:
    """Bootstrap for intermittent demand: resample periods from recent history and rescale
    each step so the path mean matches the point forecast, then take quantiles per step."""
    hist = np.asarray(history, dtype=float)[-window:]
    hist = hist[np.isfinite(hist)]
    h = len(f)
    if hist.size == 0 or hist.mean() <= 0:
        return {q: np.zeros(h) for q in quantiles}
    paths = rng.choice(hist, size=(n_boot, h), replace=True) * (np.asarray(f) / hist.mean())
    return {q: np.quantile(paths, q, axis=0) for q in quantiles}


def backtest(y_filled: np.ndarray, y_actual: np.ndarray, m: int, methods, cfg: BacktestConfig,
             interval: str = "empirical") -> BacktestResult:
    """Rolling-origin evaluation. Each origin fits on everything before it and forecasts h
    periods. Scores are averaged over origins. Pinball loss uses leave-one-origin-out
    intervals (empirical) or the bootstrap (intermittent), so no origin sees its own errors."""
    T = len(y_filled)
    min_train = max(2 * cfg.h, 8)
    origins = [T - cfg.h - i * cfg.step for i in reversed(range(cfg.n_origins))]
    origins = [o for o in origins if o >= min_train]
    res = BacktestResult(origins)
    if not origins:
        return res
    rng = np.random.default_rng(cfg.seed)
    for name in methods:
        errs = np.full((len(origins), cfg.h), np.nan)
        fc = []
        for i, o in enumerate(origins):
            f = METHODS[name](y_filled[:o], m).forecast(cfg.h)
            errs[i] = y_actual[o:o + cfg.h] - f
            fc.append(f)
        ms, rs, bs, ps = [], [], [], []
        for i, o in enumerate(origins):
            train, actual, f = y_filled[:o], y_actual[o:o + cfg.h], fc[i]
            ms.append(mase(actual, f, train))
            rs.append(rmsse(actual, f, train))
            bs.append(scaled_bias(actual, f, train))
            if interval == "bootstrap":
                qf = bootstrap_quantiles(train, f, cfg.quantiles, cfg.n_boot, rng)
            else:
                others = np.delete(errs, i, axis=0)
                qf = empirical_quantiles(others, f, cfg.quantiles)
            ps.append(scaled_pinball(actual, qf, train))
        res.scores[name] = MethodScore(name, float(np.nanmean(ms)), float(np.nanmean(rs)),
                                       float(np.nanmean(bs)), float(np.nanmean(ps)), errs)
    ranked = [s for s in res.scores.values() if np.isfinite(s.mase)]
    if ranked:
        res.best = min(ranked, key=lambda s: s.mase).method
    return res
