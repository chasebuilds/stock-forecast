"""Forecast methods, written on numpy and plain Python loops (no statsmodels).

Every ``fit_*`` function takes a 1-D demand history and returns a :class:`Fit` that can
forecast any horizon. ``fitted`` holds the in-sample one-step-ahead forecasts (NaN where a
method has no forecast yet), which the parameter optimizers use.

Equations follow the standard textbook forms (Hyndman and Athanasopoulos, "Forecasting:
Principles and Practice", chapters on exponential smoothing; Croston 1972; Syntetos and
Boylan 2005; Teunter, Syntetos and Babai 2011 for TSB).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .optimize import golden_section, nelder_mead


@dataclass
class Fit:
    name: str
    params: dict
    fitted: np.ndarray
    _forecast: Callable[[int], np.ndarray] = field(repr=False)

    def forecast(self, h: int) -> np.ndarray:
        return np.maximum(np.asarray(self._forecast(h), dtype=float), 0.0)

    def residuals(self, y: np.ndarray) -> np.ndarray:
        r = np.asarray(y, dtype=float) - self.fitted
        return r[np.isfinite(r)]


def _sse(y: np.ndarray, fitted: list[float], skip: int = 1) -> float:
    e = np.asarray(y[skip:], dtype=float) - np.asarray(fitted[skip:], dtype=float)
    e = e[np.isfinite(e)]
    return float(e @ e) if e.size else 1e300


# ---------------------------------------------------------------- baselines

def fit_naive(y: np.ndarray, m: int | None = None) -> Fit:
    y = np.asarray(y, dtype=float)
    fitted = np.r_[np.nan, y[:-1]]
    last = y[-1]
    return Fit("naive", {}, fitted, lambda h: np.full(h, last))


def fit_snaive(y: np.ndarray, m: int | None = None) -> Fit:
    """Seasonal naive: repeat the last full season. Falls back to naive when n < m."""
    y = np.asarray(y, dtype=float)
    if not m or m < 2 or len(y) < m:
        f = fit_naive(y)
        f.name = "snaive"
        return f
    fitted = np.r_[np.full(m, np.nan), y[:-m]]
    last = y[-m:].copy()
    return Fit("snaive", {"m": m}, fitted, lambda h: np.array([last[i % m] for i in range(h)]))


def fit_ma(y: np.ndarray, m: int | None = None, windows: tuple[int, ...] = (3, 4, 6, 8, 13)) -> Fit:
    """Moving average with the window picked by in-sample one-step squared error."""
    y = np.asarray(y, dtype=float)
    best = None
    usable = [k for k in windows if k < len(y)]
    c = np.cumsum(np.r_[0.0, y])
    for k in usable:
        fitted = np.r_[np.full(k, np.nan), (c[k:-1] - c[:-k - 1]) / k]
        # Score every window on the same periods so they compare fairly.
        sse = _sse(y, fitted, skip=max(usable))
        if best is None or sse < best[0]:
            best = (sse, k, fitted)
    if best is None:
        k = len(y)
        fitted = np.full(len(y), np.nan)
    else:
        _, k, fitted = best
    level = float(np.mean(y[-k:]))
    return Fit("ma", {"window": k}, fitted, lambda h: np.full(h, level))


# ---------------------------------------------------------------- SES

def ses_filter(y, alpha: float, l0: float | None = None) -> tuple[list[float], float]:
    """Simple exponential smoothing. Returns one-step fitted values and the final level.

    fitted_t = l_{t-1};  l_t = l_{t-1} + alpha * (y_t - l_{t-1}).
    """
    level = float(y[0]) if l0 is None else float(l0)
    fitted = []
    for v in y:
        fitted.append(level)
        level += alpha * (float(v) - level)
    return fitted, level


def fit_ses(y: np.ndarray, m: int | None = None, alpha: float | None = None) -> Fit:
    y = np.asarray(y, dtype=float)
    yl = y.tolist()
    if alpha is None:
        alpha = golden_section(lambda a: _sse(yl, ses_filter(yl, a)[0]), 0.01, 0.99, tol=1e-4)
    fitted, level = ses_filter(yl, alpha)
    return Fit("ses", {"alpha": alpha}, np.asarray(fitted), lambda h: np.full(h, level))


# ---------------------------------------------------------------- Holt

def holt_filter(y, alpha, beta, phi=1.0, l0=None, b0=None):
    """Holt's linear trend, optionally damped.

    f_t = l + phi*b;  l_t = alpha*y_t + (1-alpha)*(l + phi*b)
    b_t = beta*(l_t - l_{t-1}) + (1-beta)*phi*b_{t-1}
    """
    level = float(y[0]) if l0 is None else float(l0)
    trend = (float(y[1]) - float(y[0])) if b0 is None else float(b0)
    fitted = []
    for v in y:
        f = level + phi * trend
        fitted.append(f)
        new_level = alpha * float(v) + (1 - alpha) * f
        trend = beta * (new_level - level) + (1 - beta) * phi * trend
        level = new_level
    return fitted, level, trend


def _holt_path(level, trend, phi, h):
    if phi == 1.0:
        return level + trend * np.arange(1, h + 1)
    return level + trend * np.cumsum(phi ** np.arange(1, h + 1))


def fit_holt(y: np.ndarray, m: int | None = None, damped: bool = False) -> Fit:
    y = np.asarray(y, dtype=float)
    yl = y.tolist()
    if len(y) < 4:
        f = fit_ses(y)
        f.name = "holt_damped" if damped else "holt"
        return f
    b0 = float(np.mean(np.diff(y[: min(len(y), 8)])))
    if damped:
        def obj(p):
            return _sse(yl, holt_filter(yl, p[0], p[1], p[2], b0=b0)[0], skip=2)
        p, _ = nelder_mead(obj, [0.3, 0.05, 0.9], [(0.01, 0.99), (0.001, 0.3), (0.8, 0.98)], max_evals=250)
        alpha, beta, phi = p
    else:
        def obj(p):
            return _sse(yl, holt_filter(yl, p[0], p[1], 1.0, b0=b0)[0], skip=2)
        p, _ = nelder_mead(obj, [0.3, 0.05], [(0.01, 0.99), (0.001, 0.3)], max_evals=200)
        (alpha, beta), phi = p, 1.0
    fitted, level, trend = holt_filter(yl, alpha, beta, phi, b0=b0)
    name = "holt_damped" if damped else "holt"
    return Fit(name, {"alpha": alpha, "beta": beta, "phi": phi}, np.asarray(fitted),
               lambda h: _holt_path(level, trend, phi, h))


def fit_holt_damped(y: np.ndarray, m: int | None = None) -> Fit:
    return fit_holt(y, m, damped=True)


# ---------------------------------------------------------------- Holt-Winters

def hw_init(y, m: int, multiplicative: bool = False):
    """Initial level, trend and seasonal indices from the first two seasons."""
    y = np.asarray(y, dtype=float)
    l0 = float(np.mean(y[:m]))
    b0 = float((np.mean(y[m:2 * m]) - l0) / m) if len(y) >= 2 * m else 0.0
    if multiplicative:
        season = (y[:m] / l0).tolist() if l0 > 0 else [1.0] * m
    else:
        season = (y[:m] - l0).tolist()
    return l0, b0, season


def hw_filter(y, m, alpha, beta, gamma, l0, b0, season0, multiplicative=False):
    """Holt-Winters recursions (additive or multiplicative seasonality, additive trend).

    Additive:        f = l + b + s;  l' = a(y - s) + (1-a)(l + b)
                     b' = beta(l' - l) + (1-beta) b;  s' = g(y - l - b) + (1-g) s
    Multiplicative:  f = (l + b) s;  l' = a(y / s) + (1-a)(l + b)
                     s' = g(y / (l + b)) + (1-g) s
    ``season0[i]`` is the seasonal index used at time i (i < m).
    """
    level, trend = float(l0), float(b0)
    season = list(season0)
    fitted = []
    for t, v in enumerate(y):
        v = float(v)
        s = season[t % m]
        lb = level + trend
        if multiplicative:
            fitted.append(lb * s)
            new_level = alpha * (v / s if s > 1e-9 else lb) + (1 - alpha) * lb
            season[t % m] = gamma * (v / lb if lb > 1e-9 else s) + (1 - gamma) * s
        else:
            fitted.append(lb + s)
            new_level = alpha * (v - s) + (1 - alpha) * lb
            season[t % m] = gamma * (v - lb) + (1 - gamma) * s
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    return fitted, level, trend, season


def hw_forecast(level, trend, season, n, m, h, multiplicative=False):
    k = np.arange(1, h + 1)
    s = np.array([season[(n + i - 1) % m] for i in k])
    return (level + k * trend) * s if multiplicative else level + k * trend + s


def fit_hw(y: np.ndarray, m: int | None = None, multiplicative: bool = False) -> Fit:
    y = np.asarray(y, dtype=float)
    name = "hw_mul" if multiplicative else "hw_add"
    if not m or len(y) < 2 * m or (multiplicative and np.any(y <= 0)):
        f = fit_holt_damped(y)
        f.name = name
        f.params["fallback"] = "holt_damped"
        return f
    yl = y.tolist()
    l0, b0, s0 = hw_init(y, m, multiplicative)

    def obj(p):
        return _sse(yl, hw_filter(yl, m, p[0], p[1], p[2], l0, b0, s0, multiplicative)[0], skip=m)

    p, _ = nelder_mead(obj, [0.2, 0.02, 0.1], [(0.01, 0.95), (0.001, 0.2), (0.01, 0.6)], max_evals=240)
    alpha, beta, gamma = (float(v) for v in p)
    fitted, level, trend, season = hw_filter(yl, m, alpha, beta, gamma, l0, b0, s0, multiplicative)
    n = len(y)
    return Fit(name, {"alpha": alpha, "beta": beta, "gamma": gamma, "m": m}, np.asarray(fitted),
               lambda h: hw_forecast(level, trend, season, n, m, h, multiplicative))


def fit_hw_add(y, m=None):
    return fit_hw(y, m, multiplicative=False)


def fit_hw_mul(y, m=None):
    return fit_hw(y, m, multiplicative=True)


# ---------------------------------------------------------------- intermittent demand

def croston_filter(y, alpha: float, variant: str = "croston"):
    """Croston's method (and SBA).

    Initialised with the first non-zero demand as size z and its position (index + 1) as the
    interval p. At each non-zero demand: z += alpha (y - z), p += alpha (q - p), where q is
    the number of periods since the last demand. Forecast = z / p; SBA multiplies by
    (1 - alpha / 2) to remove Croston's bias.
    """
    y = [float(v) for v in y]
    factor = 1.0 - alpha / 2.0 if variant == "sba" else 1.0
    fitted = []
    z = p = None
    q = 0
    for v in y:
        q += 1
        fitted.append(factor * z / p if z is not None else np.nan)
        if v > 0:
            if z is None:
                z, p = v, float(q)
            else:
                z += alpha * (v - z)
                p += alpha * (q - p)
            q = 0
    level = factor * z / p if z is not None else 0.0
    return fitted, level, z, p


def _fit_croston(y, variant):
    y = np.asarray(y, dtype=float)
    yl = y.tolist()
    best = None
    for a in (0.05, 0.1, 0.15, 0.2, 0.3):
        fitted, level, _, _ = croston_filter(yl, a, variant)
        sse = _sse(yl, fitted, skip=0)
        if best is None or sse < best[0]:
            best = (sse, a, fitted, level)
    _, a, fitted, level = best
    return Fit(variant, {"alpha": a}, np.asarray(fitted), lambda h: np.full(h, level))


def fit_croston(y, m=None):
    return _fit_croston(y, "croston")


def fit_sba(y, m=None):
    return _fit_croston(y, "sba")


def tsb_filter(y, alpha: float, beta: float, p0: float | None = None, z0: float | None = None):
    """Teunter-Syntetos-Babai: the demand probability is updated every period.

    pr += beta (1[y > 0] - pr) each period; z += alpha (y - z) only when y > 0.
    Forecast = pr * z.
    """
    y = [float(v) for v in y]
    nz = [v for v in y if v > 0]
    pr = (len(nz) / len(y)) if p0 is None else p0
    z = (sum(nz) / len(nz) if nz else 0.0) if z0 is None else z0
    fitted = []
    for v in y:
        fitted.append(pr * z)
        if v > 0:
            pr += beta * (1.0 - pr)
            z += alpha * (v - z)
        else:
            pr += beta * (0.0 - pr)
    return fitted, pr * z


def fit_tsb(y, m=None):
    y = np.asarray(y, dtype=float)
    yl = y.tolist()
    best = None
    for a in (0.05, 0.1, 0.2, 0.3):
        for b in (0.02, 0.05, 0.1, 0.2):
            fitted, level = tsb_filter(yl, a, b)
            sse = _sse(yl, fitted, skip=0)
            if best is None or sse < best[0]:
                best = (sse, a, b, fitted, level)
    _, a, b, fitted, level = best
    return Fit("tsb", {"alpha": a, "beta": b}, np.asarray(fitted), lambda h: np.full(h, level))


METHODS: dict[str, Callable[..., Fit]] = {
    "naive": fit_naive,
    "snaive": fit_snaive,
    "ma": fit_ma,
    "ses": fit_ses,
    "holt": fit_holt,
    "holt_damped": fit_holt_damped,
    "hw_add": fit_hw_add,
    "hw_mul": fit_hw_mul,
    "croston": fit_croston,
    "sba": fit_sba,
    "tsb": fit_tsb,
}
