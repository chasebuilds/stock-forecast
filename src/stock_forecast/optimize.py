"""A small bounded Nelder-Mead minimizer on numpy, used to fit smoothing parameters."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def _to_box(z: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return lo + (hi - lo) / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def _from_box(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    p = np.clip((x - lo) / (hi - lo), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def nelder_mead(
    f: Callable[[np.ndarray], float],
    x0: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    max_evals: int = 300,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float]:
    """Minimize f inside a box. The box is handled with a logistic transform."""
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)

    def g(z: np.ndarray) -> float:
        v = f(_to_box(z, lo, hi))
        return v if np.isfinite(v) else 1e300

    n = len(x0)
    z0 = _from_box(np.asarray(x0, dtype=float), lo, hi)
    simplex = [z0] + [z0 + np.eye(n)[i] * 0.8 for i in range(n)]
    vals = [g(z) for z in simplex]
    evals = n + 1
    while evals < max_evals:
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + 1e-12):
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = g(xr)
        evals += 1
        if fr < vals[0]:
            xe = centroid + 2.0 * (centroid - simplex[-1])
            fe = g(xe)
            evals += 1
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = g(xc)
            evals += 1
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = g(simplex[i])
                evals += n
    best = int(np.argmin(vals))
    return _to_box(simplex[best], lo, hi), float(vals[best])


def golden_section(f: Callable[[float], float], lo: float, hi: float, tol: float = 1e-6) -> float:
    """Minimize a one-dimensional unimodal function on [lo, hi]."""
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = f(d)
    return (a + b) / 2.0
