"""Demand classification: Syntetos-Boylan (ADI / CV^2) and ABC-XYZ.

Syntetos-Boylan cutoffs come from:
Syntetos, A. A., Boylan, J. E. and Croston, J. D. (2005). "On the categorization of demand
patterns." Journal of the Operational Research Society, 56(5), 495-503.

ADI is the average number of periods between non-zero demands (periods / non-zero periods).
CV^2 is the squared coefficient of variation of the non-zero demand sizes.

    ADI <  1.32 and CV^2 <  0.49  -> smooth
    ADI <  1.32 and CV^2 >= 0.49  -> erratic
    ADI >= 1.32 and CV^2 <  0.49  -> intermittent
    ADI >= 1.32 and CV^2 >= 0.49  -> lumpy
"""

from __future__ import annotations

import numpy as np

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49
CLASSES = ("smooth", "erratic", "intermittent", "lumpy")


def adi_cv2(y) -> tuple[float, float]:
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    nz = y[y > 0]
    if nz.size == 0:
        return float("inf"), 0.0
    adi = y.size / nz.size
    mean = nz.mean()
    cv2 = float((nz.std(ddof=1) / mean) ** 2) if nz.size > 1 else 0.0
    return float(adi), cv2


def sbc_class(adi: float, cv2: float) -> str:
    if adi < ADI_CUTOFF:
        return "smooth" if cv2 < CV2_CUTOFF else "erratic"
    return "intermittent" if cv2 < CV2_CUTOFF else "lumpy"


def classify_series(y) -> tuple[str, float, float]:
    adi, cv2 = adi_cv2(y)
    return sbc_class(adi, cv2), adi, cv2


def abc_classes(values: dict[str, float], a: float = 0.80, b: float = 0.95) -> dict[str, str]:
    """ABC by share of annual consumption value: the items making up the first 80% are A,
    the next 15% B, the rest C. An item is placed by the cumulative share before it is added,
    so the item that crosses a boundary stays in the higher class."""
    total = sum(max(v, 0.0) for v in values.values())
    out: dict[str, str] = {}
    cum = 0.0
    for sku, v in sorted(values.items(), key=lambda kv: (-kv[1], kv[0])):
        share_before = cum / total if total > 0 else 1.0
        out[sku] = "A" if share_before < a else "B" if share_before < b else "C"
        cum += max(v, 0.0)
    return out


def xyz_class(y, x: float = 0.5, yb: float = 1.0) -> str:
    """XYZ by coefficient of variation of period demand: X <= 0.5 < Y <= 1.0 < Z."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    mean = y.mean() if y.size else 0.0
    if mean <= 0:
        return "Z"
    cv = y.std(ddof=1) / mean if y.size > 1 else 0.0
    return "X" if cv <= x else "Y" if cv <= yb else "Z"
