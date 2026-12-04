import numpy as np
import pytest

from stock_forecast.methods import (
    METHODS,
    croston_filter,
    fit_croston,
    fit_hw_add,
    fit_ma,
    fit_naive,
    fit_ses,
    fit_snaive,
    holt_filter,
    hw_filter,
    hw_forecast,
    hw_init,
    ses_filter,
    tsb_filter,
)


def test_ses_known_alpha_hand_computed():
    # l0 = 10; l = 10 + .5*(12-10) = 11; 11 + .5*(11-11) = 11; 11 + .5*(13-11) = 12
    fitted, level = ses_filter([10, 12, 11, 13], alpha=0.5)
    assert fitted == [10, 10, 11, 11]
    assert level == 12
    f = fit_ses(np.array([10, 12, 11, 13.0]), alpha=0.5)
    assert f.forecast(3).tolist() == [12, 12, 12]


def test_ses_alpha_02():
    fitted, level = ses_filter([4, 8], alpha=0.2, l0=5)
    # fitted [5, 5 + .2*(4-5) = 4.8]; level 4.8 + .2*(8-4.8) = 5.44
    assert fitted == pytest.approx([5, 4.8])
    assert level == pytest.approx(5.44)


def test_ses_optimizer_tracks_level_shift():
    y = np.r_[np.full(20, 10.0), np.full(20, 30.0)]
    f = fit_ses(y)
    assert f.params["alpha"] > 0.9
    assert f.forecast(1)[0] == pytest.approx(30, abs=0.1)


def test_holt_hand_computed():
    fitted, level, trend = holt_filter([10, 12], alpha=0.5, beta=0.5, l0=10, b0=2)
    # t0: f=12, l=.5*10+.5*12=11, b=.5*1+.5*2=1.5; t1: f=12.5, l=12.25, b=1.375
    assert fitted == pytest.approx([12, 12.5])
    assert level == pytest.approx(12.25)
    assert trend == pytest.approx(1.375)


def test_holt_damped_forecast_flattens():
    f = METHODS["holt_damped"](np.arange(1, 30, dtype=float)).forecast(50)
    assert np.all(np.diff(f) >= -1e-9)
    assert np.diff(f)[-1] < np.diff(f)[0]


def test_holt_winters_additive_equations_tiny_series():
    y = [10, 20, 12, 22, 14, 24]
    l0, b0, s0 = hw_init(y, 2)
    assert (l0, b0, s0) == (15.0, 1.0, [-5.0, 5.0])
    fitted, level, trend, season = hw_filter(y[:2], 2, 0.5, 0.1, 0.2, l0, b0, s0)
    # t0: f = 15+1-5 = 11; l = .5*(10+5) + .5*16 = 15.5; b = .1*.5 + .9*1 = .95
    #     s0 = .2*(10-15-1) + .8*(-5) = -5.2
    # t1: f = 15.5+.95+5 = 21.45; l = .5*(20-5) + .5*16.45 = 15.725
    #     b = .1*.225 + .9*.95 = .8775; s1 = .2*(20-16.45) + .8*5 = 4.71
    assert fitted == pytest.approx([11, 21.45])
    assert (level, trend) == pytest.approx((15.725, 0.8775))
    assert season == pytest.approx([-5.2, 4.71])
    f = hw_forecast(level, trend, season, n=2, m=2, h=2)
    assert f == pytest.approx([15.725 + 0.8775 - 5.2, 15.725 + 2 * 0.8775 + 4.71])


def test_holt_winters_multiplicative_one_step():
    fitted, level, trend, season = hw_filter([12.0], 2, 0.5, 0.1, 0.2, 10.0, 0.0, [1.2, 0.8], multiplicative=True)
    # f = 10*1.2 = 12; l = .5*(12/1.2) + .5*10 = 10; s = .2*(12/10) + .8*1.2 = 1.2
    assert fitted == pytest.approx([12.0])
    assert level == pytest.approx(10.0) and season[0] == pytest.approx(1.2)


def test_hw_recovers_seasonal_pattern():
    t = np.arange(120)
    y = 50 + 10 * np.sin(2 * np.pi * t / 12)
    f = fit_hw_add(y, 12).forecast(12)
    expected = 50 + 10 * np.sin(2 * np.pi * np.arange(120, 132) / 12)
    assert np.max(np.abs(f - expected)) < 1.0


def test_croston_known_sequence():
    # first demand 3 at index 1 -> z=3, p=2. index 4 (q=3): z=4, p=2.5. index 6 (q=2): z=3, p=2.25
    fitted, level, z, p = croston_filter([0, 3, 0, 0, 5, 0, 2], alpha=0.5)
    assert (z, p) == pytest.approx((3.0, 2.25))
    assert level == pytest.approx(3 / 2.25)
    assert np.isnan(fitted[0]) and np.isnan(fitted[1])
    assert fitted[2] == pytest.approx(1.5)
    _, sba_level, _, _ = croston_filter([0, 3, 0, 0, 5, 0, 2], alpha=0.5, variant="sba")
    assert sba_level == pytest.approx(0.75 * 3 / 2.25)


def test_tsb_known_sequence():
    fitted, level = tsb_filter([0, 4, 0], alpha=0.5, beta=0.5, p0=0.5, z0=2.0)
    # f0 = 1.0; y=0: p=.25. f1 = .5; y=4: p=.625, z=3. f2 = 1.875; y=0: p=.3125 -> 0.9375
    assert fitted == pytest.approx([1.0, 0.5, 1.875])
    assert level == pytest.approx(0.9375)


def test_baselines():
    y = np.array([1, 2, 3, 4, 5, 6, 7.0])
    assert fit_naive(y).forecast(2).tolist() == [7, 7]
    assert fit_snaive(y, 3).forecast(4).tolist() == [5, 6, 7, 5]
    assert fit_snaive(y, 52).forecast(1).tolist() == [7]  # falls back to naive
    ma = fit_ma(np.r_[np.zeros(10), np.full(10, 9.0)])
    assert ma.forecast(1)[0] == pytest.approx(9.0)


def test_all_methods_nonnegative_and_finite():
    rng = np.random.default_rng(1)
    y = rng.poisson(0.3, 80).astype(float)
    for name, fn in METHODS.items():
        f = fn(y, 12).forecast(6)
        assert f.shape == (6,) and np.all(np.isfinite(f)) and np.all(f >= 0), name
    assert fit_croston(np.zeros(10)).forecast(2).tolist() == [0, 0]


def _statsmodels():
    return pytest.importorskip("statsmodels.tsa.holtwinters")


def test_ses_matches_statsmodels_fixed_alpha():
    hw = _statsmodels()
    y = np.array([12, 15, 11, 14, 18, 16, 13, 17, 19, 15.0])
    ref = hw.SimpleExpSmoothing(y, initialization_method="known", initial_level=12.0).fit(
        smoothing_level=0.3, optimized=False)
    fitted, level = ses_filter(y, 0.3, l0=12.0)
    assert np.allclose(fitted, ref.fittedvalues, atol=1e-8)
    assert ref.forecast(1)[0] == pytest.approx(level, abs=1e-8)


def test_holt_winters_matches_statsmodels_fixed_params():
    hw = _statsmodels()
    t = np.arange(48)
    y = 40 + 0.5 * t + 8 * np.sin(2 * np.pi * t / 12) + np.random.default_rng(0).normal(0, 1, 48)
    for mult in (False, True):
        l0, b0, s0 = hw_init(y, 12, multiplicative=mult)
        ref = hw.ExponentialSmoothing(
            y, trend="add", seasonal="mul" if mult else "add", seasonal_periods=12,
            initialization_method="known", initial_level=l0, initial_trend=b0, initial_seasonal=s0,
        ).fit(smoothing_level=0.3, smoothing_trend=0.05, smoothing_seasonal=0.2, optimized=False)
        fitted, level, trend, season = hw_filter(y, 12, 0.3, 0.05, 0.2, l0, b0, s0, mult)
        assert np.allclose(fitted, ref.fittedvalues, rtol=1e-6, atol=1e-6)
        # Steps 1..m-1 only. At h = m this package uses the latest seasonal estimate s_t, as in
        # the textbook form s_{t+h-m(k+1)} with k = floor((h-1)/m); statsmodels 0.15 differs there.
        mine = hw_forecast(level, trend, season, 48, 12, 11, mult)
        assert np.allclose(mine, ref.forecast(11), rtol=1e-6)
