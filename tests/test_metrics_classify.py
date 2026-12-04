import numpy as np
import pytest

from stock_forecast.classify import abc_classes, adi_cv2, classify_series, sbc_class, xyz_class
from stock_forecast.metrics import mase, naive_scale, pinball, rmsse, scaled_bias, scaled_pinball


def test_mase_hand_computed():
    # naive scale of [1,2,3,5] = mean(|1|,|1|,|2|) = 4/3; MAE of [6,6] vs [5,8] = 1.5
    assert mase([6, 6], [5, 8], [1, 2, 3, 5]) == pytest.approx(1.5 / (4 / 3))


def test_mase_of_naive_on_random_walk_near_one():
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(0, 1, 5000))
    assert mase(y[1:], y[:-1], y) == pytest.approx(1.0, abs=1e-9)


def test_mase_ignores_nan_actuals_and_constant_scale():
    assert mase([np.nan, 4], [0, 2], [1, 2, 3, 5]) == pytest.approx(2 / (4 / 3))
    assert naive_scale([5, 5, 5]) == 5.0  # constant history falls back to the level


def test_rmsse_bias_pinball():
    train = [1, 2, 3, 5]  # mean squared diff = (1+1+4)/3 = 2
    assert rmsse([6, 6], [5, 8], train) == pytest.approx(np.sqrt((1 + 4) / 2 / 2))
    assert scaled_bias([6, 6], [5, 8], train) == pytest.approx(0.5 / (4 / 3))
    assert pinball([10], [8], 0.9) == pytest.approx(1.8)
    assert pinball([10], [12], 0.9) == pytest.approx(0.2)
    assert scaled_pinball([10], {0.9: np.array([8.0])}, train) == pytest.approx(1.8 / (4 / 3))


@pytest.mark.parametrize("adi,cv2,cls", [
    (1.0, 0.1, "smooth"), (1.3199, 0.4899, "smooth"), (1.32, 0.48, "intermittent"),
    (1.31, 0.49, "erratic"), (1.32, 0.49, "lumpy"), (3.0, 0.2, "intermittent"), (3.0, 1.5, "lumpy"),
])
def test_sbc_cutoffs(adi, cv2, cls):
    assert sbc_class(adi, cv2) == cls


def test_adi_cv2_hand_computed():
    adi, cv2 = adi_cv2([0, 2, 0, 0, 4, 0])
    # 6 periods / 2 demands = 3; sizes 2,4: sd(ddof=1)=sqrt(2), mean 3 -> cv2 = 2/9
    assert adi == 3.0 and cv2 == pytest.approx(2 / 9)
    assert classify_series([5, 6, 5, 7, 6, 5])[0] == "smooth"
    assert classify_series([0, 0, 1, 0, 0, 0, 30, 0, 0, 2])[0] == "lumpy"


def test_abc_and_xyz():
    abc = abc_classes({"a": 70, "b": 15, "c": 8, "d": 4, "e": 3})
    # cumulative share before each: a 0 -> A, b .70 -> A, c .85 -> B, d .93 -> B, e .97 -> C
    assert abc == {"a": "A", "b": "A", "c": "B", "d": "B", "e": "C"}
    assert xyz_class([10, 11, 9, 10]) == "X"
    assert xyz_class([0, 0, 0, 0]) == "Z"
    assert xyz_class([1, 10, 2, 12, 1]) == "Y" or xyz_class([1, 10, 2, 12, 1]) == "Z"
    assert xyz_class([0, 0, 0, 40]) == "Z"
