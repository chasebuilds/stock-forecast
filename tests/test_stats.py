import math

import pytest

from stock_forecast.stats import inverse_normal_loss, norm_cdf, norm_pdf, norm_ppf, normal_loss

# Reference quantiles of the standard normal (to 15+ significant digits).
PPF = {
    0.5: 0.0,
    0.8: 0.8416212335729143,
    0.9: 1.2815515655446004,
    0.95: 1.6448536269514722,
    0.975: 1.959963984540054,
    0.99: 2.3263478740408408,
    0.999: 3.090232306167813,
    0.001: -3.090232306167813,
    0.01: -2.3263478740408408,
    1e-6: -4.753424308822899,
}


@pytest.mark.parametrize("p,x", PPF.items())
def test_ppf_known_values(p, x):
    assert norm_ppf(p) == pytest.approx(x, abs=1e-12)


@pytest.mark.parametrize("p", [1e-9, 0.01, 0.02425, 0.3, 0.5, 0.77, 0.97575, 0.999999])
def test_ppf_inverts_cdf(p):
    assert norm_cdf(norm_ppf(p)) == pytest.approx(p, rel=1e-12, abs=1e-15)


def test_ppf_edges():
    assert norm_ppf(0.0) == -math.inf and norm_ppf(1.0) == math.inf
    with pytest.raises(ValueError):
        norm_ppf(1.5)


def test_pdf_cdf_known():
    assert norm_pdf(0) == pytest.approx(0.3989422804014327)
    assert norm_cdf(1.0) == pytest.approx(0.8413447460685429, abs=1e-15)
    assert norm_cdf(-1.96) == pytest.approx(0.024997895148220435, abs=1e-15)


@pytest.mark.parametrize("k,g", [
    (0.0, 0.3989422804014327),  # phi(0)
    (1.0, 0.24197072451914337 - 0.15865525393145707),  # phi(1) - 1*(1-Phi(1))
    (2.0, 0.05399096651318806 - 2 * 0.022750131948179195),
    (-1.0, 0.24197072451914337 + 0.8413447460685429),  # G(-k) = G(k) + k
])
def test_normal_loss_known(k, g):
    assert normal_loss(k) == pytest.approx(g, abs=1e-12)


def test_normal_loss_identity_and_inverse():
    for k in (-2.5, -0.3, 0.0, 0.7, 1.9, 3.2):
        assert normal_loss(-k) == pytest.approx(normal_loss(k) + k, abs=1e-12)
        assert inverse_normal_loss(normal_loss(k)) == pytest.approx(k, abs=1e-9)
