import math

import numpy as np
import pytest

from stock_forecast.data import Item
from stock_forecast.inventory import (
    eoq,
    ltd_sd,
    order_now,
    policy_params,
    round_order,
    safety_stock_csl,
    safety_stock_fill,
)
from stock_forecast.sim import simulate
from stock_forecast.stats import normal_loss


def test_ltd_sd_with_lead_time_variability():
    # mu=100/wk, sigma=20, L=4 wks, sL=1 wk: sqrt(4*400 + 100^2*1) = sqrt(11600)
    assert ltd_sd(100, 20, 4, 1) == pytest.approx(math.sqrt(11600))
    assert ltd_sd(100, 20, 4, 0) == pytest.approx(40.0)


def test_safety_stock_cycle_service():
    assert safety_stock_csl(math.sqrt(11600), 0.95) == pytest.approx(1.6448536269514722 * 107.70329614269008)
    assert safety_stock_csl(40.0, 0.95) == pytest.approx(65.79414507805889)
    assert safety_stock_csl(40.0, 0.5) == pytest.approx(0.0, abs=1e-12)


def test_safety_stock_fill_rate():
    # Q=500, beta=.98, sd=40: G(k) = .02*500/40 = .25. G(.30)=.2668, G(.35)=.2481 so k is in between.
    ss = safety_stock_fill(40.0, 0.98, 500)
    k = ss / 40.0
    assert 0.30 < k < 0.35
    assert normal_loss(k) == pytest.approx(0.25, abs=1e-9)
    # A huge lot reaches the target on its own: no safety stock.
    assert safety_stock_fill(40.0, 0.95, 100000) == 0.0


def test_eoq_and_rounding():
    # D=1200/yr, S=100, c=24, h=.25 -> H=6, EOQ = sqrt(2*1200*100/6) = 200
    assert eoq(1200, 100, 24, 0.25) == pytest.approx(200.0)
    assert round_order(200, moq=1, case_pack=12) == 204
    assert round_order(200, moq=250, case_pack=12) == 252
    assert round_order(0.2, moq=1, case_pack=1) == 1
    assert eoq(0, 100, 24, 0.25) == 0.0


def test_order_now():
    assert order_now("sQ", 50, 40, 60, 1, 1) == 0
    assert order_now("sQ", 50, 40, 50, 1, 1) == 40
    assert order_now("sQ", 50, 40, 5, 1, 1) == 80  # two lots to get back above s
    assert order_now("RS", 100, 0, 37, 10, 6) == 66  # 63 rounded up to cases of 6
    assert order_now("RS", 100, 0, 120, 10, 6) == 0


def test_policy_params_fill_and_csl():
    item = Item("x", unit_cost=24, holding_rate=0.25, order_cost=100, moq=1, case_pack=12)
    p = policy_params(100, 20, 4, 1, annual_demand=1200, item=item, service=0.95, service_type="csl")
    assert p["q"] == 204
    assert p["rop"] == math.ceil(400 + 1.6448536269514722 * math.sqrt(11600))
    r = policy_params(100, 20, 4, 0, annual_demand=1200, item=item, service=0.95, policy="RS", review_periods=1)
    assert r["protect"] == 5 and r["sd_ltd"] == pytest.approx(20 * math.sqrt(5))


@pytest.mark.parametrize("policy", ["sQ", "RS"])
def test_sim_conservation(policy):
    rng = np.random.default_rng(3)
    demand = rng.poisson(6, 200)
    res = simulate(demand, 40, 60, policy=policy, lt_mean=5, lt_sd=2, start_inventory=50,
                   moq=6, case_pack=6, rng=np.random.default_rng(1))
    assert res.start + res.receipts - res.sold == res.end
    assert res.sold + res.lost == res.demand == int(demand.sum())
    assert 0 <= res.fill_rate <= 1


def test_sim_no_demand_and_deterministic():
    res = simulate(np.zeros(30, int), 5, 10, start_inventory=20)
    assert res.fill_rate == 1.0 and res.orders == 0 and res.end == 20
    a = simulate(np.full(100, 3), 20, 30, lt_mean=4, lt_sd=1.5, rng=np.random.default_rng(9))
    b = simulate(np.full(100, 3), 20, 30, lt_mean=4, lt_sd=1.5, rng=np.random.default_rng(9))
    assert a == b


def test_sim_generous_policy_meets_target():
    demand = np.random.default_rng(5).poisson(10, 365)
    res = simulate(demand, 200, 100, lt_mean=7, start_inventory=300)
    assert res.fill_rate > 0.999
