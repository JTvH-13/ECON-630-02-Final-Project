import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bots import NoTradeBot, TruthfulBot, ZIBot  # noqa: E402
from market import (  # noqa: E402
    ALLOCATIONS, Firm, Order, clear_market, default_firms, run_session,
    solve_benchmark, solve_benchmark_lp,
)

# Tiny hand-checkable economy: X abates cheaply (1, 2), Y expensively (5, 10).
X = Firm("X", "cheap", 2, (1.0, 2.0))
Y = Firm("Y", "expensive", 2, (5.0, 10.0))
TINY, TINY_CAP = [X, Y], 2

FIRMS = default_firms()
CAP = 72  # 40% cut from 120


# ---------------- firm valuations ----------------

def test_marginal_values():
    assert X.abatement_cost(1) == 1.0 and X.abatement_cost(0) == 3.0
    assert X.value_of_next_permit(1) == 1.0      # saves abating unit 1
    assert X.cost_of_selling_permit(1) == 2.0    # forces abating unit 2
    assert X.cost_of_selling_permit(0) == float("inf")
    assert X.value_of_next_permit(2) == 0.0      # fully covered
    assert X.cost_of_selling_permit(3) == 0.0    # surplus permit is worthless


# ---------------- benchmark ----------------

def test_benchmark_tiny_by_hand():
    b = solve_benchmark(TINY, TINY_CAP)
    assert b.c_min == 3.0
    assert b.optimal_holdings == [0, 2]
    assert (b.p_star_low, b.p_star_high) == (2.0, 5.0)


@pytest.mark.parametrize("cap", [0, 30, 72, 100, 120])
def test_greedy_matches_lp(cap):
    assert solve_benchmark(FIRMS, cap).c_min == pytest.approx(solve_benchmark_lp(FIRMS, cap))


def test_marginal_costs_equalized_at_optimum():
    b = solve_benchmark(FIRMS, CAP)
    for f, a in zip(FIRMS, b.optimal_abatement):
        if a > 0:
            assert f.mac[a - 1] <= b.p_star_high       # abated units cost <= p*
        if a < f.baseline:
            assert f.mac[a] >= b.p_star_low            # unabated units cost >= p*


# ---------------- allocations ----------------

@pytest.mark.parametrize("name", list(ALLOCATIONS))
def test_allocations_sum_to_cap(name):
    alloc = ALLOCATIONS[name](FIRMS, CAP)
    assert sum(alloc) == CAP and all(q >= 0 for q in alloc)


def test_allocations_are_distinct():
    allocs = {tuple(fn(FIRMS, CAP)) for fn in ALLOCATIONS.values()}
    assert len(allocs) == len(ALLOCATIONS)


# ---------------- clearing ----------------

def test_clearing_tiny_by_hand():
    orders = [Order(1, "buy", 1, 5.0), Order(0, "buy", 1, 1.0),
              Order(0, "sell", 1, 2.0), Order(1, "sell", 1, 10.0)]
    res = clear_market(orders, [1, 1], random.Random(0))
    assert res.volume == 1
    assert res.price == 3.5           # midpoint of [max(2, 1), min(5, 10)]
    assert res.fills == {1: 1, 0: -1}


def test_uniform_price_respects_all_limits():
    orders = [Order(0, "buy", 3, 50.0), Order(1, "buy", 2, 20.0),
              Order(2, "sell", 2, 10.0), Order(3, "sell", 2, 30.0)]
    res = clear_market(orders, [0, 0, 5, 5], random.Random(0))
    assert res.volume == 3
    for o in res.accepted:
        traded = res.fills.get(o.firm, 0)
        if o.side == "buy" and traded > 0:
            assert res.price <= o.price
        if o.side == "sell" and traded < 0:
            assert res.price >= o.price


def test_no_trade_when_bids_below_asks():
    res = clear_market([Order(0, "buy", 1, 5.0), Order(1, "sell", 1, 6.0)], [0, 1], random.Random(0))
    assert res.volume == 0 and res.price is None


def test_rejections():
    orders = [
        Order(0, "sell", 5, 1.0),     # holds only 2: short sale
        Order(1, "buy", 0, 1.0),      # zero quantity
        Order(2, "buy", 1, -3.0),     # negative price
        Order(3, "buy", 1, 9.0), Order(3, "sell", 1, 8.0),  # self-crossing
        Order(4, "hold", 1, 1.0),     # unknown side
    ]
    res = clear_market(orders, [2, 2, 2, 2, 2], random.Random(0))
    assert res.accepted == [] and len(res.rejected) == 6


# ---------------- full sessions ----------------

def test_no_trade_bots_reproduce_c_no_trade():
    alloc = ALLOCATIONS["T2_equal"](FIRMS, CAP)
    r = run_session(FIRMS, CAP, alloc, [NoTradeBot() for _ in FIRMS], rounds=3)
    assert r.c_realized == r.c_no_trade and r.efficiency == 0.0


def test_tiny_session_truthful():
    r = run_session(TINY, TINY_CAP, [1, 1], [TruthfulBot(), TruthfulBot()], rounds=2)
    assert r.final_holdings == [0, 2] and r.efficiency == 1.0


@pytest.mark.parametrize("name", list(ALLOCATIONS))
def test_truthful_bots_reach_c_min(name):
    alloc = ALLOCATIONS[name](FIRMS, CAP)
    r = run_session(FIRMS, CAP, alloc, [TruthfulBot() for _ in FIRMS], rounds=3, seed=1)
    assert r.deadweight_loss == pytest.approx(0.0)
    if r.efficiency is not None:
        assert r.efficiency == pytest.approx(1.0)
    b = r.benchmark
    assert r.rounds[0].volume == 0 or b.p_star_low <= r.rounds[0].price <= b.p_star_high


@pytest.mark.parametrize("name", ["T1_grandfathering", "T3_inverted", "T4_concentrated"])
def test_zi_bots_never_lose_and_improve(name):
    alloc = ALLOCATIONS[name](FIRMS, CAP)
    bots = [ZIBot(seed=s) for s in range(len(FIRMS))]
    r = run_session(FIRMS, CAP, alloc, bots, rounds=10, seed=2)
    assert r.c_realized <= r.c_no_trade        # ZI-C never trades at a loss
    assert 0.0 <= r.efficiency <= 1.0
    initial_cost = [f.abatement_cost(q) for f, q in zip(FIRMS, alloc)]
    for before, after in zip(initial_cost, r.firm_total_cost):
        assert after <= before + 1e-9          # individually rational
