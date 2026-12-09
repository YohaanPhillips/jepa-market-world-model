"""Whole-market properties with the new agents, plus a pin that Week 1 results are unchanged."""
import numpy as np
import pytest

from sim.builders import NOISE_ONLY, STRUCTURED, MarketConfig, build_market


def test_week1_results_are_unchanged():
    """The Week 1 market must give exactly the same numbers as when it was first built."""
    market = build_market(42, MarketConfig(n_noise=50))
    market.run(1000)
    h = market.history_arrays()
    assert len(market.trades) == 6993
    assert int(h["volume"].sum()) == 12714
    assert market.last_price == 997 and h["mid"][-1] == 996.0
    small = build_market(7, MarketConfig(n_noise=10))
    small.run(1000)
    assert len(small.trades) == 1326 and small.last_price == 974


@pytest.mark.parametrize("seed", range(6))
def test_cash_and_shares_conserved_with_all_agent_types(seed):
    market = build_market(seed, STRUCTURED)
    market.run(800)
    assert len(market.trades) > 0
    totals = market.totals()
    assert totals["cash"] == market.initial_total_cash
    assert totals["shares"] == market.initial_total_shares


def test_same_seed_same_day_with_all_agent_types():
    a, b = build_market(11, STRUCTURED), build_market(11, STRUCTURED)
    a.run(600)
    b.run(600)
    assert a.trades == b.trades
    for key, arr in a.history_arrays().items():
        np.testing.assert_array_equal(arr, b.history_arrays()[key])


def test_different_seeds_differ_with_all_agent_types():
    a, b = build_market(1, STRUCTURED), build_market(2, STRUCTURED)
    a.run(400)
    b.run(400)
    assert a.trades != b.trades


def test_book_never_crossed_with_all_agent_types():
    market = build_market(3, STRUCTURED)
    for _ in range(500):
        market.step()
        assert not market.book.is_crossed()


@pytest.mark.parametrize("seed", range(4))
def test_market_maker_stays_within_its_inventory_limit_and_keeps_quoting(seed):
    market = build_market(seed, STRUCTURED)
    maker = next(a for a in market.agents if a.agent_id.startswith("maker"))
    both_sides, steps = 0, 1500
    for _ in range(steps):
        market.step()
        # The maker may overshoot by at most one quote's worth, because a single step can fill both quotes.
        assert abs(market.observe(maker.agent_id).my_position) <= maker.max_inventory + maker.quote_size
        both_sides += market.book.best_bid() is not None and market.book.best_ask() is not None
    assert both_sides / steps > 0.95


def test_market_without_a_maker_still_runs_and_conserves_money():
    market = build_market(5, MarketConfig(n_noise=30, n_trend=3, n_makers=0))
    market.run(600)
    assert market.totals()["cash"] == market.initial_total_cash


def test_presets_have_the_expected_agent_counts():
    assert len(build_market(0, NOISE_ONLY).agents) == 50
    assert len(build_market(0, STRUCTURED).agents) == 44
