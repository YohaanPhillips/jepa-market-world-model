"""Behaviour of the market maker, trend follower and external agent, on hand-made observations."""
import numpy as np
import pytest

from agents.external import ExternalAgent
from agents.market_maker import MarketMaker
from agents.trend_follower import TrendFollower
from sim.models import Action, Observation


def make_obs(ref=1000.0, position=0, open_orders=(), best_bid=None, best_ask=None):
    return Observation(
        step=0, reference_price=ref, best_bid=best_bid, best_ask=best_ask, last_price=None,
        bid_depth=(), ask_depth=(), my_open_orders=tuple(open_orders), my_position=position,
    )


RNG = np.random.default_rng(0)


# ----- market maker ------------------------------------------------------------
def test_maker_quotes_both_sides_around_the_reference_price():
    actions = MarketMaker("m", half_spread=2.0, quote_size=5).act(make_obs(ref=1000.0), RNG)
    buys = [a for a in actions if a.kind == "limit" and a.side == "buy"]
    sells = [a for a in actions if a.kind == "limit" and a.side == "sell"]
    assert len(buys) == 1 and len(sells) == 1
    assert buys[0].price == 998 and sells[0].price == 1002
    assert buys[0].qty == sells[0].qty == 5
    assert buys[0].price < sells[0].price


def test_maker_cancels_its_old_quotes_first():
    actions = MarketMaker("m").act(make_obs(open_orders=(11, 12)), RNG)
    assert [a.kind for a in actions[:2]] == ["cancel", "cancel"]
    assert {a.order_id for a in actions[:2]} == {11, 12}


def test_maker_lowers_quotes_when_long_and_raises_them_when_short():
    maker = MarketMaker("m", half_spread=2.0, skew_per_share=0.1)
    flat = {a.side: a.price for a in maker.act(make_obs(position=0), RNG) if a.kind == "limit"}
    long_ = {a.side: a.price for a in maker.act(make_obs(position=30), RNG) if a.kind == "limit"}
    short = {a.side: a.price for a in maker.act(make_obs(position=-30), RNG) if a.kind == "limit"}
    assert long_["buy"] < flat["buy"] and long_["sell"] < flat["sell"]
    assert short["buy"] > flat["buy"] and short["sell"] > flat["sell"]


def test_maker_stops_buying_at_the_long_limit_and_stops_selling_at_the_short_limit():
    maker = MarketMaker("m", max_inventory=10)
    at_long = [a for a in maker.act(make_obs(position=10), RNG) if a.kind == "limit"]
    at_short = [a for a in maker.act(make_obs(position=-10), RNG) if a.kind == "limit"]
    assert [a.side for a in at_long] == ["sell"]
    assert [a.side for a in at_short] == ["buy"]


def test_maker_quotes_stay_within_max_distance_and_never_cross_each_other():
    maker = MarketMaker("m", half_spread=2.0, skew_per_share=1.0, max_distance=6.0, max_inventory=500)
    for pos in range(-100, 101, 10):
        quotes = {a.side: a.price for a in maker.act(make_obs(ref=1000.0, position=pos), RNG) if a.kind == "limit"}
        for price in quotes.values():
            assert 994 <= price <= 1006
        if len(quotes) == 2:
            assert quotes["buy"] < quotes["sell"]


def test_bad_maker_settings_are_rejected():
    for kwargs in ({"half_spread": 0}, {"quote_size": 0}, {"max_inventory": 0}, {"half_spread": 5, "max_distance": 2}):
        with pytest.raises(ValueError):
            MarketMaker("m", **kwargs)


# ----- trend follower ----------------------------------------------------------
def run_prices(agent, prices, position=0, rng=None):
    rng = rng or np.random.default_rng(1)
    out = []
    for p in prices:
        out.append(agent.act(make_obs(ref=p, position=position), rng))
    return out


def test_trend_follower_does_nothing_until_it_has_enough_history():
    agent = TrendFollower("t", short_window=3, long_window=10, p_act=1.0, threshold=0.1)
    results = run_prices(agent, [1000 + i for i in range(9)])
    assert all(r == [] for r in results)


def test_trend_follower_buys_in_an_uptrend_and_sells_in_a_downtrend():
    up = TrendFollower("t", short_window=3, long_window=10, p_act=1.0, threshold=0.5)
    actions = run_prices(up, [1000 + 2 * i for i in range(30)])[-1]
    assert len(actions) == 1 and actions[0].kind == "market" and actions[0].side == "buy"
    down = TrendFollower("t", short_window=3, long_window=10, p_act=1.0, threshold=0.5)
    actions = run_prices(down, [1000 - 2 * i for i in range(30)])[-1]
    assert len(actions) == 1 and actions[0].kind == "market" and actions[0].side == "sell"


def test_trend_follower_ignores_a_flat_market():
    agent = TrendFollower("t", short_window=3, long_window=10, p_act=1.0, threshold=0.5)
    assert all(r == [] for r in run_prices(agent, [1000.0] * 40))


def test_trend_follower_respects_its_position_limit():
    agent = TrendFollower("t", short_window=3, long_window=10, p_act=1.0, threshold=0.5, max_position=5)
    assert run_prices(agent, [1000 + 2 * i for i in range(30)], position=5)[-1] == []
    agent = TrendFollower("t", short_window=3, long_window=10, p_act=1.0, threshold=0.5, max_position=5)
    assert run_prices(agent, [1000 - 2 * i for i in range(30)], position=-5)[-1] == []


def test_bad_trend_follower_windows_are_rejected():
    with pytest.raises(ValueError):
        TrendFollower("t", short_window=10, long_window=10)


# ----- external agent ----------------------------------------------------------
def test_external_agent_plays_pending_actions_once():
    agent = ExternalAgent()
    assert agent.act(make_obs(), RNG) == []
    agent.pending = [Action.market("buy", 1)]
    assert agent.act(make_obs(), RNG) == [Action.market("buy", 1)]
    assert agent.act(make_obs(), RNG) == []
