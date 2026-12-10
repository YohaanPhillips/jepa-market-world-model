"""Tests for the multi-ticker Exchange."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pytest

from agents.base import Agent
from agents.market_maker import MarketMaker
from agents.multi_base import MultiAgent, SingleAssetAdapter
from agents.noise_trader import NoiseTrader
from agents.trend_follower import TrendFollower
from sim.exchange import Exchange
from sim.exchange_models import MultiObservation, TickerAction, TickerView
from sim.market import Market
from sim.models import BUY, SELL, Action


class Scripted(MultiAgent):
    """Replays fixed actions keyed by step number."""

    def __init__(self, agent_id: str, script: Dict[int, List[TickerAction]]) -> None:
        """Store the script."""
        super().__init__(agent_id)
        self.script = script

    def act(self, obs: MultiObservation, rng: np.random.Generator) -> List[TickerAction]:
        """Return the actions scripted for this step."""
        return self.script.get(obs.step, [])


def limit(ticker: str, side: str, price: int, qty: int) -> TickerAction:
    return TickerAction(ticker, Action.limit(side, price, qty))


def market_order(ticker: str, side: str, qty: int) -> TickerAction:
    return TickerAction(ticker, Action.market(side, qty))


def cancel(ticker: str, order_id: int) -> TickerAction:
    return TickerAction(ticker, Action.cancel(order_id))


def two_agent_exchange(
    a_script: Dict[int, List[TickerAction]], b_script: Dict[int, List[TickerAction]]
) -> Exchange:
    return Exchange(
        agents=[Scripted("a", a_script), Scripted("b", b_script)],
        tickers=["A", "B"],
        initial_prices={"A": 100, "B": 50},
        initial_cash={"a": 10_000, "b": 5_000},
        initial_positions={"a": {"A": 10, "B": 0}, "b": {"A": 0, "B": 20}},
        seed=1,
        depth_levels=5,
    )


def single_asset_agents() -> List[Agent]:
    """Fresh single-asset agents (TrendFollower keeps state, so never reuse them)."""
    return [
        NoiseTrader("noise1", p_act=0.6, p_limit=0.6, p_market=0.2, mean_offset=4.0, max_qty=5),
        NoiseTrader("noise2", p_act=0.5, p_limit=0.5, p_market=0.3, mean_offset=3.0, max_qty=4),
        TrendFollower("trend", short_window=5, long_window=20, threshold=0.5, p_act=0.5,
                      max_qty=3, max_position=30),
        MarketMaker("maker", half_spread=2.0, quote_size=5, max_inventory=60,
                    skew_per_share=0.05, max_distance=12.0),
    ]


def mixed_exchange(seed: int) -> Exchange:
    tickers = ("AAA", "BBB", "CCC")
    agents: List[MultiAgent] = []
    for t in tickers:
        agents += [
            SingleAssetAdapter(NoiseTrader(f"noise1-{t}", p_act=0.6, p_limit=0.6, p_market=0.2,
                                           mean_offset=4.0, max_qty=5), t),
            SingleAssetAdapter(NoiseTrader(f"noise2-{t}", p_act=0.5, p_limit=0.5, p_market=0.3,
                                           mean_offset=3.0, max_qty=4), t),
            SingleAssetAdapter(TrendFollower(f"trend-{t}", short_window=5, long_window=20,
                                             threshold=0.5, p_act=0.5, max_qty=3,
                                             max_position=30), t),
            SingleAssetAdapter(MarketMaker(f"maker-{t}", half_spread=2.0, quote_size=5,
                                           max_inventory=60, skew_per_share=0.05,
                                           max_distance=12.0), t),
        ]
    return Exchange(
        agents=agents,
        tickers=tickers,
        initial_prices={"AAA": 1000, "BBB": 500, "CCC": 2000},
        initial_cash={a.agent_id: 1_000_000 for a in agents},
        initial_positions={a.agent_id: {t: 100 for t in tickers} for a in agents},
        seed=seed,
        depth_levels=5,
    )


# 1. Conservation
def test_conservation() -> None:
    ex = mixed_exchange(seed=7)
    before = ex.totals()
    ex.run(2000)
    assert ex.totals() == before
    assert {ticker for ticker, _ in ex.trades} == set(ex.tickers)


# 2. Determinism
def test_determinism() -> None:
    first, second, other = mixed_exchange(3), mixed_exchange(3), mixed_exchange(4)
    for ex in (first, second, other):
        ex.run(300)
    assert first.trades == second.trades
    assert first.trades != other.trades
    for t in first.tickers:
        a, b = first.history_arrays(t), second.history_arrays(t)
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


# 3. Isolation
def test_trade_in_one_ticker_leaves_other_untouched() -> None:
    ex = two_agent_exchange(
        {0: [limit("B", BUY, 40, 2)], 2: [limit("A", SELL, 110, 3)]},
        {1: [limit("B", SELL, 60, 2)], 3: [market_order("A", BUY, 3)]},
    )
    ex.run(3)

    def state_of_b() -> tuple:
        book = ex.book("B")
        return (
            book.depth(BUY, 5), book.depth(SELL, 5),
            book.open_orders_of("a"), book.open_orders_of("b"),
            ex.position("a", "B"), ex.position("b", "B"),
            ex.observe("a").views["B"].last_price,
        )

    before = state_of_b()
    ex.step()
    assert [ticker for ticker, _ in ex.trades] == ["A"]
    assert state_of_b() == before


# 4. Cancel ownership
def test_cannot_cancel_another_agents_order() -> None:
    ex = two_agent_exchange({0: [limit("A", BUY, 90, 1)]}, {1: [cancel("A", 1)]})
    ex.run(2)
    order = ex.book("A").get_order(1)
    assert order is not None and order.trader_id == "a"


# 5. Cancel is per book
def test_cancel_only_looks_in_the_named_book() -> None:
    ex = two_agent_exchange(
        {0: [limit("B", BUY, 40, 1), limit("B", BUY, 39, 1)], 2: [cancel("A", 1), cancel("A", 2)]},
        {1: [limit("A", BUY, 90, 1)]},
    )
    ex.run(3)
    assert ex.book("B").open_orders_of("a") == [1, 2]
    assert ex.book("A").open_orders_of("b") == [1]


# 6. Unknown ticker
def test_unknown_ticker_raises() -> None:
    ex = two_agent_exchange({0: [limit("ZZZ", BUY, 10, 1)]}, {})
    with pytest.raises(ValueError, match="unknown ticker"):
        ex.step()


def test_order_book_errors_propagate() -> None:
    ex = two_agent_exchange({0: [limit("A", BUY, 100, 0)]}, {})
    with pytest.raises(ValueError, match="qty"):
        ex.step()


# 7. Constructor validation
def valid_kwargs() -> Dict[str, Any]:
    return {
        "agents": [Scripted("a", {}), Scripted("b", {})],
        "tickers": ["A", "B"],
        "initial_prices": {"A": 100, "B": 50},
        "initial_cash": {"a": 0, "b": 10},
        "initial_positions": {"a": {"A": 0, "B": 1}, "b": {"A": 2, "B": 0}},
        "seed": 0,
        "depth_levels": 1,
    }


def test_valid_kwargs_are_accepted() -> None:
    assert Exchange(**valid_kwargs()).tickers == ("A", "B")


@pytest.mark.parametrize(
    "override, message",
    [
        ({"agents": [Scripted("a", {}), Scripted("a", {})]}, "agent ids"),
        ({"tickers": []}, "non-empty"),
        ({"tickers": "AB"}, "non-empty"),
        ({"tickers": ["A", ""]}, "non-empty"),
        ({"tickers": ["A", 5]}, "non-empty"),
        ({"tickers": ["A", "A"]}, "unique"),
        ({"initial_prices": {"A": 100}}, "initial_prices"),
        ({"initial_prices": {"A": 100, "B": 50, "C": 1}}, "initial_prices"),
        ({"initial_prices": {"A": 0, "B": 50}}, "initial price"),
        ({"initial_prices": {"A": 1.5, "B": 50}}, "initial price"),
        ({"initial_cash": {"a": 0}}, "initial_cash"),
        ({"initial_cash": {"a": 0, "b": 0, "c": 0}}, "initial_cash"),
        ({"initial_cash": {"a": -1, "b": 0}}, "initial cash"),
        ({"initial_cash": {"a": 1.0, "b": 0}}, "initial cash"),
        ({"initial_positions": {"a": {"A": 0, "B": 0}}}, "initial_positions"),
        ({"initial_positions": {"a": {"A": 0, "B": 0}, "b": {"A": 0, "B": 0}, "c": {"A": 0, "B": 0}}}, "initial_positions"),
        ({"initial_positions": {"a": {"A": 0}, "b": {"A": 0, "B": 0}}}, "initial_positions"),
        ({"initial_positions": {"a": {"A": 0, "B": 0, "C": 0}, "b": {"A": 0, "B": 0}}}, "initial_positions"),
        ({"initial_positions": {"a": {"A": -1, "B": 0}, "b": {"A": 0, "B": 0}}}, "initial position"),
        ({"initial_positions": {"a": {"A": 0.5, "B": 0}, "b": {"A": 0, "B": 0}}}, "initial position"),
        ({"seed": -1}, "seed"),
        ({"depth_levels": 0}, "depth_levels"),
        ({"depth_levels": 2.0}, "depth_levels"),
    ],
)
def test_constructor_validation(override: Dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Exchange(**{**valid_kwargs(), **override})


# 8. Observation
def test_position_reference_price_and_last_step_volume() -> None:
    ex = two_agent_exchange(
        {0: [limit("A", SELL, 110, 3)], 3: [limit("A", BUY, 90, 1)]},
        {1: [market_order("A", BUY, 3)], 4: [limit("A", SELL, 120, 1)]},
    )

    def view(agent_id: str = "a") -> TickerView:
        return ex.observe(agent_id).views["A"]

    assert (view().reference_price, view().last_step_volume) == (100, 0)  # initial price
    ex.step()  # only an ask: still the initial price
    assert (view().best_ask, view().reference_price) == (110, 100)
    ex.step()  # trade of 3 at 110 empties the book: last trade price
    assert (view().reference_price, view().last_step_volume) == (110, 3)
    assert view("a").my_position == -3
    assert view("b").my_position == 3
    assert ex.observe("a").views["B"].last_step_volume == 0
    ex.step()  # quiet step
    assert view().last_step_volume == 0
    ex.step()  # only a bid: last trade price
    assert (view().best_bid, view().reference_price) == (90, 110)
    ex.step()  # both sides: midpoint
    assert view().reference_price == 105.0
    assert ex.observe("a").cash == 10_330


def test_adapter_exposes_wrapped_agent_id() -> None:
    adapter = SingleAssetAdapter(single_asset_agents()[0], "A")
    assert adapter.agent_id == "noise1"


# 9. Regression against the single-asset Market
@pytest.mark.parametrize("seed, depth_levels", [(0, 5), (11, 1), (2024, 3)])
def test_one_ticker_exchange_matches_market(seed: int, depth_levels: int) -> None:
    old = Market(single_asset_agents(), seed=seed, initial_price=1000, initial_cash=1_000_000,
                 initial_shares=100, depth_levels=depth_levels)
    wrapped = [SingleAssetAdapter(a, "A") for a in single_asset_agents()]
    new = Exchange(
        agents=wrapped,
        tickers=["A"],
        initial_prices={"A": 1000},
        initial_cash={a.agent_id: 1_000_000 for a in wrapped},
        initial_positions={a.agent_id: {"A": 100} for a in wrapped},
        seed=seed,
        depth_levels=depth_levels,
    )
    old.run(1000)
    new.run(1000)

    assert old.trades
    assert [(t.price, t.qty, t.buyer_id, t.seller_id) for t in old.trades] == [
        (t.price, t.qty, t.buyer_id, t.seller_id) for _, t in new.trades
    ]
    expected, actual = old.history_arrays(), new.history_arrays("A")
    assert expected.keys() == actual.keys()
    for key in expected:
        np.testing.assert_array_equal(expected[key], actual[key])


# 10. mark_to_market and totals
def test_mark_to_market_and_totals() -> None:
    ex = two_agent_exchange(
        {0: [limit("A", SELL, 110, 3)], 3: [market_order("B", BUY, 4)]},
        {1: [market_order("A", BUY, 3)], 2: [limit("B", SELL, 55, 4)]},
    )
    # No trades yet, so initial prices apply.
    assert ex.mark_to_market("a") == 10_000 + 10 * 100
    assert ex.mark_to_market("b") == 5_000 + 20 * 50

    ex.run(4)
    # a: cash 10000 + 3*110 - 4*55 = 10110; holds 7 A and 4 B.
    # b: cash 5000 - 3*110 + 4*55 = 4890; holds 3 A and 16 B.
    assert (ex.cash("a"), ex.cash("b")) == (10_110, 4_890)
    assert ex.mark_to_market("a") == 10_110 + 7 * 110 + 4 * 55  # 11100
    assert ex.mark_to_market("b") == 4_890 + 3 * 110 + 16 * 55  # 6100
    assert ex.mark_to_market("a", {"A": 200.0, "B": 55.0}) == 11_730
    assert ex.mark_to_market("b", {"A": 200.0}) == 6_370  # B falls back to last trade
    assert ex.totals() == {"cash": 15_000, "shares": {"A": 10, "B": 20}}
