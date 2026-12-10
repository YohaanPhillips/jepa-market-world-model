"""A multi-ticker exchange: one order book per ticker, shared cash, one seeded clock.

Each step, every agent acts once, in a random (but seeded) order. Random streams are
spawned exactly as in sim.market.Market, so a one-ticker Exchange reproduces a Market.

There are no margin or short-sale limits (like Market): cash and positions may go negative.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from agents.multi_base import MultiAgent
from sim.exchange_models import MultiObservation, TickerAction, TickerView
from sim.models import BUY, SELL
from sim.orderbook import OrderBook, Trade


def _is_int(value: object) -> bool:
    """True for real ints; bool is rejected."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_keys(name: str, mapping: object, expected: Sequence[str]) -> None:
    """Raise ValueError unless `mapping` is a Mapping with exactly the expected keys."""
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if set(mapping) != set(expected):
        raise ValueError(f"{name} must have exactly the keys {list(expected)}, got {list(mapping)}")


def _check_int(name: str, value: object, minimum: int) -> None:
    """Raise ValueError unless `value` is an int that is at least `minimum`."""
    if not _is_int(value) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")


class Exchange:
    """Owns the order books, the accounts, the clock and the random generators."""

    def __init__(
        self,
        agents: Sequence[MultiAgent],
        tickers: Sequence[str],
        initial_prices: Mapping[str, int],
        initial_cash: Mapping[str, int],
        initial_positions: Mapping[str, Mapping[str, int]],
        seed: int,
        depth_levels: int,
    ) -> None:
        """Validate the inputs and set up empty books and starting accounts."""
        ids = [a.agent_id for a in agents]
        if len(set(ids)) != len(ids):
            raise ValueError("agent ids must be unique")
        if isinstance(tickers, str) or not tickers:
            raise ValueError("tickers must be a non-empty sequence of strings")
        if any(not isinstance(t, str) or not t for t in tickers):
            raise ValueError("every ticker must be a non-empty string")
        if len(set(tickers)) != len(tickers):
            raise ValueError("tickers must be unique")
        _check_keys("initial_prices", initial_prices, tickers)
        for ticker in tickers:
            _check_int(f"initial price of {ticker}", initial_prices[ticker], 1)
        _check_keys("initial_cash", initial_cash, ids)
        for agent_id in ids:
            _check_int(f"initial cash of {agent_id}", initial_cash[agent_id], 0)
        _check_keys("initial_positions", initial_positions, ids)
        for agent_id in ids:
            _check_keys(f"initial_positions[{agent_id}]", initial_positions[agent_id], tickers)
            for ticker in tickers:
                _check_int(f"initial position of {agent_id} in {ticker}", initial_positions[agent_id][ticker], 0)
        _check_int("seed", seed, 0)
        _check_int("depth_levels", depth_levels, 1)

        self._agents = list(agents)
        self._tickers = tuple(tickers)
        self._depth_levels = depth_levels

        children = np.random.SeedSequence(seed).spawn(len(self._agents) + 1)
        self._rng = np.random.default_rng(children[0])  # used only to shuffle the acting order
        self._agent_rngs = [np.random.default_rng(c) for c in children[1:]]

        self._initial_prices = {t: initial_prices[t] for t in self._tickers}
        self._cash = {i: initial_cash[i] for i in ids}
        self._initial_positions = {i: {t: initial_positions[i][t] for t in self._tickers} for i in ids}
        self._positions = {i: dict(p) for i, p in self._initial_positions.items()}

        self._books = {t: OrderBook() for t in self._tickers}
        self._last_price: Dict[str, Optional[int]] = {t: None for t in self._tickers}
        self._last_volume = {t: 0 for t in self._tickers}
        self._trades: List[Tuple[str, Trade]] = []
        self._step_count = 0
        self._hist: Dict[str, Dict[str, List[float]]] = {
            t: {k: [] for k in ("best_bid", "best_ask", "mid", "last_price", "volume", "n_trades")}
            for t in self._tickers
        }

    # ----- read-only views -------------------------------------------------
    @property
    def tickers(self) -> Tuple[str, ...]:
        """Tickers in the order they were given."""
        return self._tickers

    @property
    def step_count(self) -> int:
        """Number of completed steps."""
        return self._step_count

    @property
    def trades(self) -> List[Tuple[str, Trade]]:
        """A copy of all trades so far as (ticker, Trade), in execution order."""
        return list(self._trades)

    def book(self, ticker: str) -> OrderBook:
        """The live order book of `ticker`. Callers must only read from it."""
        self._require_ticker(ticker)
        return self._books[ticker]

    def cash(self, agent_id: str) -> int:
        """Cash held by `agent_id`, in ticks."""
        self._require_agent(agent_id)
        return self._cash[agent_id]

    def position(self, agent_id: str, ticker: str) -> int:
        """Shares of `ticker` held by `agent_id`."""
        self._require_agent(agent_id)
        self._require_ticker(ticker)
        return self._positions[agent_id][ticker]

    def observe(self, agent_id: str) -> MultiObservation:
        """What `agent_id` can see right now across all tickers."""
        self._require_agent(agent_id)
        return MultiObservation(
            step=self._step_count,
            views={t: self._view(agent_id, t) for t in self._tickers},
            cash=self._cash[agent_id],
        )

    # ----- running ---------------------------------------------------------
    def run(self, n_steps: int) -> None:
        """Advance the exchange by `n_steps` steps."""
        _check_int("n_steps", n_steps, 0)
        for _ in range(n_steps):
            self.step()

    def step(self) -> None:
        """Let every agent act once in a shuffled order, then record history."""
        volume = {t: 0 for t in self._tickers}
        n_trades = {t: 0 for t in self._tickers}
        for idx in self._rng.permutation(len(self._agents)):
            agent = self._agents[idx]
            obs = self.observe(agent.agent_id)
            for ticker_action in agent.act(obs, self._agent_rngs[idx]):
                trades = self._apply(agent.agent_id, ticker_action)
                volume[ticker_action.ticker] += sum(t.qty for t in trades)
                n_trades[ticker_action.ticker] += len(trades)
        for ticker in self._tickers:
            self._record(ticker, volume[ticker], n_trades[ticker])
        self._last_volume = volume
        self._step_count += 1

    # ----- results ---------------------------------------------------------
    def totals(self) -> Dict[str, object]:
        """Total cash, and total shares per ticker, over all agents."""
        return {
            "cash": sum(self._cash.values()),
            "shares": {t: sum(p[t] for p in self._positions.values()) for t in self._tickers},
        }

    def mark_to_market(self, agent_id: str, prices: Optional[Mapping[str, float]] = None) -> float:
        """Cash plus positions valued at `prices`.

        A ticker missing from `prices` uses its last trade price, else its initial price.
        """
        self._require_agent(agent_id)
        overrides = {} if prices is None else prices
        for ticker in overrides:
            self._require_ticker(ticker)
        value = self._cash[agent_id]
        for ticker in self._tickers:
            if ticker in overrides:
                price = overrides[ticker]
            else:
                last = self._last_price[ticker]
                price = self._initial_prices[ticker] if last is None else last
            value += self._positions[agent_id][ticker] * price
        return value

    def history_arrays(self, ticker: str) -> Dict[str, np.ndarray]:
        """Per-step history of `ticker`; NaN where a side or price does not exist."""
        self._require_ticker(ticker)
        return {k: np.asarray(v, dtype=float) for k, v in self._hist[ticker].items()}

    # ----- internals -------------------------------------------------------
    def _require_ticker(self, ticker: str) -> None:
        if ticker not in self._tickers:
            raise ValueError(f"unknown ticker: {ticker!r}")

    def _require_agent(self, agent_id: str) -> None:
        if agent_id not in self._cash:
            raise ValueError(f"unknown agent id: {agent_id!r}")

    def _view(self, agent_id: str, ticker: str) -> TickerView:
        book = self._books[ticker]
        bid, ask = book.best_bid(), book.best_ask()
        last = self._last_price[ticker]
        if bid is not None and ask is not None:
            ref = (bid + ask) / 2
        elif last is not None:
            ref = last
        else:
            ref = self._initial_prices[ticker]
        return TickerView(
            ticker=ticker,
            reference_price=ref,
            best_bid=bid,
            best_ask=ask,
            last_price=last,
            bid_depth=book.depth(BUY, self._depth_levels),
            ask_depth=book.depth(SELL, self._depth_levels),
            my_open_orders=tuple(book.open_orders_of(agent_id)),
            my_position=self._positions[agent_id][ticker] - self._initial_positions[agent_id][ticker],
            last_step_volume=self._last_volume[ticker],
        )

    def _apply(self, agent_id: str, ticker_action: TickerAction) -> List[Trade]:
        ticker, action = ticker_action.ticker, ticker_action.action
        self._require_ticker(ticker)
        book = self._books[ticker]
        if action.kind == "limit":
            _, trades = book.submit_limit(agent_id, action.side, action.price, action.qty)
        elif action.kind == "market":
            _, trades = book.submit_market(agent_id, action.side, action.qty)
        elif action.kind == "cancel":
            order = book.get_order(action.order_id)
            # Ids are only unique within one book, so ownership is checked in this book only.
            if order is not None and order.trader_id == agent_id:
                book.cancel(action.order_id)
            return []
        else:
            raise ValueError(f"unknown action kind: {action.kind!r}")
        self._settle(ticker, trades)
        return trades

    def _settle(self, ticker: str, trades: List[Trade]) -> None:
        for t in trades:
            value = t.price * t.qty
            self._cash[t.buyer_id] -= value
            self._positions[t.buyer_id][ticker] += t.qty
            self._cash[t.seller_id] += value
            self._positions[t.seller_id][ticker] -= t.qty
            self._trades.append((ticker, t))
            self._last_price[ticker] = t.price

    def _record(self, ticker: str, volume: int, n_trades: int) -> None:
        book, hist = self._books[ticker], self._hist[ticker]
        bid, ask = book.best_bid(), book.best_ask()
        last = self._last_price[ticker]
        nan = float("nan")
        hist["best_bid"].append(nan if bid is None else bid)
        hist["best_ask"].append(nan if ask is None else ask)
        hist["mid"].append(nan if bid is None or ask is None else (bid + ask) / 2)
        hist["last_price"].append(nan if last is None else last)
        hist["volume"].append(volume)
        hist["n_trades"].append(n_trades)
