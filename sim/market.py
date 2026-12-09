"""The market engine: owns the order book, the accounts, the clock and the random seeds.

Each step, every agent acts once, in a random (but seeded) order. All randomness flows from
one seed, so the same seed always reproduces the same day.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from sim.orderbook import OrderBook, Trade
from sim.models import Action, Observation


@dataclass
class Account:
    cash: int
    shares: int


class Market:
    def __init__(
        self,
        agents: Sequence,
        seed: int = 0,
        initial_price: int = 1000,
        initial_cash: int = 1_000_000,
        initial_shares: int = 100,
        depth_levels: int = 5,
    ) -> None:
        ids = [a.agent_id for a in agents]
        if len(set(ids)) != len(ids):
            raise ValueError("agent ids must be unique")
        self.agents = list(agents)
        self.book = OrderBook()
        self.initial_price = initial_price
        self.depth_levels = depth_levels

        children = np.random.SeedSequence(seed).spawn(len(self.agents) + 1)
        self._rng = np.random.default_rng(children[0])  # used only to shuffle the acting order
        self._agent_rngs = [np.random.default_rng(c) for c in children[1:]]

        self.accounts: Dict[str, Account] = {i: Account(initial_cash, initial_shares) for i in ids}
        self.initial_cash = initial_cash
        self.initial_shares = initial_shares
        self.initial_total_cash = initial_cash * len(ids)
        self.initial_total_shares = initial_shares * len(ids)

        self.trades: List[Trade] = []
        self.step_count = 0
        self.last_price: Optional[int] = None
        self._hist: Dict[str, list] = {k: [] for k in ("best_bid", "best_ask", "mid", "last_price", "volume", "n_trades")}

    # ----- running ---------------------------------------------------------
    def run(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self.step()

    def step(self) -> None:
        volume = 0
        n_trades = 0
        for idx in self._rng.permutation(len(self.agents)):
            agent = self.agents[idx]
            obs = self.observe(agent.agent_id)
            for action in agent.act(obs, self._agent_rngs[idx]):
                trades = self._apply(agent.agent_id, action)
                volume += sum(t.qty for t in trades)
                n_trades += len(trades)
        self._record(volume, n_trades)
        self.step_count += 1

    # ----- internals -------------------------------------------------------
    def observe(self, agent_id: str) -> Observation:
        """What `agent_id` can see right now: public market data plus its own orders and position."""
        bid, ask = self.book.best_bid(), self.book.best_ask()
        if bid is not None and ask is not None:
            ref = (bid + ask) / 2
        elif self.last_price is not None:
            ref = self.last_price
        else:
            ref = self.initial_price
        return Observation(
            step=self.step_count,
            reference_price=ref,
            best_bid=bid,
            best_ask=ask,
            last_price=self.last_price,
            bid_depth=self.book.depth("buy", self.depth_levels),
            ask_depth=self.book.depth("sell", self.depth_levels),
            my_open_orders=tuple(self.book.open_orders_of(agent_id)),
            my_position=self.accounts[agent_id].shares - self.initial_shares,
        )

    def _apply(self, agent_id: str, action: Action) -> List[Trade]:
        if action.kind == "limit":
            _, trades = self.book.submit_limit(agent_id, action.side, action.price, action.qty)
        elif action.kind == "market":
            _, trades = self.book.submit_market(agent_id, action.side, action.qty)
        elif action.kind == "cancel":
            order = self.book.get_order(action.order_id)
            # An agent may only cancel its OWN orders. Anything else is silently ignored.
            if order is not None and order.trader_id == agent_id:
                self.book.cancel(action.order_id)
            return []
        else:
            raise ValueError(f"unknown action kind: {action.kind!r}")
        self._settle(trades)
        return trades

    def _settle(self, trades: List[Trade]) -> None:
        for t in trades:
            value = t.price * t.qty
            buyer, seller = self.accounts[t.buyer_id], self.accounts[t.seller_id]
            buyer.cash -= value
            buyer.shares += t.qty
            seller.cash += value
            seller.shares -= t.qty
            self.trades.append(t)
            self.last_price = t.price

    def _record(self, volume: int, n_trades: int) -> None:
        bid, ask = self.book.best_bid(), self.book.best_ask()
        nan = float("nan")
        self._hist["best_bid"].append(nan if bid is None else bid)
        self._hist["best_ask"].append(nan if ask is None else ask)
        self._hist["mid"].append(nan if bid is None or ask is None else (bid + ask) / 2)
        self._hist["last_price"].append(nan if self.last_price is None else self.last_price)
        self._hist["volume"].append(volume)
        self._hist["n_trades"].append(n_trades)

    # ----- results ---------------------------------------------------------
    def history_arrays(self) -> Dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=float) for k, v in self._hist.items()}

    def totals(self) -> Dict[str, int]:
        return {
            "cash": sum(a.cash for a in self.accounts.values()),
            "shares": sum(a.shares for a in self.accounts.values()),
        }

    def mark_to_market(self, agent_id: str, price: Optional[float] = None) -> float:
        """Cash plus shares valued at `price` (default: last trade, else initial price)."""
        if price is None:
            price = self.last_price if self.last_price is not None else self.initial_price
        acct = self.accounts[agent_id]
        return acct.cash + acct.shares * price
