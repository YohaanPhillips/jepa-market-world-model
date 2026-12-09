"""A trend follower: buys when the price has been rising, sells when it has been falling.

It compares a short and a long moving average of the reference price. When the short average
is clearly above the long one it buys at the market, when clearly below it sells. It keeps its
own position within a limit.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, List

import numpy as np

from agents.base import Agent
from sim.models import Action, Observation


class TrendFollower(Agent):
    def __init__(
        self,
        agent_id: str,
        short_window: int = 10,
        long_window: int = 50,
        threshold: float = 1.0,   # ticks the averages must differ by before acting
        p_act: float = 0.3,       # chance of acting on any step when a signal is present
        max_qty: int = 3,
        max_position: int = 30,
    ) -> None:
        super().__init__(agent_id)
        if not (1 <= short_window < long_window):
            raise ValueError("need 1 <= short_window < long_window")
        self.short_window, self.long_window = short_window, long_window
        self.threshold, self.p_act, self.max_qty, self.max_position = threshold, p_act, max_qty, max_position
        self._prices: Deque[float] = deque(maxlen=long_window)

    def act(self, obs: Observation, rng: np.random.Generator) -> List[Action]:
        self._prices.append(obs.reference_price)
        if len(self._prices) < self.long_window:
            return []
        prices = np.fromiter(self._prices, dtype=float)
        signal = prices[-self.short_window:].mean() - prices.mean()
        if abs(signal) < self.threshold or rng.random() > self.p_act:
            return []
        qty = int(rng.integers(1, self.max_qty + 1))
        if signal > 0 and obs.my_position < self.max_position:
            return [Action.market("buy", qty)]
        if signal < 0 and obs.my_position > -self.max_position:
            return [Action.market("sell", qty)]
        return []
