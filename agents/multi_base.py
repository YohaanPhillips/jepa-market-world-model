"""Base class for multi-ticker agents, and an adapter for single-asset agents."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from agents.base import Agent
from sim.exchange_models import MultiObservation, TickerAction
from sim.models import Observation


class MultiAgent(ABC):
    """Anything that trades on a multi-ticker exchange."""

    def __init__(self, agent_id: str) -> None:
        """Store the agent's unique id."""
        self.agent_id = agent_id

    @abstractmethod
    def act(self, obs: MultiObservation, rng: np.random.Generator) -> List[TickerAction]:
        """Look at the exchange and return zero or more ticker actions."""


class SingleAssetAdapter(MultiAgent):
    """Lets one single-asset Agent trade one ticker of a multi-ticker exchange."""

    def __init__(self, agent: Agent, ticker: str) -> None:
        """Wrap `agent` so that it sees and trades only `ticker`."""
        if not isinstance(ticker, str) or not ticker:
            raise ValueError(f"ticker must be a non-empty string, got {ticker!r}")
        super().__init__(agent.agent_id)
        self.agent = agent
        self.ticker = ticker

    def act(self, obs: MultiObservation, rng: np.random.Generator) -> List[TickerAction]:
        """Translate the observation, ask the wrapped agent, and tag its actions."""
        if self.ticker not in obs.views:
            raise ValueError(f"ticker {self.ticker!r} is not in the observation")
        view = obs.views[self.ticker]
        single = Observation(
            step=obs.step,
            reference_price=view.reference_price,
            best_bid=view.best_bid,
            best_ask=view.best_ask,
            last_price=view.last_price,
            bid_depth=view.bid_depth,
            ask_depth=view.ask_depth,
            my_open_orders=view.my_open_orders,
            my_position=view.my_position,
        )
        return [TickerAction(self.ticker, a) for a in self.agent.act(single, rng)]
