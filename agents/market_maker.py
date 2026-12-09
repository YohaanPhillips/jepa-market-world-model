"""A market maker: keeps a buy quote and a sell quote in the book around the current price.

It earns the spread when both quotes get hit, and it protects itself from piling up one-sided
stock with two safeguards:
  * SKEW   - when it holds too much stock it lowers both quotes (and raises them when short),
             so it is more likely to sell than buy and drifts back towards zero.
  * LIMIT  - at the inventory limit it stops quoting on the side that would add to the position.
Quotes are always kept within `max_distance` of the reference price. Each step it cancels its old
quotes and posts fresh ones.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from agents.base import Agent
from sim.models import Action, Observation


class MarketMaker(Agent):
    def __init__(
        self,
        agent_id: str,
        half_spread: float = 2.0,    # ticks from the reference price to each quote
        quote_size: int = 5,         # shares per quote
        max_inventory: int = 60,     # never quote to add to a position beyond this (shares)
        skew_per_share: float = 0.05,  # ticks of price shift per share of inventory
        max_distance: float = 12.0,  # quotes never go further than this from the reference price
    ) -> None:
        super().__init__(agent_id)
        if half_spread <= 0 or quote_size < 1 or max_inventory < 1 or max_distance < half_spread:
            raise ValueError("bad market maker settings")
        self.half_spread, self.quote_size = half_spread, quote_size
        self.max_inventory, self.skew_per_share, self.max_distance = max_inventory, skew_per_share, max_distance

    def act(self, obs: Observation, rng: np.random.Generator) -> List[Action]:
        actions: List[Action] = [Action.cancel(oid) for oid in obs.my_open_orders]
        ref = obs.reference_price
        shift = -self.skew_per_share * obs.my_position
        lo, hi = ref - self.max_distance, ref + self.max_distance
        # Both quotes are kept within max_distance of the reference price (up to whole-tick rounding).
        bid = math.floor(min(max(ref - self.half_spread + shift, lo), hi))
        ask = math.ceil(min(max(ref + self.half_spread + shift, lo), hi))
        if ask <= bid:  # the quotes must never touch or cross each other
            if bid + 1 <= hi:
                ask = bid + 1
            else:
                bid = ask - 1
        if obs.my_position < self.max_inventory and bid >= 1:
            actions.append(Action.limit("buy", bid, self.quote_size))
        if obs.my_position > -self.max_inventory:
            actions.append(Action.limit("sell", max(ask, 1), self.quote_size))
        return actions
