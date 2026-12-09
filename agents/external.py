"""An agent whose actions are chosen from outside (by a reinforcement-learning environment).

The environment puts the next action(s) in `pending`; the market collects them when it is this
agent's turn. If nothing is pending the agent does nothing.
"""
from __future__ import annotations

from typing import List

import numpy as np

from agents.base import Agent
from sim.models import Action, Observation


class ExternalAgent(Agent):
    def __init__(self, agent_id: str = "rl_agent") -> None:
        super().__init__(agent_id)
        self.pending: List[Action] = []

    def act(self, obs: Observation, rng: np.random.Generator) -> List[Action]:
        actions, self.pending = self.pending, []
        return actions
