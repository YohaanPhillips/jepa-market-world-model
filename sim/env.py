"""A Gymnasium environment: one learning agent trades in the simulated market.

What the agent sees (27 numbers, all public market data plus its own position):
    5 bid levels and 5 ask levels, each as (price relative to the middle price, size),
    the spread, the order imbalance, recent price changes (1, 5, 20 steps),
    its own position, and the fraction of the episode left.
Actions (discrete):  0 = hold,  1 = buy 1 share at the market,  2 = sell 1 share at the market
Reward (in DOLLARS): the change in the agent's mark-to-market wealth over the step, minus the
    trading fee. Wealth only counts the agent's own trading (shares bought or sold since the start of
    the episode), so doing nothing always gives exactly $0.00.
Fee: `fee_ticks` per share traded (default 0.5 tick = $0.005 per share). The fee is deducted from the
    reward only; it is not moved between accounts, so cash and shares in the market stay conserved.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agents.external import ExternalAgent
from sim.builders import STRUCTURED, MarketConfig, build_market
from sim.market import Market
from sim.models import Action
from sim.money import ticks_to_dollars

HOLD, BUY, SELL = 0, 1, 2


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    LEVELS = 5
    PRICE_SCALE = 10.0   # price offsets and returns are divided by this many ticks
    SIZE_SCALE = 20.0    # level sizes are divided by this many shares
    # Positions of a few features in the observation vector (used by simple rule-based baselines).
    IDX_SPREAD = 4 * LEVELS
    IDX_IMBALANCE = 4 * LEVELS + 1
    IDX_RET_1, IDX_RET_5, IDX_RET_20 = 4 * LEVELS + 2, 4 * LEVELS + 3, 4 * LEVELS + 4
    IDX_POSITION, IDX_TIME_LEFT = 4 * LEVELS + 5, 4 * LEVELS + 6
    OBS_SIZE = 4 * LEVELS + 7

    def __init__(
        self,
        config: MarketConfig = STRUCTURED,
        episode_steps: int = 500,
        warmup_steps: int = 200,
        fee_ticks: float = 0.5,
        max_position: int = 20,
    ) -> None:
        super().__init__()
        if episode_steps < 1 or warmup_steps < 0 or fee_ticks < 0 or max_position < 1:
            raise ValueError("bad environment settings")
        self.config, self.episode_steps, self.warmup_steps = config, episode_steps, warmup_steps
        self.fee_ticks, self.max_position = fee_ticks, max_position
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(self.OBS_SIZE,), dtype=np.float32)
        self._market: Optional[Market] = None
        self._agent: Optional[ExternalAgent] = None
        self._steps = 0
        self._refs: Deque[float] = deque(maxlen=21)
        self._wealth = 0.0

    # ----- Gymnasium API ---------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        market_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._agent = ExternalAgent("rl_agent")
        self._market = build_market(market_seed, self.config, extra_agents=[self._agent])
        self._refs.clear()
        for _ in range(self.warmup_steps):  # let the book fill and the moving averages settle
            self._market.step()
            self._refs.append(self._market.observe("rl_agent").reference_price)
        if not self._refs:
            self._refs.append(self._market.observe("rl_agent").reference_price)
        self._steps = 0
        self._wealth = self._current_wealth()
        return self._observation(), {"market_seed": market_seed}

    def step(self, action):
        if self._market is None or self._agent is None:
            raise RuntimeError("call reset() before step()")
        action = int(action)
        if action not in (HOLD, BUY, SELL):
            raise ValueError(f"action must be 0, 1 or 2, got {action}")
        position = self._position()
        clipped = False
        if (action == BUY and position >= self.max_position) or (action == SELL and position <= -self.max_position):
            action, clipped = HOLD, True  # the position limit turns the action into a hold
        if action == BUY:
            self._agent.pending = [Action.market("buy", 1)]
        elif action == SELL:
            self._agent.pending = [Action.market("sell", 1)]

        trades_before = len(self._market.trades)
        self._market.step()
        traded = sum(
            t.qty for t in self._market.trades[trades_before:] if "rl_agent" in (t.buyer_id, t.seller_id)
        )
        wealth_after = self._current_wealth()
        fee_ticks = self.fee_ticks * traded
        reward = ticks_to_dollars(wealth_after - self._wealth - fee_ticks)
        self._wealth = wealth_after

        self._steps += 1
        self._refs.append(self._market.observe("rl_agent").reference_price)
        truncated = self._steps >= self.episode_steps
        info = {
            "position": self._position(),
            "traded": traded,
            "fee_dollars": ticks_to_dollars(fee_ticks),
            "clipped": clipped,
            "price_dollars": ticks_to_dollars(self._refs[-1]),
        }
        return self._observation(), float(reward), False, truncated, info

    # ----- helpers ---------------------------------------------------------
    def _position(self) -> int:
        return self._market.observe("rl_agent").my_position

    def _current_wealth(self) -> float:
        """Mark-to-market gain from the agent's own trading since the start, in ticks."""
        m = self._market
        acct = m.accounts["rl_agent"]
        ref = m.observe("rl_agent").reference_price
        return (acct.cash - m.initial_cash) + (acct.shares - m.initial_shares) * ref

    def _observation(self) -> np.ndarray:
        obs = self._market.observe("rl_agent")
        mid = obs.reference_price
        feats = []
        for depth, sign in ((obs.bid_depth, -1.0), (obs.ask_depth, 1.0)):
            for i in range(self.LEVELS):
                if i < len(depth):
                    feats += [(depth[i][0] - mid) / self.PRICE_SCALE, depth[i][1] / self.SIZE_SCALE]
                else:  # missing level: placed 10 ticks away with no size
                    feats += [sign * 1.0, 0.0]
        if obs.best_bid is not None and obs.best_ask is not None:
            spread = (obs.best_ask - obs.best_bid) / self.PRICE_SCALE
        else:
            spread = 1.0
        bid_qty, ask_qty = sum(q for _, q in obs.bid_depth), sum(q for _, q in obs.ask_depth)
        imbalance = (bid_qty - ask_qty) / (bid_qty + ask_qty) if (bid_qty + ask_qty) > 0 else 0.0
        refs = list(self._refs)
        rets = [(mid - refs[max(0, len(refs) - 1 - k)]) / self.PRICE_SCALE for k in (1, 5, 20)]
        feats += [spread, imbalance, *rets, obs.my_position / self.max_position, 1.0 - self._steps / self.episode_steps]
        return np.clip(np.asarray(feats, dtype=np.float32), -10.0, 10.0)
