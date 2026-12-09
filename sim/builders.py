"""Ready-made market recipes, so every script builds the same market the same way."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from agents.market_maker import MarketMaker
from agents.noise_trader import NoiseTrader
from agents.trend_follower import TrendFollower
from sim.market import Market


@dataclass(frozen=True)
class MarketConfig:
    n_noise: int = 50
    n_trend: int = 0
    n_makers: int = 0


# The Week 1 market: noise traders only (a random walk). Kept so Week 1 results stay reproducible.
NOISE_ONLY = MarketConfig(n_noise=50, n_trend=0, n_makers=0)
# The Week 2 market: noise traders, trend followers and a market maker. The mix was chosen with
# the realism checks (see docs/simulator_design.md): more trend followers give fatter tails and
# volatility clustering but also strong momentum; fewer give a market that is too plain.
STRUCTURED = MarketConfig(n_noise=40, n_trend=3, n_makers=1)

PRESETS = {"noise": NOISE_ONLY, "structured": STRUCTURED}


def build_agents(cfg: MarketConfig) -> List:
    agents: List = [NoiseTrader(f"noise_{i:03d}") for i in range(cfg.n_noise)]
    agents += [TrendFollower(f"trend_{i:03d}") for i in range(cfg.n_trend)]
    # Two makers get slightly different quote widths so the book has depth at several prices.
    agents += [MarketMaker(f"maker_{i:03d}", half_spread=2.0 + i, quote_size=5) for i in range(cfg.n_makers)]
    return agents


def build_market(seed: int, cfg: MarketConfig = STRUCTURED, extra_agents: Sequence = ()) -> Market:
    return Market(build_agents(cfg) + list(extra_agents), seed=seed)
