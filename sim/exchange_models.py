"""Types for the multi-ticker exchange: ticker-tagged actions and per-ticker views."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from sim.models import Action


@dataclass(frozen=True)
class TickerAction:
    """An action addressed to one ticker's order book."""

    ticker: str
    action: Action


@dataclass(frozen=True)
class TickerView:
    """One ticker as seen by one agent just before it acts."""

    ticker: str
    reference_price: float  # midpoint if both sides exist, else last trade, else initial price
    best_bid: Optional[int]
    best_ask: Optional[int]
    last_price: Optional[int]
    bid_depth: Tuple[Tuple[int, int], ...]  # (price, total qty), best first
    ask_depth: Tuple[Tuple[int, int], ...]
    my_open_orders: Tuple[int, ...]
    my_position: int  # shares held now minus the agent's initial shares of this ticker
    last_step_volume: int  # shares traded in this ticker during the previous step


@dataclass(frozen=True)
class MultiObservation:
    """Everything one agent sees: a view of every ticker plus its own cash."""

    step: int
    views: Dict[str, TickerView]  # one entry per ticker, in exchange ticker order
    cash: int  # ticks
