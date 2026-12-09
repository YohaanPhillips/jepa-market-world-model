"""Shared types: sides, actions an agent can take, and what an agent can observe."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

BUY = "buy"
SELL = "sell"


@dataclass(frozen=True)
class Action:
    """One thing an agent asks the market to do.

    kind:
      "limit"  -> rest or match at `price` (ticks) for `qty` shares
      "market" -> take whatever liquidity exists for `qty` shares (leftover is discarded)
      "cancel" -> remove one of the agent's own resting orders (`order_id`)
    """

    kind: str
    side: Optional[str] = None
    price: Optional[int] = None
    qty: int = 0
    order_id: Optional[int] = None

    @staticmethod
    def limit(side: str, price: int, qty: int) -> "Action":
        return Action("limit", side=side, price=price, qty=qty)

    @staticmethod
    def market(side: str, qty: int) -> "Action":
        return Action("market", side=side, qty=qty)

    @staticmethod
    def cancel(order_id: int) -> "Action":
        return Action("cancel", order_id=order_id)


@dataclass(frozen=True)
class Observation:
    """What one agent sees just before it acts. Public market data plus its own open orders."""

    step: int
    reference_price: float  # midpoint if both sides exist, else last trade, else initial price
    best_bid: Optional[int]
    best_ask: Optional[int]
    last_price: Optional[int]
    bid_depth: Tuple[Tuple[int, int], ...]  # (price, total qty), best first
    ask_depth: Tuple[Tuple[int, int], ...]
    my_open_orders: Tuple[int, ...]
    my_position: int = 0  # shares held now minus shares at the start (negative = short)
