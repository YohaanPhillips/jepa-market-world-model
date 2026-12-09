"""A single-asset limit order book with price-time priority matching.

Conventions
-----------
* Prices are integers (ticks) and quantities are integers (shares). No floats in the
  matching logic, so there are no rounding surprises.
* A trade always happens at the price of the RESTING (maker) order.
* Market orders are "immediate or cancel": whatever cannot be filled is discarded.
* Self-trades are allowed (a trader can match against its own resting order). This is a
  simplification; it never creates or destroys cash or shares.
"""
from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Set, Tuple

from sim.models import BUY, SELL


@dataclass
class Order:
    order_id: int
    trader_id: str
    side: str
    price: int
    qty: int  # remaining quantity
    seq: int  # arrival sequence number; lower = arrived earlier


@dataclass(frozen=True)
class Trade:
    seq: int
    price: int
    qty: int
    buyer_id: str
    seller_id: str
    aggressor_side: str
    maker_order_id: int
    taker_order_id: int


class OrderBook:
    def __init__(self) -> None:
        self._bids: Dict[int, Deque[Order]] = {}  # price -> FIFO queue
        self._asks: Dict[int, Deque[Order]] = {}
        self._bid_prices: List[int] = []  # ascending; best bid is the LAST element
        self._ask_prices: List[int] = []  # ascending; best ask is the FIRST element
        self._bid_qty: Dict[int, int] = {}  # price -> total resting quantity (kept in sync)
        self._ask_qty: Dict[int, int] = {}
        self._orders: Dict[int, Order] = {}  # resting orders by id
        self._by_trader: Dict[str, Set[int]] = {}
        self._next_order_id = 1
        self._next_seq = 1
        self._next_trade_seq = 1

    # ----- read-only views -------------------------------------------------
    def best_bid(self) -> Optional[int]:
        return self._bid_prices[-1] if self._bid_prices else None

    def best_ask(self) -> Optional[int]:
        return self._ask_prices[0] if self._ask_prices else None

    def mid(self) -> Optional[float]:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return (bid + ask) / 2

    def spread(self) -> Optional[int]:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return ask - bid

    def depth(self, side: str, levels: int = 5) -> Tuple[Tuple[int, int], ...]:
        """Top `levels` price levels as (price, total_qty), best price first."""
        if side == BUY:
            prices = reversed(self._bid_prices)
            qty = self._bid_qty
        elif side == SELL:
            prices = iter(self._ask_prices)
            qty = self._ask_qty
        else:
            raise ValueError(f"bad side: {side!r}")
        out = []
        for price in prices:
            out.append((price, qty[price]))
            if len(out) == levels:
                break
        return tuple(out)

    def get_order(self, order_id: int) -> Optional[Order]:
        return self._orders.get(order_id)

    def open_orders_of(self, trader_id: str) -> List[int]:
        return sorted(self._by_trader.get(trader_id, ()))

    def is_crossed(self) -> bool:
        bid, ask = self.best_bid(), self.best_ask()
        return bid is not None and ask is not None and bid >= ask

    # ----- order entry -----------------------------------------------------
    def submit_limit(self, trader_id: str, side: str, price: int, qty: int) -> Tuple[int, List[Trade]]:
        self._validate(side, qty)
        if not isinstance(price, int) or price <= 0:
            raise ValueError(f"price must be a positive int, got {price!r}")
        order = self._new_order(trader_id, side, price, qty)
        trades = self._match(order, limit_price=price)
        if order.qty > 0:
            self._rest(order)
        return order.order_id, trades

    def submit_market(self, trader_id: str, side: str, qty: int) -> Tuple[int, List[Trade]]:
        self._validate(side, qty)
        order = self._new_order(trader_id, side, 0, qty)
        trades = self._match(order, limit_price=None)
        return order.order_id, trades  # any unfilled remainder is discarded

    def cancel(self, order_id: int) -> bool:
        """Remove a resting order. Returns False if it is unknown, filled or already cancelled."""
        order = self._orders.get(order_id)
        if order is None:
            return False
        book = self._bids if order.side == BUY else self._asks
        level = book[order.price]
        level.remove(order)
        (self._bid_qty if order.side == BUY else self._ask_qty)[order.price] -= order.qty
        if not level:
            self._remove_level(order.side, order.price)
        self._forget(order)
        return True

    # ----- internals -------------------------------------------------------
    @staticmethod
    def _validate(side: str, qty: int) -> None:
        if side not in (BUY, SELL):
            raise ValueError(f"bad side: {side!r}")
        if not isinstance(qty, int) or qty <= 0:
            raise ValueError(f"qty must be a positive int, got {qty!r}")

    def _new_order(self, trader_id: str, side: str, price: int, qty: int) -> Order:
        order = Order(self._next_order_id, trader_id, side, price, qty, self._next_seq)
        self._next_order_id += 1
        self._next_seq += 1
        return order

    def _match(self, taker: Order, limit_price: Optional[int]) -> List[Trade]:
        trades: List[Trade] = []
        taker_is_buy = taker.side == BUY
        book = self._asks if taker_is_buy else self._bids
        maker_side = SELL if taker_is_buy else BUY
        while taker.qty > 0:
            best = self.best_ask() if taker_is_buy else self.best_bid()
            if best is None:
                break
            if limit_price is not None:
                if taker_is_buy and best > limit_price:
                    break
                if not taker_is_buy and best < limit_price:
                    break
            level = book[best]
            maker = level[0]  # earliest order at the best price (time priority)
            fill = min(taker.qty, maker.qty)
            buyer, seller = (taker.trader_id, maker.trader_id) if taker_is_buy else (maker.trader_id, taker.trader_id)
            trades.append(
                Trade(self._next_trade_seq, maker.price, fill, buyer, seller, taker.side, maker.order_id, taker.order_id)
            )
            self._next_trade_seq += 1
            taker.qty -= fill
            maker.qty -= fill
            level_qty = self._ask_qty if taker_is_buy else self._bid_qty
            level_qty[best] -= fill
            if maker.qty == 0:
                level.popleft()
                self._forget(maker)
                if not level:
                    self._remove_level(maker_side, best)
        return trades

    def _rest(self, order: Order) -> None:
        book = self._bids if order.side == BUY else self._asks
        prices = self._bid_prices if order.side == BUY else self._ask_prices
        if order.price not in book:
            book[order.price] = deque()
            insort(prices, order.price)
        book[order.price].append(order)
        level_qty = self._bid_qty if order.side == BUY else self._ask_qty
        level_qty[order.price] = level_qty.get(order.price, 0) + order.qty
        self._orders[order.order_id] = order
        self._by_trader.setdefault(order.trader_id, set()).add(order.order_id)

    def _remove_level(self, side: str, price: int) -> None:
        book = self._bids if side == BUY else self._asks
        prices = self._bid_prices if side == BUY else self._ask_prices
        del book[price]
        del (self._bid_qty if side == BUY else self._ask_qty)[price]
        prices.pop(bisect_left(prices, price))

    def _forget(self, order: Order) -> None:
        self._orders.pop(order.order_id, None)
        ids = self._by_trader.get(order.trader_id)
        if ids is not None:
            ids.discard(order.order_id)
