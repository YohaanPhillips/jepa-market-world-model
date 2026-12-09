"""Money units.

Inside the simulator every price is an integer number of TICKS, and cash is ticks x shares.
That keeps the matching and accounting exact (no floating point rounding).

For humans, one tick is one cent:  1 tick = $0.01
    price 1000 ticks   = $10.00
    spread 2 ticks     = $0.02
    cash 1,000,000     = $10,000.00 (cash is ticks x shares, so it is stored in cents)
    fee 0.5 tick/share = $0.005 per share (half a cent)

Everything shown to a person (plots, printouts, README numbers, reward) is converted to
dollars with the helpers below. The dollar is only a label: the market is artificial and is
not tied to any real currency or exchange.
"""
from __future__ import annotations

import math

TICK_SIZE_DOLLARS = 0.01  # dollars per tick (one cent)


def ticks_to_dollars(ticks: float) -> float:
    return ticks * TICK_SIZE_DOLLARS


def dollars_to_ticks(dollars: float) -> float:
    return dollars / TICK_SIZE_DOLLARS


def format_dollars(ticks: float, decimals: int = 2) -> str:
    """Format an amount given in ticks (or cents of cash) as dollars, e.g. 1234 -> '$12.34'."""
    if ticks is None or (isinstance(ticks, float) and math.isnan(ticks)):
        return "n/a"
    value = ticks_to_dollars(ticks)
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.{decimals}f}"


def format_usd(dollars: float, decimals: int = 2) -> str:
    """Format an amount that is already in dollars, e.g. -3.5 -> '-$3.50'."""
    if dollars is None or (isinstance(dollars, float) and math.isnan(dollars)):
        return "n/a"
    sign = "-" if dollars < 0 else ""
    return f"{sign}${abs(dollars):,.{decimals}f}"
