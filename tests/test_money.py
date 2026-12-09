"""Dollar conversions: 1 tick = $0.01."""
import math

import pytest

from sim.money import dollars_to_ticks, format_dollars, format_usd, ticks_to_dollars


def test_one_tick_is_one_cent():
    assert ticks_to_dollars(1) == pytest.approx(0.01)
    assert ticks_to_dollars(1000) == pytest.approx(10.0)
    assert dollars_to_ticks(10.0) == pytest.approx(1000)


def test_round_trip():
    for ticks in (0, 1, 7.5, 1234, -50):
        assert dollars_to_ticks(ticks_to_dollars(ticks)) == pytest.approx(ticks)


def test_formatting():
    assert format_dollars(1000) == "$10.00"
    assert format_dollars(1234) == "$12.34"
    assert format_dollars(-250) == "-$2.50"
    assert format_dollars(1_000_000) == "$10,000.00"
    assert format_dollars(2.5, 3) == "$0.025"
    assert format_usd(-3.5) == "-$3.50"
    assert format_usd(0.005, 3) == "$0.005"


def test_nan_is_shown_as_not_available():
    assert format_dollars(float("nan")) == "n/a"
    assert format_usd(float("nan")) == "n/a"
    assert not math.isnan(ticks_to_dollars(3))
