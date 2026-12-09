"""The order book keeps a running total of quantity per price level. It must always agree with
adding the resting orders up from scratch."""
import random

import pytest

from sim.orderbook import OrderBook


def brute_force_depth(book: OrderBook, side: str, levels: int):
    levels_dict = book._bids if side == "buy" else book._asks
    prices = sorted(levels_dict, reverse=(side == "buy"))
    return tuple((p, sum(o.qty for o in levels_dict[p])) for p in prices[:levels])


@pytest.mark.parametrize("seed", range(15))
def test_cached_depth_matches_brute_force_under_random_operations(seed):
    rng = random.Random(seed)
    book = OrderBook()
    live = []
    for _ in range(600):
        action = rng.choice(["limit", "limit", "limit", "market", "cancel"])
        side = rng.choice(["buy", "sell"])
        if action == "limit":
            oid, _ = book.submit_limit("t%d" % rng.randint(0, 5), side, rng.randint(95, 105), rng.randint(1, 9))
            live.append(oid)
        elif action == "market":
            book.submit_market("t%d" % rng.randint(0, 5), side, rng.randint(1, 15))
        elif live:
            book.cancel(live.pop(rng.randrange(len(live))))
        for s in ("buy", "sell"):
            assert book.depth(s, 5) == brute_force_depth(book, s, 5)
