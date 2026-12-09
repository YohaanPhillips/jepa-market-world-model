"""Run one simulated trading day and plot it.

    python -m sim.run_day --seed 42                       # the Week 1 market (noise traders only)
    python -m sim.run_day --seed 42 --market structured   # the Week 2 market
    python -m sim.run_day --seed 3 --zoom 1000 1300       # also save a zoomed plot
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from eval.plots import plot_day
from sim.builders import PRESETS, MarketConfig
from sim.builders import build_market as build_from_config
from sim.market import Market
from sim.money import TICK_SIZE_DOLLARS, format_dollars


def build_market(seed: int, n_traders: int) -> Market:
    """A noise-trader-only market (the Week 1 market). Kept so earlier results stay reproducible."""
    return build_from_config(seed, MarketConfig(n_noise=n_traders))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one simulated trading day.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--market", choices=list(PRESETS), default="noise",
                        help="which market recipe to use (default: noise, the Week 1 market)")
    parser.add_argument("--traders", type=int, default=None, help="number of noise traders (default depends on --market)")
    parser.add_argument("--out", type=str, default=None, help="where to save the plot")
    parser.add_argument("--dpi", type=int, default=130, help="image sharpness (higher = bigger file)")
    parser.add_argument(
        "--zoom", type=int, nargs=2, metavar=("START", "END"), default=None,
        help="also save a zoomed plot of steps START..END (about 400 steps or fewer shows each trade)",
    )
    args = parser.parse_args()
    if args.zoom is not None and not (0 <= args.zoom[0] < args.zoom[1] <= args.steps):
        parser.error(f"--zoom needs 0 <= START < END <= {args.steps} (the number of steps)")

    cfg = PRESETS[args.market]
    if args.traders is not None:
        cfg = replace(cfg, n_noise=args.traders)
    market = build_from_config(args.seed, cfg)
    market.run(args.steps)

    h = market.history_arrays()
    spread = h["best_ask"] - h["best_bid"]
    out = args.out or f"outputs/day_seed{args.seed}.png"
    title = (f"Simulated day (seed={args.seed}, {args.market} market, {len(market.agents)} traders, "
             f"{args.steps} steps)")
    plot_day(h, out, title=title, dpi=args.dpi)
    zoom_out = None
    if args.zoom is not None:
        start, end = args.zoom
        zoom_out = str(Path(out).with_name(f"{Path(out).stem}_zoom_{start}-{end}.png"))
        plot_day(h, zoom_out, title=f"{title}, zoom on steps {start}-{end}", window=(start, end), dpi=args.dpi)

    totals = market.totals()
    print(f"market             : {args.market} ({len(market.agents)} traders; 1 tick = ${TICK_SIZE_DOLLARS:.2f})")
    print(f"steps run          : {market.step_count}")
    print(f"trades             : {len(market.trades)}")
    print(f"total volume       : {int(h['volume'].sum())} shares")
    print(f"price range (mid)  : {format_dollars(np.nanmin(h['mid']))} to {format_dollars(np.nanmax(h['mid']))}"
          f"  ({np.nanmin(h['mid']):.1f} to {np.nanmax(h['mid']):.1f} ticks)")
    print(f"average spread     : {format_dollars(np.nanmean(spread), 3)}  ({np.nanmean(spread):.2f} ticks)")
    print(f"steps with no quote: {int(np.isnan(h['mid']).sum())}")
    print(f"totals             : cash {format_dollars(totals['cash'])}, {totals['shares']} shares "
          f"(started with {format_dollars(market.initial_total_cash)}, {market.initial_total_shares} shares)")
    print(f"plot saved to      : {out}")
    if zoom_out:
        print(f"zoom plot saved to : {zoom_out}")


if __name__ == "__main__":
    main()
