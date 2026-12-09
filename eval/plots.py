"""Plot one simulated day: prices, spread and traded volume."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from sim.money import TICK_SIZE_DOLLARS


def plot_day(
    history: Dict[str, np.ndarray],
    path: str,
    title: str = "Simulated trading day",
    window: Optional[Tuple[int, int]] = None,
    dpi: int = 130,
    figsize: Tuple[float, float] = (11, 8),
) -> None:
    """Save a 3-panel plot (price, spread, volume).

    window=(start, end) plots only steps start..end-1. A window of about 400 steps or fewer
    shows each individual trade price as a dot, which a full-day plot cannot.
    """
    n = len(history["mid"])
    start, end = (0, n) if window is None else window
    if not (0 <= start < end <= n):
        raise ValueError(f"window must satisfy 0 <= start < end <= {n}, got {window}")
    h = {k: v[start:end] for k, v in history.items()}
    # Prices are stored in ticks; show them in dollars (1 tick = $0.01).
    for key in ("best_bid", "best_ask", "mid", "last_price"):
        h[key] = h[key] * TICK_SIZE_DOLLARS
    steps = np.arange(start, end)
    zoomed = (end - start) <= 400

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]})

    ax = axes[0]
    ax.fill_between(steps, h["best_bid"], h["best_ask"], color="tab:blue", alpha=0.25, label="bid-ask band")
    ax.plot(steps, h["mid"], color="tab:blue", lw=1.0, label="mid price")
    ax.step(
        steps, h["last_price"], color="tab:orange", lw=0.9, where="post",
        marker="." if zoomed else None, ms=5, label="last trade",
    )
    ax.set_ylabel("price ($)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.2f}"))
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)

    spread = h["best_ask"] - h["best_bid"]
    axes[1].step(steps, spread, color="tab:green", lw=0.8, where="post")
    axes[1].set_ylabel("spread ($)")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.2f}"))

    vol = h["volume"]
    window_len = max(1, min(50, len(vol)))
    smooth = np.convolve(vol, np.ones(window_len) / window_len, mode="same")
    axes[2].bar(steps, vol, color="lightgray", width=1.0)
    axes[2].plot(steps, smooth, color="tab:red", lw=1.0, label=f"{window_len}-step average")
    axes[2].set_ylabel("volume")
    axes[2].set_xlabel("step")
    axes[2].legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
