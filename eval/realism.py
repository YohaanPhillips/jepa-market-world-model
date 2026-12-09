"""Realism checks: does the simulated market show the basic "stylized facts" of real markets?

Pass marks are fixed HERE, before any results are looked at, so the target cannot drift to fit
the answer:

  1. FAT TAILS            excess kurtosis of 10-step returns   >= MIN_EXCESS_KURTOSIS
  2. VOLATILITY CLUSTERING mean autocorrelation of |returns|, lags 1-5  >= MIN_ABS_ACF
  3. NO EASY PATTERN      |autocorrelation of returns at lag 1|  <= MAX_RET_ACF

Returns are measured over non-overlapping windows of several steps because one-step moves are
too coarse when prices move in whole ticks. Each statistic is computed per seed and then
summarised across seeds (mean and standard deviation).

    python -m eval.realism            # 12 seeds (100-111) x 8000 steps: the validation run in the docs
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from sim.builders import NOISE_ONLY, PRESETS, MarketConfig, build_market

MIN_EXCESS_KURTOSIS = 1.0
MIN_ABS_ACF = 0.05
MAX_RET_ACF = 0.10


# ----- statistics -----------------------------------------------------------
def forward_fill(x: np.ndarray) -> np.ndarray:
    """Replace NaN with the last valid value before it (leading NaNs are dropped)."""
    x = np.asarray(x, dtype=float)
    valid = ~np.isnan(x)
    if not valid.any():
        return x[:0]
    idx = np.where(valid, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    filled = x[idx]
    first = int(np.argmax(valid))
    return filled[first:]


def window_returns(mid: np.ndarray, window: int = 10) -> np.ndarray:
    """Log returns of the mid price over non-overlapping windows of `window` steps."""
    prices = forward_fill(mid)[::window]
    prices = prices[prices > 0]
    return np.diff(np.log(prices))


def excess_kurtosis(x: np.ndarray) -> float:
    """0 for a normal (bell curve) distribution; larger means fatter tails."""
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    m2 = np.mean(d**2)
    if m2 == 0:
        return float("nan")
    return float(np.mean(d**4) / m2**2 - 3.0)


def autocorr(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=float)
    if lag >= len(x) - 1:
        return float("nan")
    d = x - x.mean()
    denom = np.sum(d**2)
    if denom == 0:
        return float("nan")
    return float(np.sum(d[:-lag] * d[lag:]) / denom)


def mean_abs_acf(returns: np.ndarray, max_lag: int = 5) -> float:
    return float(np.nanmean([autocorr(np.abs(returns), k) for k in range(1, max_lag + 1)]))


def realism_summary(history: Dict[str, np.ndarray], window: int = 10) -> Dict[str, float]:
    r = window_returns(history["mid"], window)
    return {
        "n_returns": float(len(r)),
        "return_std": float(np.std(r)),
        "excess_kurtosis": excess_kurtosis(r),
        "abs_acf_1_5": mean_abs_acf(r),
        "ret_acf_lag1": autocorr(r, 1),
    }


# ----- experiments ----------------------------------------------------------
def run_preset(cfg: MarketConfig, seeds: List[int], steps: int, window: int = 10):
    rows, all_returns = [], []
    for seed in seeds:
        market = build_market(seed, cfg)
        market.run(steps)
        h = market.history_arrays()
        rows.append(realism_summary(h, window))
        all_returns.append(window_returns(h["mid"], window))
    return rows, all_returns


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for key in rows[0]:
        vals = np.array([r[key] for r in rows], dtype=float)
        out[key] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals))}
    return out


def verdict(agg: Dict[str, Dict[str, float]]) -> Dict[str, bool]:
    return {
        "fat tails": agg["excess_kurtosis"]["mean"] >= MIN_EXCESS_KURTOSIS,
        "volatility clustering": agg["abs_acf_1_5"]["mean"] >= MIN_ABS_ACF,
        "no easy pattern in returns": abs(agg["ret_acf_lag1"]["mean"]) <= MAX_RET_ACF,
    }


def plot_realism(returns_by_name: Dict[str, List[np.ndarray]], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, rets in returns_by_name.items():
        z = np.concatenate([(r - r.mean()) / r.std() for r in rets if r.std() > 0])
        axes[0].hist(z, bins=60, range=(-8, 8), density=True, histtype="step", label=name, lw=1.5)
        lags = range(1, 11)
        acf = [np.nanmean([autocorr(np.abs(r), k) for r in rets]) for k in lags]
        axes[1].plot(list(lags), acf, marker="o", label=name)
    grid = np.linspace(-8, 8, 400)
    axes[0].plot(grid, np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi), "k--", lw=1, label="normal (bell curve)")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-5, 1)
    axes[0].set_title("Size of price moves (log scale): fat tails sit above the dashed line")
    axes[0].set_xlabel("standardised 10-step return")
    axes[0].legend(fontsize=8)
    axes[1].axhline(MIN_ABS_ACF, color="gray", ls=":", label=f"pass mark ({MIN_ABS_ACF})")
    axes[1].set_title("Volatility clustering: autocorrelation of |returns|")
    axes[1].set_xlabel("lag (10-step windows)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Realism checks: control (noise only) vs a chosen market.")
    parser.add_argument("--market", choices=list(PRESETS), default="structured")
    parser.add_argument("--seeds", type=int, default=12, help="how many seeds")
    parser.add_argument("--first-seed", type=int, default=100, help="first seed (100-111 = validation run in the docs)")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--out", type=str, default="outputs/realism.png")
    args = parser.parse_args()

    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    results, returns = {}, {}
    for name, cfg in [("control (noise only)", NOISE_ONLY), (args.market, PRESETS[args.market])]:
        rows, rets = run_preset(cfg, seeds, args.steps, args.window)
        results[name], returns[name] = aggregate(rows), rets
    plot_realism(returns, args.out)

    print(f"{args.seeds} seeds ({seeds[0]}-{seeds[-1]}) x {args.steps} steps, returns over {args.window}-step windows\n")
    header = f"{'market':<24}{'excess kurtosis':>18}{'|ret| autocorr':>16}{'ret autocorr(1)':>17}"
    print(header)
    for name, agg in results.items():
        k, a, c = agg["excess_kurtosis"], agg["abs_acf_1_5"], agg["ret_acf_lag1"]
        print(f"{name:<24}{k['mean']:>9.2f} ±{k['std']:<6.2f}{a['mean']:>8.3f} ±{a['std']:<6.3f}{c['mean']:>9.3f} ±{c['std']:<6.3f}")
    print(f"\npass marks: kurtosis >= {MIN_EXCESS_KURTOSIS}, |ret| autocorr >= {MIN_ABS_ACF}, |ret autocorr(1)| <= {MAX_RET_ACF}")
    for name, agg in results.items():
        v = verdict(agg)
        print(f"{name:<24}" + ", ".join(f"{k}: {'PASS' if ok else 'FAIL'}" for k, ok in v.items()))
    print(f"\nplot saved to {args.out}")


if __name__ == "__main__":
    main()
