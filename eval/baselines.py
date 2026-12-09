"""Simple baseline traders, evaluated on held-out market seeds.

These set the bar a learned trading model has to beat. Every policy sees only what the
learning agent sees (the 27-number observation) and returns 0 = hold, 1 = buy, 2 = sell.

Seeds follow the project's fixed split (docs/future_work_adversarial.md):
    training 0-999 | validation 1000-1099 | test 2000-2099 (final numbers only)

    python -m eval.baselines --episodes 30
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

from sim.env import BUY, HOLD, SELL, TradingEnv
from sim.money import format_usd

SPLITS = {"validation": 1000, "test": 2000}


# ----- policies: factory(seed) -> function(observation) -> action ----------------
def do_nothing(seed: int) -> Callable[[np.ndarray], int]:
    return lambda obs: HOLD


def random_trader(seed: int, p_trade: float = 1.0) -> Callable[[np.ndarray], int]:
    rng = np.random.default_rng(seed)

    def policy(obs):
        if rng.random() > p_trade:
            return HOLD
        return BUY if rng.random() < 0.5 else SELL

    return policy


def buy_and_hold(seed: int, target: int = 10, max_position: int = 20) -> Callable[[np.ndarray], int]:
    def policy(obs):
        position = obs[TradingEnv.IDX_POSITION] * max_position
        return BUY if position < target else HOLD

    return policy


def trend_rule(seed: int, threshold: float = 0.05) -> Callable[[np.ndarray], int]:
    """Buy after a 20-step rise, sell after a 20-step fall (threshold is in scaled units: 0.05 = 0.5 tick)."""

    def policy(obs):
        r = obs[TradingEnv.IDX_RET_20]
        return BUY if r > threshold else SELL if r < -threshold else HOLD

    return policy


def reversal_rule(seed: int, threshold: float = 0.05) -> Callable[[np.ndarray], int]:
    """The opposite bet: sell after a rise, buy after a fall."""

    def policy(obs):
        r = obs[TradingEnv.IDX_RET_20]
        return SELL if r > threshold else BUY if r < -threshold else HOLD

    return policy


POLICIES: Dict[str, Callable] = {
    "do nothing": do_nothing,
    "random trader": random_trader,
    "buy and hold (10 shares)": buy_and_hold,
    "trend rule": trend_rule,
    "reversal rule": reversal_rule,
}


# ----- evaluation ----------------------------------------------------------------
def run_episode(env: TradingEnv, policy: Callable, seed: int):
    obs, _ = env.reset(seed=seed)
    total, traded, done = 0.0, 0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        total += reward
        traded += info["traded"]
        done = terminated or truncated
    return total, traded


def evaluate(policy_factory: Callable, env: TradingEnv, seeds: List[int]) -> Dict[str, float]:
    rewards, traded = [], []
    for seed in seeds:
        total, n = run_episode(env, policy_factory(seed), seed)
        rewards.append(total)
        traded.append(n)
    rewards = np.asarray(rewards)
    n = len(rewards)
    std = float(rewards.std(ddof=1)) if n > 1 else 0.0
    return {
        "episodes": n,
        "mean_dollars": float(rewards.mean()),
        "ci95_dollars": 1.96 * std / np.sqrt(n) if n > 1 else float("nan"),
        "std_dollars": std,
        "share_positive": float((rewards > 0).mean()),
        "mean_shares_traded": float(np.mean(traded)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline traders on held-out seeds.")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--steps", type=int, default=500, help="steps per episode")
    parser.add_argument("--split", choices=list(SPLITS), default="validation",
                        help="use 'test' only for final numbers")
    parser.add_argument("--fee", type=float, default=0.5, help="trading fee in ticks per share")
    parser.add_argument("--csv", type=str, default=None, help="optional path to save the table")
    args = parser.parse_args()

    env = TradingEnv(episode_steps=args.steps, fee_ticks=args.fee)
    seeds = [SPLITS[args.split] + i for i in range(args.episodes)]
    print(f"{args.episodes} episodes x {args.steps} steps on {args.split} seeds "
          f"{seeds[0]}-{seeds[-1]}, fee {args.fee} tick/share = ${args.fee * 0.01:.3f}/share\n")
    print(f"{'policy':<26}{'mean profit':>14}{'95% CI (+/-)':>14}{'episodes > $0':>15}{'shares traded':>15}")
    rows = []
    for name, factory in POLICIES.items():
        r = evaluate(factory, env, seeds)
        rows.append({"policy": name, **r})
        print(f"{name:<26}{format_usd(r['mean_dollars']):>14}"
              f"{format_usd(r['ci95_dollars']):>14}"
              f"{r['share_positive']:>14.0%} {r['mean_shares_traded']:>14.0f}")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\ntable saved to {args.csv}")


if __name__ == "__main__":
    main()
