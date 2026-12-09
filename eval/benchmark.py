"""How fast is the environment? Reinforcement learning needs many steps, so measure early.

    python -m eval.benchmark
"""
import time

import numpy as np

from sim.env import TradingEnv


def main(episodes: int = 5) -> None:
    env = TradingEnv()
    rng = np.random.default_rng(0)
    steps = 0
    start = time.perf_counter()
    for ep in range(episodes):
        env.reset(seed=ep)
        done = False
        while not done:
            _, _, term, trunc, _ = env.step(int(rng.integers(0, 3)))
            steps += 1
            done = term or trunc
    elapsed = time.perf_counter() - start
    rate = steps / elapsed
    print(f"{steps} environment steps in {elapsed:.1f}s = {rate:.0f} steps/second "
          f"(includes {env.warmup_steps} warm-up steps per reset)")
    print(f"=> 1 million training steps would take about {1_000_000 / rate / 60:.0f} minutes on this machine")


if __name__ == "__main__":
    main()
