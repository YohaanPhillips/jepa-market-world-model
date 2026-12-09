"""Baseline traders and the evaluation routine."""
import numpy as np
import pytest

from eval.baselines import (buy_and_hold, do_nothing, evaluate, random_trader, reversal_rule, run_episode,
                            trend_rule)
from sim.env import BUY, HOLD, SELL, TradingEnv


@pytest.fixture
def env():
    return TradingEnv(episode_steps=50, warmup_steps=50)


def obs_with(ret20=0.0, position=0.0):
    obs = np.zeros(TradingEnv.OBS_SIZE, dtype=np.float32)
    obs[TradingEnv.IDX_RET_20] = ret20
    obs[TradingEnv.IDX_POSITION] = position
    return obs


def test_trend_and_reversal_rules_are_opposites():
    t, r = trend_rule(0), reversal_rule(0)
    assert t(obs_with(0.5)) == BUY and r(obs_with(0.5)) == SELL
    assert t(obs_with(-0.5)) == SELL and r(obs_with(-0.5)) == BUY
    assert t(obs_with(0.0)) == HOLD and r(obs_with(0.0)) == HOLD


def test_buy_and_hold_buys_until_the_target_then_holds():
    policy = buy_and_hold(0, target=10, max_position=20)
    assert policy(obs_with(position=0.0)) == BUY
    assert policy(obs_with(position=9 / 20)) == BUY
    assert policy(obs_with(position=10 / 20)) == HOLD


def test_do_nothing_earns_exactly_zero_and_trades_nothing(env):
    total, traded = run_episode(env, do_nothing(0), seed=1)
    assert total == 0.0 and traded == 0


def test_evaluation_is_reproducible(env):
    seeds = [1000, 1001, 1002]
    a = evaluate(random_trader, env, seeds)
    b = evaluate(random_trader, env, seeds)
    assert a == b
    assert a["episodes"] == 3


def test_a_higher_fee_lowers_the_random_traders_profit():
    seeds = [1000, 1001, 1002, 1003]
    cheap = evaluate(random_trader, TradingEnv(episode_steps=50, warmup_steps=50, fee_ticks=0.0), seeds)
    dear = evaluate(random_trader, TradingEnv(episode_steps=50, warmup_steps=50, fee_ticks=5.0), seeds)
    assert dear["mean_dollars"] < cheap["mean_dollars"]
