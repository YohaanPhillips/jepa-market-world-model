"""The Gymnasium trading environment."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from sim.env import BUY, HOLD, SELL, TradingEnv
from sim.money import ticks_to_dollars


@pytest.fixture
def env():
    return TradingEnv(episode_steps=60, warmup_steps=60)


def test_passes_gymnasiums_own_checker():
    check_env(TradingEnv(episode_steps=40, warmup_steps=40), skip_render_check=True)


def test_observation_has_the_right_shape_and_stays_inside_its_bounds(env):
    obs, _ = env.reset(seed=0)
    assert obs.shape == (TradingEnv.OBS_SIZE,) == (27,)
    assert env.observation_space.contains(obs)
    rng = np.random.default_rng(0)
    for _ in range(60):
        obs, *_ = env.step(int(rng.integers(0, 3)))
        assert env.observation_space.contains(obs)


def test_reset_with_the_same_seed_is_reproducible(env):
    o1, _ = env.reset(seed=4)
    o2, _ = env.reset(seed=4)
    np.testing.assert_array_equal(o1, o2)
    actions = [BUY, HOLD, SELL, BUY, BUY, HOLD, SELL]
    r1 = [env.step(a)[1] for a in actions]
    env.reset(seed=4)
    r2 = [env.step(a)[1] for a in actions]
    assert r1 == r2


def test_different_seeds_give_different_markets(env):
    o1, _ = env.reset(seed=1)
    o2, _ = env.reset(seed=2)
    assert not np.array_equal(o1, o2)


def test_doing_nothing_earns_exactly_zero(env):
    env.reset(seed=9)
    assert sum(env.step(HOLD)[1] for _ in range(60)) == 0.0


def test_reward_equals_wealth_change_minus_the_fee_in_dollars(env):
    env.reset(seed=6)
    market = env._market
    rng = np.random.default_rng(3)

    def wealth():
        acct = market.accounts["rl_agent"]
        ref = market.observe("rl_agent").reference_price
        return (acct.cash - market.initial_cash) + (acct.shares - market.initial_shares) * ref

    for _ in range(50):
        w0 = wealth()
        _, reward, _, _, info = env.step(int(rng.integers(0, 3)))
        expected_ticks = (wealth() - w0) - env.fee_ticks * info["traded"]
        assert reward == pytest.approx(ticks_to_dollars(expected_ticks))
        assert info["fee_dollars"] == pytest.approx(ticks_to_dollars(env.fee_ticks * info["traded"]))


def test_fee_is_half_a_tick_per_share_by_default():
    assert TradingEnv().fee_ticks == 0.5


def test_a_higher_fee_gives_a_lower_reward_for_the_same_actions():
    cheap, dear = TradingEnv(episode_steps=40, warmup_steps=40, fee_ticks=0.0), TradingEnv(episode_steps=40, warmup_steps=40, fee_ticks=3.0)
    cheap.reset(seed=2)
    dear.reset(seed=2)
    actions = [BUY, SELL] * 10
    assert sum(cheap.step(a)[1] for a in actions) > sum(dear.step(a)[1] for a in actions)


def test_position_limit_turns_extra_buys_into_holds():
    env = TradingEnv(episode_steps=100, warmup_steps=60, max_position=2)
    env.reset(seed=1)
    clipped_seen = False
    for _ in range(40):
        _, _, _, _, info = env.step(BUY)
        assert info["position"] <= 2
        clipped_seen |= info["clipped"]
    assert clipped_seen


def test_episode_is_truncated_exactly_at_the_step_limit(env):
    env.reset(seed=1)
    for i in range(59):
        _, _, terminated, truncated, _ = env.step(HOLD)
        assert not terminated and not truncated
    _, _, terminated, truncated, _ = env.step(HOLD)
    assert truncated and not terminated


def test_bad_usage_is_rejected(env):
    with pytest.raises(RuntimeError):
        env.step(HOLD)
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step(7)
    with pytest.raises(ValueError):
        TradingEnv(episode_steps=0)


def test_cash_and_shares_stay_conserved_inside_the_environment(env):
    env.reset(seed=3)
    rng = np.random.default_rng(1)
    for _ in range(60):
        env.step(int(rng.integers(0, 3)))
    totals = env._market.totals()
    assert totals["cash"] == env._market.initial_total_cash
    assert totals["shares"] == env._market.initial_total_shares
