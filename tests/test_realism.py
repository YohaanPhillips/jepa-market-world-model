"""The realism statistics, checked on data where the right answer is known."""
import numpy as np
import pytest

from eval.realism import (MAX_RET_ACF, MIN_ABS_ACF, MIN_EXCESS_KURTOSIS, autocorr, excess_kurtosis,
                          forward_fill, mean_abs_acf, verdict, window_returns)


def test_kurtosis_is_about_zero_for_normal_data_and_large_for_fat_tails():
    rng = np.random.default_rng(0)
    assert abs(excess_kurtosis(rng.normal(size=200_000))) < 0.1
    assert excess_kurtosis(rng.standard_t(df=5, size=200_000)) > 3.0  # theory says 6


def test_autocorrelation_recovers_a_known_ar1_coefficient():
    rng = np.random.default_rng(1)
    x = np.zeros(60_000)
    eps = rng.normal(size=len(x))
    for t in range(1, len(x)):
        x[t] = 0.6 * x[t - 1] + eps[t]
    assert autocorr(x, 1) == pytest.approx(0.6, abs=0.03)
    assert autocorr(x, 2) == pytest.approx(0.36, abs=0.04)


def test_clustered_volatility_shows_up_in_abs_autocorrelation_but_plain_noise_does_not():
    rng = np.random.default_rng(2)
    plain = rng.normal(size=20_000)
    regimes = np.repeat(rng.choice([0.5, 3.0], size=400), 50)  # calm and wild stretches
    clustered = rng.normal(size=len(regimes)) * regimes
    assert mean_abs_acf(plain) < 0.03
    assert mean_abs_acf(clustered) > 0.2
    assert abs(autocorr(clustered, 1)) < 0.05  # the direction stays unpredictable


def test_forward_fill_and_window_returns():
    filled = forward_fill(np.array([np.nan, 5.0, np.nan, np.nan, 7.0]))
    np.testing.assert_array_equal(filled, [5.0, 5.0, 5.0, 7.0])
    assert forward_fill(np.array([np.nan, np.nan])).size == 0
    returns = window_returns(np.array([100.0, 1, 1, 1, 110.0, 1, 1, 1, 121.0]), window=4)
    np.testing.assert_allclose(returns, [np.log(1.1), np.log(1.1)], atol=1e-6)


def test_verdict_applies_the_pre_set_pass_marks():
    good = {"excess_kurtosis": {"mean": MIN_EXCESS_KURTOSIS + 0.1}, "abs_acf_1_5": {"mean": MIN_ABS_ACF + 0.01},
            "ret_acf_lag1": {"mean": MAX_RET_ACF - 0.01}}
    assert all(verdict(good).values())
    bad = {"excess_kurtosis": {"mean": 0.0}, "abs_acf_1_5": {"mean": 0.0}, "ret_acf_lag1": {"mean": -0.3}}
    assert not any(verdict(bad).values())
