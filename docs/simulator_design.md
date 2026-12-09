# Simulator design notes (updated Week 2)

## Units and money
- Prices are **integer ticks**; quantities are **integer shares**; cash is ticks x shares. No floating
  point in matching or accounting, so the books balance exactly.
- **1 tick = $0.01** (one cent). Everything shown to a person is in dollars: price 1000 ticks = $10.00,
  a 2-tick spread = $0.02, a starting cash balance of 1,000,000 = $10,000.00. The dollar is only a label:
  the market is artificial and not tied to any real currency or exchange. Conversions live in `sim/money.py`.
- **Trading fee:** 0.5 tick per share = $0.005 per share, charged in the training environment's reward
  (`sim/env.py`). It is not moved between accounts, so cash and shares stay conserved.

## Matching rules
- **Price priority**: better prices match first (highest bid, lowest ask).
- **Time priority**: at the same price, the earlier order matches first.
- A trade happens at the **resting (maker) order's** price.
- **Limit orders** match immediately if they cross; any remainder rests in the book.
- **Market orders** are immediate-or-cancel: any unfilled remainder is discarded and never rests.
- **Cancels** only work on the caller's own resting orders; other requests are ignored.
- The book keeps a running total of quantity per price level (checked against a brute-force sum in tests).

## Time and randomness
Discrete steps. Each step every agent acts once, in a random but seeded order, and sees the book as it is at
that moment. One seed per run: `numpy.random.SeedSequence(seed)` gives the market and every agent its own
random stream, so the same seed gives an identical day (tested).

## Agents
| Agent | What it does |
|---|---|
| Noise trader (Week 1) | Acts at random: passive limit orders near the middle price, occasional market orders and cancels |
| Market maker (Week 2) | Keeps a buy and a sell quote around the middle price. Lowers both quotes when long and raises them when short (skew), stops quoting the side that would add to its position at the inventory limit (60 shares), keeps quotes within 12 ticks of the middle price, re-quotes every step |
| Trend follower (Week 2) | Compares a 10-step and a 50-step moving average of the price. Buys at the market when the short average is clearly above the long one, sells when clearly below, within a 30-share position limit |
| External agent (Week 2) | Does whatever the training environment tells it to; this is the agent a neural network will control |

## The Week 2 market and how its mix was chosen
- **Week 1 market ("noise"):** 50 noise traders. A plain random walk. Kept so Week 1 results reproduce exactly (tested).
- **Week 2 market ("structured"):** 40 noise traders, 3 trend followers, 1 market maker.

The agent mix was chosen with the realism checks below. Twelve mixes were tried in total, so treat the final
choice as tuned, not discovered. "kurt" is excess kurtosis of 10-step returns, "|r| acf" the mean autocorrelation of
absolute returns at lags 1-5, "r acf1" the lag-1 autocorrelation of returns. Marks: F = fat tails,
V = volatility clustering, N = no easy pattern (P pass, F fail, in that order).

Tuning seeds 0-5, 8000 steps:

| Mix (noise + trend + maker) | kurt | \|r\| acf | r acf1 | F V N |
|---|---|---|---|---|
| 40 + 0 + 2 | 0.00 | 0.023 | -0.247 | F F F |
| 40 + 1 + 2 | -0.02 | 0.005 | -0.164 | F F F |
| 40 + 2 + 2 | 0.12 | 0.032 | -0.084 | F F P |
| 40 + 3 + 2 | 0.58 | 0.056 | 0.020 | F P P |
| 40 + 5 + 2 | 1.53 | 0.109 | 0.282 | P P F |
| 40 + 5 + 0 | 15.13 | 0.139 | 0.334 | P P F |
| 40 + 2 + 1 | 1.12 | 0.039 | -0.075 | P F P |
| 40 + 3 + 1 | 1.69 | 0.045 | 0.058 | P F P |
| 40 + 4 + 2 | 1.21 | 0.056 | 0.123 | P P F |
| 40 + 4 + 1 | 3.57 | 0.079 | 0.172 | P P F |
| 30 + 3 + 2 | 2.05 | 0.067 | 0.124 | P P F |

What this showed: the market maker alone leaves the market as plain as the control. Trend followers create both fat
tails and volatility clustering, but also momentum, and the three move together as their number grows. No mix
passed all three marks on the tuning seeds. The three closest mixes were re-checked on fresh validation seeds
100-111 (mean over seeds, +/- one standard deviation across seeds):

| Mix | kurt | \|r\| acf | r acf1 | F V N |
|---|---|---|---|---|
| 40 + 3 + 1 (**chosen**) | 1.62 +/- 1.75 | 0.061 +/- 0.03 | 0.032 +/- 0.05 | P P P |
| 40 + 4 + 2 | 2.84 +/- 3.04 | 0.069 +/- 0.03 | 0.140 +/- 0.05 | P P F |
| 40 + 5 + 2 | 2.55 +/- 1.58 | 0.095 +/- 0.02 | 0.279 +/- 0.04 | P P F |

## Realism checks (`python -m eval.realism`)
The pass marks were fixed in `eval/realism.py` before any results were looked at:
1. Fat tails: excess kurtosis of 10-step returns >= 1.0
2. Volatility clustering: mean autocorrelation of absolute returns, lags 1-5, >= 0.05
3. No easy pattern: |lag-1 autocorrelation of returns| <= 0.10

Result on validation seeds 100-111 (12 seeds x 8000 steps):

| Market | excess kurtosis | \|r\| autocorrelation | return autocorrelation (lag 1) |
|---|---|---|---|
| control (noise only) | 0.69 +/- 1.85 | 0.024 +/- 0.013 | -0.244 +/- 0.032 |
| structured | 1.62 +/- 1.75 | 0.061 +/- 0.031 | 0.032 +/- 0.047 |

**Honest reading:**
- The structured market passes all three marks on the validation seeds, but the margins are small.
- The fat-tail evidence is **weak**: the seed-to-seed spread is as large as the gap to the control. Volatility
  clustering is the clearer difference (0.061 vs 0.024).
- On the tuning seeds the chosen mix scored 0.045 for clustering, below the 0.05 mark. So it is borderline.
- The control market has strong negative return autocorrelation (-0.244), a mean-reversion effect of the
  noise traders' quotes, so it is not a "realistic" baseline either.
- These checks cover three statistics only. They do not show that the market resembles any real one.

## Training environment (`sim/env.py`)
- **Observation (27 numbers):** 5 bid and 5 ask levels (price relative to the middle price, and size), spread,
  order imbalance, price changes over 1, 5 and 20 steps, own position, fraction of the episode left. All public
  market data plus the agent's own position.
- **Actions:** 0 hold, 1 buy 1 share at market, 2 sell 1 share at market. A position limit (20 shares) turns
  extra buys or sells into holds.
- **Reward (dollars):** change in mark-to-market wealth from the agent's own trading, minus the fee. Doing
  nothing earns exactly $0.00 (tested).
- **Episodes:** 200 warm-up steps (so the book and moving averages settle), then 500 steps. Reproducible by seed.
- **Speed:** about 2,000 environment steps per second on the development machine, so 1 million training steps
  take roughly 8 minutes. Measure on your own machine with `python -m eval.benchmark`.

## Seeds
Training 0-999, validation 1000-1099, test 2000-2099 (final numbers only). The market design used seeds 0-5 and
100-111, which lie inside the training range, so the test seeds are untouched.

## Baselines (`python -m eval.baselines`)
30 episodes of 500 steps on validation seeds 1000-1029, fee 0.5 tick per share. Profit per episode, 95%
confidence interval:

| Policy | Mean profit | 95% CI (+/-) | Episodes > $0 | Shares traded |
|---|---|---|---|---|
| do nothing | $0.00 | $0.00 | 0% | 0 |
| random trader | -$6.01 | $0.93 | 3% | 490 |
| buy and hold (10 shares) | -$0.53 | $0.69 | 37% | 10 |
| trend rule (follow 20-step move) | +$2.70 | $1.44 | 70% | 251 |
| reversal rule (bet against it) | -$5.77 | $0.91 | 0% | 282 |

The trend rule profits because **our own trend followers create the momentum it exploits**. That is a
property of this artificial market, not a discovery about real ones. It does give the Week 3 victim an
edge to learn, and it is the bar the victim must beat.

## Simplifications (state these in the README)
One asset, no exchange fees inside the market, no latency, no margin: cash and inventory may go negative.
Self-trades are allowed. Agents act one after another within a step, not simultaneously.

## What the tests guarantee
- Matching follows price-time priority and trades at the maker price; cancelled or filled orders never trade again.
- Cash and shares are conserved across every trade, with every agent type, and inside the environment.
- The book is never crossed.
- The same seed reproduces the same day; different seeds differ. Week 1 results are pinned and unchanged.
- The market maker stays within its inventory limit (plus one quote), keeps quoting on both sides over 95% of the
  time, and its quotes stay within the allowed distance and never cross each other.
- The trend follower buys uptrends, sells downtrends, stays quiet in flat markets and respects its position limit.
- The environment passes Gymnasium's own checker; reward equals wealth change minus fee; the fee behaves as
  specified; the position limit and episode length are enforced.
- The statistics in the realism check recover known answers on synthetic data.
- A noise-only market has no systematic price drift (regression test).

## Bug log
- **Week 1: downward price drift.** The reference price was floored with `//` and prices were truncated, biasing
  every order downward by about half a tick. The price fell from 1000 to about 720 over 5000 steps. Found by
  looking at the plot. Fixed with an exact midpoint and random rounding; covered by a regression test.
- **Week 2: market maker quote clamp.** With a strong inventory skew the maker's quotes were only limited in
  one direction, so a quote could land far outside the allowed distance (1,098 when the limit was 1,006). A new
  test found it. Normal runs never reached such a skew, so the earlier simulations were unaffected (checked:
  identical trade counts before and after). Fixed with a two-sided clamp.
