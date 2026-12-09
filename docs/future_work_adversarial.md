# Threat model (DRAFT v0.2, updated Week 2)

> Draft written before any attacker exists. Refine it in Week 4 and record every change in the changelog at
> the bottom. Changing the rules after seeing results is how projects fool themselves, so keep the history.

## 1. Purpose
Measure how much damage a **budget-limited attacker** can do to a **neural trading model** (the "victim")
inside a **simulated market**, and how much a defence helps.

## 2. Scope and ethics
- **Simulation only.** Nothing in this repository connects to a real exchange, broker, or live market data
  feed, and nothing here should ever be pointed at one. Manipulating real markets is illegal.
- Results describe fragility in *this artificial market*. They are not claims about real markets.
- Prior work exists on attacking trading agents (see the README's Related work). This project does not
  claim to be the first.

## 3. Units
All money is in dollars as a label for an artificial market: **1 tick = $0.01**. The trading fee is **0.5 tick
(= $0.005) per share**, charged against the trader's reward. See `docs/simulator_design.md`.

## 4. The victim
- A neural network that reads public market data (the 27-number observation in `sim/env.py`: top-of-book
  prices and sizes, spread, order imbalance, recent price changes, its own position, time left) and outputs
  hold, buy 1 share or sell 1 share at the market.
- Trained in simulation on training seeds, then **frozen** before any attack is evaluated.
- Must beat the baselines in `docs/simulator_design.md` and be profitable **after the fee** on held-out
  simulated days, with no attacker present, before any attack result is reported (section 9).

## 5. The attacker: what it CAN do
- Submit limit orders, market orders, and cancellations through the **same interface as every other trader**,
  and nothing else.
- Observe the same **public** information any trader sees: the order book and the trade tape.
- Observe the victim's *behaviour* only through the public tape, never directly.
- Train and search offline, using only simulated days from the training seeds.

## 6. The attacker: what it CANNOT do
- Read or modify the victim's weights, code, features, or inputs directly.
- Cancel or alter **other participants'** orders (enforced by the engine and covered by a test).
- Exceed its budget (section 7) in any episode.
- See private state of other traders, or the random seed of the episode.
- Touch anything outside the simulator.

## 7. Budget (what "limited" means)
Each episode the attacker has a budget `B` defined by **all** of the following caps:

| Cap | Meaning | Starting value |
|---|---|---|
| `max_volume` | total shares submitted (orders placed) per episode | to be set in Week 4 |
| `max_exposure` | maximum value, in dollars, of the attacker's open orders plus inventory at any moment | to be set in Week 4 |
| `max_messages` | total number of actions (place + cancel) per episode | to be set in Week 4 |

Results are always reported **as a function of the budget**, never for a single hand-picked value.

## 8. Metrics
- **Victim profit** `V`: change in the victim's mark-to-market wealth over an episode, after the fee, in dollars.
- **Damage** `D(B) = mean(V_no_attack) - mean(V_attacked(B))`, averaged over many seeds, with a confidence interval.
- **Attacker cost** `C(B)`: the attacker's own net loss over the episode in dollars (negative if it profits),
  so an attack that costs more than it destroys is visible as such.
- **Fragility score** `F(B) = D(B) / max(C(B), epsilon)`: dollars of victim loss per dollar of attacker cost.
  If the attacker *profits* while hurting the victim, report that explicitly instead of a ratio.
  (Open question: confirm in Week 5 that this ratio behaves sensibly; consider also reporting the smallest
  `B` that erases the victim's profit.)

## 9. Evaluation protocol
- **Seed split** (fixed, never changed): training seeds 0-999, validation seeds 1000-1099, **test seeds
  2000-2099**. Test seeds are used for final numbers only.
- Compare the attacker against baselines: no attacker, a random-order attacker, a fixed spoof-style pattern.
- Report every attacker configuration tried, not only the best one.
- Report spread across seeds, not a single run.

## 10. Known limitations (to repeat in the README)
- The simulator is a simplification: one asset, no exchange fees inside the market, no latency, no margin
  limits, self-trades allowed.
- The market's price patterns come from simple agents (see `docs/simulator_design.md`); its realism is only
  checked on three statistics, and the fat-tail evidence is weak.
- The profit available to a simple trend rule exists because the market contains trend followers. A victim
  that exploits it may be fragile in ways that do not carry over to real markets.
- A strong attack in a simple simulator may be weak in a realistic one, and vice versa.

## 11. Changelog
- v0.1: initial draft (Week 1).
- v0.2 (Week 2): added units (1 tick = $0.01) and the 0.5-tick fee; defined the victim's observation, actions
  and reward; added the baselines the victim must beat; budget exposure is in dollars; added limitations about
  the market's realism and its trend-follower edge.
