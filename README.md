# Predicting Market Dynamics with a JEPA-Inspired World Model in a Multi-Asset Agent-Based Stock Market Simulator

Can a small neural network, trained only on data from a simulated stock market, learn to predict how that market will behave next?

**Status: building. The single-asset market engine (order book, matching, agents) is done and tested. Next: a multi-asset market with company fundamentals and five trading firms, then the JEPA-style predictor.**

> **Simulation only.** Nothing here connects to a real exchange, broker or live data feed, and it
> should never be pointed at one. Results describe an artificial market, not real markets.
> This is an educational project, not investment advice.

## The idea
1. Build a simulated market: 30 listed companies, each with changing fundamentals (earnings, sector and macro effects), traded through real limit order books.
2. Add five trading firms with different strategies (momentum, value, market-making, mean-reversion, news-reaction), plus background retail flow for liquidity.
3. Record what happens: order-book depth, prices, volume and firm positions.
4. Train a small JEPA-inspired model that encodes a window of market history into a latent representation and predicts the representation of the next window.
5. Judge it honestly: compare against simple baselines (persistence, linear model) on held-out simulation runs.

An adversarial-attacker study (how much damage a budget-limited attacker can do to a trading model) was the original plan and is now future work. See [`docs/future_work_adversarial.md`](docs/future_work_adversarial.md).

## Quick start

**Windows (PowerShell)**
```powershell
.\setup.ps1
```
If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope Process Bypass` first, then try again.

**macOS / Linux**
```bash
bash setup.sh
```

This creates a virtual environment, installs the packages, runs the tests, and simulates one day.
The plot is saved to `outputs/day_seed42.png`.

Run things manually afterwards (with the environment activated):
```bash
python -m pytest -q                    # all tests
python -m sim.run_day --seed 7         # a different day
python -m sim.run_day --steps 20000 --traders 100
```

## Layout
| Folder | Purpose | State |
|---|---|---|
| `sim/` | order book, market engine, shared types, `run_day` script | built (single asset) |
| `agents/` | noise traders, market maker, trend follower | built |
| `eval/` | plots, realism checks, baselines | built |
| `tests/` | automated tests | built |
| `docs/` | simulator design notes, adversarial future-work notes | built |
| `future_work/` | placeholders for the attacker study (`attacker/`, `victim/`) | parked |

Planned modules: multi-asset exchange, company fundamentals (`company_sim`), five trading firms (`trading_agents`), data recorder, JEPA predictor (`jepa_predictor`), evaluation against baselines.

## Roadmap
| Stage | Focus |
|---|---|
| Done | Single-asset simulator core, believable-market checks, baseline traders |
| Next | Multi-asset exchange and company fundamentals (small slice first: 5 companies, 2 firms) |
| Then | The five trading firms and background retail flow |
| Then | Data recorder and dataset |
| Then | JEPA-style predictor and evaluation against baselines |
| Last | Scale up to 30 companies and 5 firms, final runs, write-up |
| Later | Adversarial-attacker study (future work) |

## Known limitations
The current market has one asset, no company fundamentals, no exchange fees, no latency, no margin limits, and self-trades are allowed. The market is a simulation, so any model trained on it learns the rules of the simulation, not real markets. See
[`docs/simulator_design.md`](docs/simulator_design.md).

## First observations

I compared 10 and 50 noise traders over 5,000 steps on seeds 1 to 3. With 5 times fewer traders the market traded about 5.3 times less. That is expected by construction, because each noise trader acts at the same rate, so volume scales with the number of traders. The more informative differences were a wider average spread (1.97 vs 1.69 ticks) and moments when one side of the book had no quotes. This suggests a thin market is more expensive to trade in and sometimes has no one to trade with. Limitation: three seeds is a small sample, so I treat the price-range difference as a hint, not a result.

## Related work

This project does not claim to be the first of its kind. Check each reference before citing it in the final report.

World models and JEPA:
- LeCun, *A Path Towards Autonomous Machine Intelligence* (2022)
- Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA, arXiv:2301.08243)

Agent-based market simulation:
- Byrd, Hybinette and Balch, *ABIDES: Towards High-Fidelity Multi-Agent Market Simulation* (arXiv:1904.12066)

Adversarial attacks on trading systems (relevant to the planned future-work study):
- Miot, *Adversarial trading* (arXiv:2101.03128)
- *Gray-box Adversarial Attack of Deep Reinforcement Learning-based Trading Agents* (arXiv:2309.14615)
- Goldblum et al., *Adversarial Attacks on Machine Learning Systems for High-Frequency Trading* (arXiv:2002.09565)
- Faghan et al., *Adversarial Attacks on Deep Algorithmic Trading Policies* (arXiv:2010.11388)
- Wang and Wellman, *Market Manipulation: An Adversarial Learning Framework for Detection and Evasion* (IJCAI 2020)

## Licence
This project is licensed under the MIT License.
