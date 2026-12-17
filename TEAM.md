# Team plan

**Team:** Yohaan (group lead), Chris, Joel.
**Golden rule:** if it isn’t on GitHub, it doesn’t exist.

## Who does what

| Person | Builds | Files owned | Reviews |
|---|---|---|---|
| Yohaan | Module 2: companies. Module 5: JEPA predictor. Merging and integration | `sim/company_sim.py`, `model/jepa_predictor.py` | Joel |
| Chris | Module 3: five trading firms and retail flow | `agents/trading_agents.py` | Yohaan |
| Joel | Module 4: recorder. Module 6: evaluation and the persistence and linear baselines | `sim/recorder.py`, `eval/predictor_eval.py` | Chris |

Each owner also writes their module’s tests (`tests/test_<module>.py`) and its core logic by hand. Edit only your own files. To change someone else’s, ask them.

## Stages

A stage starts when the one before it is merged.

0. **Together:** set up all three laptops, then agree the interfaces below in `docs/interfaces.md`.
1. **In parallel, small slice:** 5 companies, 2 firms (value and momentum), tiny model. Until a teammate’s module is ready, test with small made-up arrays of the agreed shape.
2. **Together:** connect in order 2 → 3 → 4 → 5 → 6 and run it end to end.
3. **In parallel:** scale to 30 companies, 5 firms and many seeds, with some seeds held out.

## Interfaces (draft, confirm in stage 0)

| From → to | What is passed |
|---|---|
| Companies → firms | Signals, shape `(steps, firms, companies)`; earnings flags and announced surprises, shape `(steps, companies)` |
| Companies → exchange | Starting prices as `{ticker: int ticks}` |
| Firms → exchange | `MultiAgent.act()` returns `TickerAction`s |
| Recorder → model and evaluation | One file per seed, array `(steps, companies, features)`, with a list of feature names |
| Model → evaluation | Predicted and target arrays of identical shape |

Changing an interface needs all three to agree.

## Git rules

- Never push to `main`. One branch per task, for example `chris/value-firm`.
- Open a pull request. It needs green tests and one teammate’s approval.
- Keep pull requests small and push at the end of every working session.
- Squash and merge with the message `Module N: ...`.
- A new library goes into `requirements.txt` in the same pull request.
- Don’t commit `.venv` or datasets. Anyone can regenerate data from the seed.
- Notes and AI chat handoffs go in `docs/handoffs/<name>.md`.

## Set up a new laptop (Windows PowerShell, one line at a time)

Install Git, VS Code and the team’s Python version first.

```powershell
git clone https://github.com/YohaanPhillips/jepa-market-world-model.git
cd jepa-market-world-model
.\setup.ps1
```

## Every working session

```powershell
git switch main
git pull
git switch -c yourname/task      # new task; to resume one, use: git switch yourname/task
git merge main
```

When you finish:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
git status
git add path\to\your\file
git commit -m "Describe what changed"
git push -u origin yourname/task
```

## Weekly check-in (20 minutes)

Each person says what was merged, what is next and what is blocking them. Each explains one part of their code to the other two, because anyone may be asked about any module in the viva.
