---
name: simulate
description: Simulate TrueSkill2 matches from the model, fit them with NUTS, and report divergences and how well theta and performance are recovered. Use when the user types /simulate or asks to run a simulation or a NUTS check.
---

# Simulate and fit

1. From the repo root (`/home/mukund/trueskill2`), run:

   ```bash
   cd /home/mukund/trueskill2 && PYTHONPATH=.:src .venv/bin/python .claude/skills/simulate/simulate.py
   ```

   `PYTHONPATH=.:src` is needed: `infer.py` imports `data.data_generator` (repo root) and `model` (`src`).

   The defaults are the short check: 25 matches, 20 players, 4v4, 50 warmup + 50 samples, 1 chain (about 3 minutes on the GPU, mostly compile time).
   Pass any arguments given to `/simulate` through to the script. Options:
   `--matches`, `--players`, `--team-size`, `--match-length`, `--lam`, `--warmup`, `--samples`, `--chains`, `--sim-seed`, `--nuts-seed`.
   For the full run in `main.py`, use `--warmup 500 --samples 500 --chains 2`.
   Set the Bash timeout to the maximum (600000 ms); a longer run may need `run_in_background`.

2. Report:
   - the match count, team size and outcome split (team A wins / team B wins / draws)
   - NUTS runtime and divergence %
   - the theta table as printed: true value, posterior mean, sd, r_hat (only with 2+ chains), n_eff, and whether the true value is within 2 sd
   - the mean error of `player_performance`

3. Point out anything that looks wrong: divergences above 0, r_hat above 1.05, n_eff below about 100 for a full run, or true values outside 2 sd.
   With the short check, low n_eff and a few misses are expected; say so rather than treating them as failures.
   Do not change code unless the user asks.
