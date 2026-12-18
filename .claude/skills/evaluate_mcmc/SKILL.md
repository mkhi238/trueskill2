---
name: evaluate_mcmc
description: Fit the Deadlock train split with NUTS and score the test split with src/evaluate.py (accuracy and log-loss vs 50/50 and the team-0 rate, overall and on matches with 6+ known players). Use when the user types /evaluate_mcmc or asks for a NUTS evaluation on Deadlock.
---

# Evaluate NUTS on Deadlock

1. From the repo root (`/home/mukund/trueskill2`), run:

   ```bash
   cd /home/mukund/trueskill2 && PYTHONPATH=.:src .venv/bin/python -P .claude/skills/evaluate_mcmc/evaluate_mcmc.py
   ```

   - **`PYTHONPATH=.:src`:** needed because `data.deadlock_dataloader` lives in the repo root and `infer`, `evaluate` and `model` live in `src`.
   - **`-P`:** keeps the script's own folder off the import path, so a stray `evaluate.py` elsewhere can't replace `src/evaluate.py`.

   The defaults are the quick check: the first 200 train matches, 50 warmup + 50 samples, 1 chain, no thinning. That takes a few minutes on the GPU, mostly compile time. Pass any arguments given to `/evaluate_mcmc` through to the script. Options: `--matches` (0 = the whole train split), `--warmup`, `--samples`, `--chains`, `--thinning`, `--seed`.

   For the full run, use `--matches 0 --warmup 500 --samples 500 --chains 2 --thinning 3`. It takes about 35 minutes on the ≥ 10 games data, so run it with `run_in_background`.

   The data comes from `/mnt/d/trueskill2_data/deadlock_sample.parquet` through `data/deadlock_dataloader.py`.

2. Report:
   - train and test match counts
   - NUTS runtime and divergence %
   - for each scalar theta parameter: mean, sd, r_hat (only with 2+ chains) and n_eff
   - the test block as printed: model, 50/50 and team-0 rate, and the same for the 6+ known players subset

3. Point out anything that looks wrong:
   - divergences above 0
   - r_hat above 1.05
   - n_eff below about 100 on a full run
   - a model log-loss above 0.693 (worse than 50/50)

   With the quick check, few test players were seen in train, so the test scores mean little; say so. `v_k` is known to mix slowly (r_hat about 1.24 on the full run). Do not change code unless the user asks.
