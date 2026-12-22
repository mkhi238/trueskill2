---
name: evaluate_svi
description: Fit the Deadlock train split with SVI (AutoNormal guide, mean-field ELBO) and score the test split with src/evaluate.py (accuracy and log-loss vs 50/50 and the team-0 rate, overall and on matches with 6+ known players). Use when the user types /evaluate_svi or asks for an SVI evaluation on Deadlock.
---

# Evaluate SVI on Deadlock

1. From the repo root (`/home/mukund/trueskill2`), run:

   ```bash
   cd /home/mukund/trueskill2 && PYTHONPATH=.:src .venv/bin/python -P .claude/skills/evaluate_svi/evaluate_svi.py
   ```

   - **`PYTHONPATH=.:src`:** needed because `data.deadlock_dataloader` lives in the repo root and `infer`, `evaluate` and `model` live in `src`.
   - **`-P`:** keeps the script's own folder off the import path, so a stray `evaluate.py` elsewhere can't replace `src/evaluate.py`.

   The defaults are the quick check: the first 200 train matches, 500 steps, learning rate 0.01, 200 posterior samples. Pass any arguments given to `/evaluate_svi` through to the script. Options: `--matches` (0 = the whole train split), `--steps`, `--samples`, `--lr`, `--seed`.

   For the full run, use `--matches 0 --steps 5000 --samples 500`.

   The data comes from `/mnt/d/trueskill2_data/deadlock_sample.parquet` through `data/deadlock_dataloader.py`.

2. Report:
   - train and test match counts
   - SVI runtime
   - the loss: first value, mean of the last 10% of steps, and mean of the 10% before that
   - the mean and sd of each scalar theta parameter
   - the test block as printed: model, 50/50 and team-0 rate, and the same for the 6+ known players subset

3. Point out anything that looks wrong:
   - **Loss still falling:** the last 10% clearly lower than the 10% before means it needs more steps.
   - **Non-finite losses.**
   - **A model log-loss above 0.693** (worse than 50/50).

   When a NUTS fit of the same data exists, compare the theta means. Mean-field SVI usually gets the means close but its sd too small. Do not change code unless the user asks.
