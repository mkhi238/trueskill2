#Fit the Deadlock train split with SVI (AutoNormal), then score the test split with src/evaluate.py
#Run from the repo root: PYTHONPATH=.:src .venv/bin/python -P .claude/skills/evaluate_svi/evaluate_svi.py [--matches 0 ...]

import argparse
import time

import numpy as np

from data.deadlock_dataloader import train_split, test_split
from evaluate import evaluate
from infer import InferTrueSkill2

#scalar theta parameters (squadOffset and experienceOffset are vectors, skipped here)
SCALAR_THETA = ["w_p_k", "w_o_k", "w_p_d", "w_o_d", "v_k", "v_d", "m_q", "v_q", "p_u", "p_r", "gamma", "tau", "eps"]

parser = argparse.ArgumentParser()
parser.add_argument("--matches", type=int, default=200)    #first N train matches; 0 = the whole train split
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--samples", type=int, default=200)
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--seed", type=int, default=23)
args = parser.parse_args()

train = {k: v[:args.matches or None] for k, v in train_split.items()}
print(f"train: {len(train['time'])} matches; test: {len(test_split['time'])} matches")

model = InferTrueSkill2()
start = time.time()
result, samples = model.run_svi(train, num_steps=args.steps, num_samples=args.samples, lr=args.lr, seed=args.seed)
losses = np.asarray(result.losses)
tenth = max(len(losses) // 10, 1)
print(f"SVI: {args.steps} steps, lr {args.lr}, {args.samples} samples, in {time.time() - start:.0f}s")
print(f"loss: first {losses[0]:.1f}, mean of last 10% {losses[-tenth:].mean():.1f}, "
      f"mean of the 10% before {losses[-2 * tenth:-tenth].mean():.1f}; all finite {bool(np.isfinite(losses).all())}")

print(f"\n{'param':<7}{'mean':>9}{'sd':>8}")
for name in SCALAR_THETA:
  v = np.asarray(samples[name])
  print(f"{name:<7}{v.mean():>9.3f}{v.std():>8.3f}")
print("\nexperienceOffset[1] mean:", float(np.asarray(samples["experienceOffset"])[:, 1].mean()))

print("\n=== test split")
evaluate(samples, train, test_split)
