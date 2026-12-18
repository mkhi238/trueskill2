#Fit the Deadlock train split with NUTS, then score the test split with src/evaluate.py
#Run from the repo root: PYTHONPATH=.:src .venv/bin/python -P .claude/skills/evaluate_mcmc/evaluate_mcmc.py [--matches 0 ...]

import argparse
import time

from numpyro.diagnostics import print_summary

from data.deadlock_dataloader import train_split, test_split
from evaluate import evaluate
from infer import InferTrueSkill2

#scalar theta parameters (squadOffset and experienceOffset are vectors, skipped here)
SCALAR_THETA = ["w_p_k", "w_o_k", "w_p_d", "w_o_d", "v_k", "v_d", "m_q", "v_q", "p_u", "p_r", "gamma", "tau", "eps"]

parser = argparse.ArgumentParser()
parser.add_argument("--matches", type=int, default=200)    #first N train matches; 0 = the whole train split
parser.add_argument("--warmup", type=int, default=50)
parser.add_argument("--samples", type=int, default=50)
parser.add_argument("--chains", type=int, default=1)
parser.add_argument("--thinning", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

train = {k: v[:args.matches or None] for k, v in train_split.items()}
print(f"train: {len(train['time'])} matches; test: {len(test_split['time'])} matches")

model = InferTrueSkill2()
start = time.time()
mcmc = model.run_nuts(train, num_warmup=args.warmup, num_samples=args.samples, num_chains=args.chains,
                      thinning=args.thinning, seed=args.seed)
print(f"NUTS: {args.warmup} warmup + {args.samples} samples x {args.chains} chain(s), thinning {args.thinning}, "
      f"in {time.time() - start:.0f}s; divergence %: {model.divergence()}")

samples = mcmc.get_samples(group_by_chain=True)
print_summary({name: samples[name] for name in SCALAR_THETA})
print("\nexperienceOffset[1] mean:", float(samples["experienceOffset"][..., 1].mean()))

print("\n=== test split")
evaluate(mcmc.get_samples(), train, test_split)
