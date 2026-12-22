#Simulate matches from trueskill2_model, fit them with NUTS, and report how well theta is recovered
#Run from the repo root: PYTHONPATH=.:src .venv/bin/python .claude/skills/simulate/simulate.py [--warmup 500 ...]

import argparse
import time

import jax.numpy as jnp
from numpyro.diagnostics import summary

from infer import InferTrueSkill2

#scalar theta parameters (squadOffset and experienceOffset are vectors, skipped here)
SCALAR_THETA = ["w_p_k", "w_o_k", "w_p_d", "w_o_d", "v_k", "v_d", "m_q", "v_q", "p_u", "p_r", "gamma", "tau", "eps"]

parser = argparse.ArgumentParser()
parser.add_argument("--matches", type=int, default=25)
parser.add_argument("--players", type=int, default=20)
parser.add_argument("--team-size", type=int, default=4)
parser.add_argument("--match-length", type=float, default=1.0)
parser.add_argument("--lam", type=float, default=2.0)
parser.add_argument("--warmup", type=int, default=50)
parser.add_argument("--samples", type=int, default=50)
parser.add_argument("--chains", type=int, default=1)
parser.add_argument("--sim-seed", type=int, default=23)
parser.add_argument("--nuts-seed", type=int, default=42)
args = parser.parse_args()

sim = InferTrueSkill2(n_players=args.players, n_matches=args.matches, team_size=args.team_size,
                      match_length=args.match_length, lam=args.lam, seed=args.sim_seed)
matches, truth = sim.simulate_matches()
outcomes = [m["outcome"] for m in matches]
print(f"simulated {len(matches)} matches, {args.team_size}v{args.team_size}, {args.players} players; "
      f"outcomes A/B/draw = {outcomes.count(0)}/{outcomes.count(1)}/{outcomes.count(2)}")

start = time.time()
mcmc = sim.run_nuts(sim.data, num_warmup=args.warmup, num_samples=args.samples, num_chains=args.chains, seed=args.nuts_seed)
print(f"NUTS: {args.warmup} warmup + {args.samples} samples x {args.chains} chain(s) in {time.time() - start:.0f}s; "
      f"divergence %: {sim.divergence()}")

samples = mcmc.get_samples(group_by_chain=True)
stats = summary({name: samples[name] for name in SCALAR_THETA})
print(f"\n{'param':<7}{'true':>9}{'mean':>9}{'sd':>8}{'r_hat':>8}{'n_eff':>8}  true within 2 sd")
for name in SCALAR_THETA:
  s = stats[name]
  true = float(truth[name])
  inside = abs(true - float(s["mean"])) <= 2 * float(s["std"])
  r_hat = float(s["r_hat"]) if args.chains > 1 else float("nan")
  print(f"{name:<7}{true:>9.3f}{float(s['mean']):>9.3f}{float(s['std']):>8.3f}{r_hat:>8.2f}{float(s['n_eff']):>8.0f}  {'yes' if inside else 'NO'}")

perf_err = jnp.abs(samples["player_performance"].mean(axis=(0, 1)) - truth["player_performance"]).mean()
print(f"\nplayer_performance: mean |posterior mean - true| = {float(perf_err):.3f}")
