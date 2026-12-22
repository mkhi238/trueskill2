from infer import InferTrueSkill2
from evaluate import evaluate
from model import theta
from numpyro.diagnostics import print_summary

#simulation settings
MATCHES = 25 #small for now: NUTS gets slow with more matches
PLAYERS = 20
TEAM_SIZE = 4
MATCH_LENGTH = 1.0 #L, same for every match for now
#we assume time between matches follows an Expoenential distribution
LAMBDA = 2.0 #arrival rate = lambda; (E[X] = 1/LAMBDA)

#real data settings
NUTS_MATCHES = None #None = the whole train split (3,735 matches with the >= 10 games cutoff); a number fits only the first NUTS_MATCHES

#NUTS settings
NUM_WARMUP = 500
NUM_SAMPLES = 500
NUM_CHAINS = 2

#JAX keys:
NUTS_PRNG_KEY = 42
SIM_PRNG_KEY = 23


#fit NUTS on data (dict of (G,N) / (G,) arrays) and print the divergence %
def fit(model, data):
  mcmc = model.run_nuts(data, num_warmup = NUM_WARMUP,
                        num_samples = NUM_SAMPLES,
                        num_chains = NUM_CHAINS,
                        seed = NUTS_PRNG_KEY)
  print(f"divergence %: {model.divergence()}")
  return mcmc


#simulate fake matches from the model, then fit them
def simulation():
  sim = InferTrueSkill2(n_players = PLAYERS, n_matches = MATCHES, team_size = TEAM_SIZE,
                        match_length = MATCH_LENGTH, lam = LAMBDA, seed = SIM_PRNG_KEY)
  matches, true_theta = sim.simulate_matches()
  return fit(sim, sim.data)


#fit the Deadlock train split (first NUTS_MATCHES matches)
def deadlock(eval = 'test'):
  from data.deadlock_dataloader import train_split, test_split   #imported here so simulation() doesn't load the parquet
  train = {k: v[:NUTS_MATCHES] for k, v in train_split.items()}
  model = InferTrueSkill2()
  mcmc = fit(model, train)

  #mean, sd, r_hat, n_eff of every theta parameter (skills and performances left out: thousands of them)
  samples = mcmc.get_samples(group_by_chain = True)
  print_summary({name: samples[name] for name in theta})

  #predict the test matches from the train fit (no refit on test)
  if eval == 'test':
    evaluate(mcmc.get_samples(), train, test_split)
  return mcmc


def chess():
  pass


def main(run):
  if run == "deadlock":
    deadlock() 
  elif run == "chess":
    chess()
  else:
    simulation()

if __name__ == "__main__":
  main("deadlock")
