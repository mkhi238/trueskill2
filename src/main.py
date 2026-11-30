import jax
from infer import InferTrueSkill2

SIM_PRNG_KEY = 23 #int seed; simulate_matches turns it into a key

MATCHES = 25 #small for now: the Python loops in model.py make NUTS compile time blow up with more matches
PLAYERS = 20
TEAM_SIZE = 4
MATCH_LENGTH = 1.0 #L, same for every match for now
NUM_WARMUP = 500
NUM_SAMPLES = 500
NUM_CHAINS = 2
NUTS_PRNG_KEY = 42 #int seed; run_nuts turns it into a key. Separate from SIM_PRNG_KEY (simulation)

#we assume time between matches follows an expoenential distribution with parameter lambda
lam = 2.0 #arrival rate (E[X] = 1/lam)

def main():
  #1. simulate fake matches from the model
  sim = InferTrueSkill2(n_players = PLAYERS, n_matches = MATCHES, team_size = TEAM_SIZE,
                        match_length = MATCH_LENGTH, lam = lam, seed = SIM_PRNG_KEY)
  
  #2. fit the model with NUTS
  matches, true_theta = sim.simulate_matches()
  
  mcmc = sim.run_nuts(num_warmup = NUM_WARMUP, 
                      num_samples = NUM_SAMPLES, 
                      num_chains = NUM_CHAINS,
                      seed = NUTS_PRNG_KEY)
  
  #3. Check NUTS result
  print(f"divergence %: {sim.divergence()}")
  samples = mcmc.get_samples(group_by_chain = True)


if __name__ == "__main__":
  main()