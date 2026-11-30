from infer import InferTrueSkill2


MATCHES = 25 #small for now: the Python loops in model.py make NUTS compile time blow up with more matches
PLAYERS = 20
TEAM_SIZE = 4
MATCH_LENGTH = 1.0 #L, same for every match for now
NUM_WARMUP = 500
NUM_SAMPLES = 500
NUM_CHAINS = 2
#we assume time between matches follows an Expoenential distribution
LAMBDA = 2.0 #arrival rate = lambda; (E[X] = 1/LAMBDA)

#JAX keys:
NUTS_PRNG_KEY = 42
SIM_PRNG_KEY = 23

def main():
  #1. simulate fake matches from the model
  sim = InferTrueSkill2(n_players = PLAYERS, n_matches = MATCHES, team_size = TEAM_SIZE,
                        match_length = MATCH_LENGTH, lam = LAMBDA, seed = SIM_PRNG_KEY)
  matches, true_theta = sim.simulate_matches()
  
  #2. fit the model with NUTS
  mcmc = sim.run_nuts(num_warmup = NUM_WARMUP, 
                      num_samples = NUM_SAMPLES, 
                      num_chains = NUM_CHAINS,
                      seed = NUTS_PRNG_KEY)
  
  #3. Check NUTS result
  print(f"divergence %: {sim.divergence()}")
  samples = mcmc.get_samples(group_by_chain = True)


if __name__ == "__main__":
  main()