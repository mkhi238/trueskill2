import jax
import jax.numpy as jnp
import numpyro
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, SVI
from numpyro.distributions import Exponential
from data import validate_matches
from model import trueskill2_model


PRNG_KEY = 23 #int seed; simulate_matches turns it into a key

MATCHES = 25 #small for now: the Python loops in model.py make NUTS compile time blow up with more matches
PLAYERS = 20
TEAM_SIZE = 4
MATCH_LENGTH = 1.0 #L, same for every match for now

#we assume time between matches follows an expoenential distribution with parameter lambda
lam = 2.0 #arrival rate (E[X] = 1/lam)

class InferTrueSkill2():
  #settings for the fake data; simulate_matches fills self.matches and self.truth
  
  def __init__(self, n_players = PLAYERS, n_matches = MATCHES, team_size = TEAM_SIZE, match_length = MATCH_LENGTH, lam = lam, seed = PRNG_KEY):
    self.n_players = n_players
    self.n_matches = n_matches
    self.team_size = team_size        #players per team
    self.match_length = match_length  #L
    self.lam = lam                    #arrival rate of matches
    self.seed = seed
    self.matches = None               #validated matches (set by simulate_matches)
    self.truth = None                 #true theta, s_{i}_{k}, p_{g}_{i} (set by simulate_matches)
    self.mcmc = None                  #fitted MCMC (set by run_nuts)

  def simulate_matches(self):
    time = 0.0
    n = 0
    matches = []

    with handlers.seed(rng_seed=jax.random.key(self.seed)):
      while n < self.n_matches:
        #Exponential dist in NumPyro takes in the arrival rate
        time_between_matches = Exponential(self.lam)
        
        #this is sampling time between MATCHES (i.e the arrival rate of one match, regardless of who plays)
        time_gap = numpyro.sample(f"gap_{n}", time_between_matches) 
        
        #this is a global time var on every match, we update every time a new match arrives
        time += float(time_gap)
        
        #we create teams for select players in the match
        players = jnp.arange(self.n_players)
        shuffled = jax.random.permutation(numpyro.prng_key(), players)
        team_A = shuffled[0:self.team_size]
        team_B = shuffled[self.team_size:2*self.team_size]
        
        active_players = jnp.concatenate([team_A, team_B]).tolist()
        players_g = [] #new list for every match
        for idx, p in enumerate(active_players):
          #p = idx of player
          squad_size = 1 #say each player is solo queued

          #player dict; results are None so the model draws them
          players_g.append({
            "player": p,
            "team": 0 if idx < self.team_size else 1, #active_players = team_A then team_B
            "squad_size": squad_size,
            "timeplayed": self.match_length, #everyone plays the full match for now
            "kills": None, "deaths": None, "quits": None,
          })

        #match dict
        match = {"time": time, "L": self.match_length, "outcome": None, "players": players_g}
        matches.append(match)

        n += 1

      #run the model forward: theta, skills, performances and every None result are sampled; trace records them by site name
      with handlers.trace() as tr:
        trueskill2_model(matches)

    #copy the sampled results into the matches
    for game_idx, match in enumerate(matches):
      match["outcome"] = int(tr[f"O_{game_idx}"]["value"])
      for player in match["players"]:
        i = player["player"]
        player["kills"] = max(0.0, float(tr[f"kills_{game_idx}_{i}"]["value"]))   #max(0, Normal) as in the docstring
        player["deaths"] = max(0.0, float(tr[f"deaths_{game_idx}_{i}"]["value"]))
        player["quits"] = int(tr[f"quits_{game_idx}_{i}"]["value"])

    #truth = the latents NUTS will infer (theta, s_{i}_{k}, p_{g}_{i}), under the same site names
    results = ("O_", "kills_", "deaths_", "quits_")
    truth = {name: site["value"] for name, site in tr.items() if site["type"] == "sample" and not name.startswith(results)}
    self.matches = validate_matches(matches)
    self.truth = truth
    return self.matches, self.truth
  
  #fits trueskill2_model to self.matches with NUTS; 2+ chains so r_hat is meaningful; sequential = no multi-device setup needed on CPU
  def run_nuts(self, num_warmup = 500, step_size = 1.25, num_samples = 500, num_chains = 2, adapt_step_size = True, seed = 0):
    self.mcmc = MCMC(NUTS(trueskill2_model, 
                          step_size = step_size, 
                          adapt_step_size = adapt_step_size,), 
                     num_warmup = num_warmup, 
                     num_samples = num_samples, 
                     num_chains = num_chains, 
                     chain_method = "sequential")
    #diverging tells us if our mcmc run worked or not
    
    #New PRNG key (General JAX Rule)
    self.prng_key = jax.random.key(seed)
    
    self.mcmc.run(self.prng_key, self.matches, extra_fields = ("diverging",))
    return self.mcmc
  
  def run_svi(self):
    pass
  
  def divergence(self):
    divergence = self.mcmc.get_extra_fields()["diverging"]
    num_divergences = int(divergence.sum())
    percent_of_div = jnp.round((num_divergences / len(divergence))*100,2)
    return percent_of_div
    
  
  