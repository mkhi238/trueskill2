import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, SVI, TraceMeanField_ELBO, Predictive, init_to_mean
from numpyro.optim import Adam
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal
from numpyro.distributions import Exponential
from data.data_generator import validate_matches
from model import trueskill2_model, theta

'''
#plate tells numpyro that teh statements inside of it all are (conditionally or not) 
#independant across one array dimension, so it can sampel them all in one vectorized call
#Picture a table with one row per match (or per match–player pair) and one column 
# per random variable (p, kills, deaths, quits)

Column = one random variable, e.g. kills, with one distribution family (a censored Normal).
Rows = every time that variable gets drawn across the data. For kills that's every (match, player) pair, so the plate sizes are G and N. For O it's every match, so the size is G.
One plate call fills the whole column. You don't call it once per row.

Each RV is one sample call, and its value is:

a column vector when it has one index. O has shape (G,), one per match.
a matrix when it has two. p, kills, deaths and quits have shape (G, N), one per match and player.
That's all the plate does. It sets the shape: one plate gives a vector, two nested plates give a matrix.

ok so its games by players, so this is used for RVs which are like we are drawing for multiple cases?
Yes. If you need a draw of the same RV for every game, or for every game and player, that's a plate. Single draws, like each theta parameter, don't need one.

'''

class InferTrueSkill2():
  #settings for the fake data; simulate_matches fills self.matches and self.truth
  
  def __init__(self, n_players = None, n_matches = None, team_size = None, match_length = None, lam = None, seed = None):   #sim settings; leave out for real data
    self.n_players = n_players
    self.n_matches = n_matches
    self.team_size = team_size        #players per team
    self.match_length = match_length  #L
    self.lam = lam                    #arrival rate of matches
    self.seed = seed
    self.matches = None               #validated matches (set by simulate_matches)
    self.truth = None                 #true theta, s_{i}_{k}, p_{g}_{i} (set by simulate_matches)
    self.mcmc = None                  #fitted MCMC (set by run_nuts)
    self.data = None                  #the matches as model arrays, what run_nuts takes (set by simulate_matches)

  def simulate_matches(self):
    time = 0.0
    n = 0
    matches = []

    with handlers.seed(rng_seed=jax.random.key(self.seed)):
      prev_players = []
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
        prev_players.append(active_players)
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
      prev_players = jnp.asarray(prev_players) #(G,N)
      team = jnp.asarray([[pl["team"] for pl in m["players"]] for m in matches]) #(G,N)
      timeplayed = jnp.asarray([[pl["timeplayed"] for pl in m["players"]] for m in matches]) #(G,N)
      time = jnp.asarray([m["time"] for m in matches]) #(G,)
      squad_size = jnp.asarray([[pl["squad_size"] for pl in m["players"]] for m in matches]) #(G,N)
      with handlers.trace() as tr:
        #for sim data, kills, deaths, quits, outcome = None
        trueskill2_model(prev_players, 
                         time, 
                         team, 
                         self.match_length,
                         timeplayed, 
                         None, 
                         None, 
                         None, 
                         squad_size, 
                         None,
                         6) #lets let sqauad_max be 6 for deadlock
        
    #copy the sampled results into the matches
    for game_idx, match in enumerate(matches):
      match["outcome"] = int(tr["outcomes"]["value"][game_idx])
      for j, player in enumerate(match["players"]):                                    #j = column in the (G,N) arrays
        player["kills"] = max(0.0, float(tr["kills"]["value"][game_idx, j]))            #max(0, Normal) as in the docstring
        player["deaths"] = max(0.0, float(tr["deaths"]["value"][game_idx, j]))
        player["quits"] = int(tr["quits"]["value"][game_idx, j])

    #truth = the latents NUTS will infer (theta, s_{i}_{k}, p_{g}_{i}), under the same site names
    results = ("outcomes", "kills", "deaths", "quits")
    truth = {name: site["value"] for name, site in tr.items() if site["type"] == "sample" and not name.startswith(results)}
    self.matches = validate_matches(matches)
    self.truth = truth

    #same results as arrays, for run_nuts: (G,N) per player, (G,) per match
    self.data = {
      "player": prev_players,
      "team": team,
      "timeplayed": timeplayed,
      "squad_size": squad_size,
      "kills": jnp.maximum(0.0, tr["kills"]["value"]),
      "deaths": jnp.maximum(0.0, tr["deaths"]["value"]),
      "quits": tr["quits"]["value"],
      "time": time,
      "L": jnp.full(len(matches), self.match_length),
      "outcome": tr["outcomes"]["value"],
    }
    return self.matches, self.truth
  
  #fits trueskill2_model to self.matches with NUTS; 2+ chains so r_hat is meaningful; sequential = no multi-device setup needed on CPU
  def run_nuts(self, data, num_warmup = 500, step_size = 1.25, num_samples = 500, num_chains = 2, adapt_step_size = True, seed = 0, thinning = 3):
    self.mcmc = MCMC(NUTS(trueskill2_model, 
                          step_size = step_size, 
                          adapt_step_size = adapt_step_size,), 
                     num_warmup = num_warmup, 
                     num_samples = num_samples, 
                     num_chains = num_chains, 
                     thinning = thinning,               #keep every thinning-th sample, so long runs fit in GPU memory
                     chain_method = "sequential")
    #diverging tells us if our mcmc run worked or not
    
    #New PRNG key (General JAX Rule)
    self.mcmc_prng_key = jax.random.key(seed)
    
    #(G,N) per player
    
    #values inside tensors can be jax tracers
    #shapes of tensors (zeros((N,)), numpyro.plate("name", N)) → Must be concrete Python ints known before tracing starts.
    #because player and squad_size get used as ordinary python ints, they must be NumPy (concrete), not jnp
    player = np.asarray(data['player'])
    squad_size = np.asarray(data['squad_size'])
    team = jnp.asarray(data['team'])
    timeplayed = jnp.asarray(data['timeplayed'])
    kills = jnp.asarray(data['kills'])
    deaths = jnp.asarray(data['deaths'])
    quits = jnp.asarray(data['quits'])
    
    #(G,) per match
    time = jnp.asarray(data['time'])
    L = jnp.asarray(data['L'])
    outcome = jnp.asarray(data['outcome'])
    
    squad_max = 6 #same as simulate_matches; the model raises it to the data's largest squad
    self.mcmc.run(self.mcmc_prng_key, 
                  player, 
                  time, 
                  team, 
                  L,
                  timeplayed,
                  kills,
                  deaths,
                  quits,
                  squad_size,
                  outcome,
                  squad_max,
                  extra_fields = ("diverging",))
    return self.mcmc
  
  def run_svi(self, data, num_steps = 25000, num_samples = 1000, lr = 0.01, seed = 23):
    player = np.asarray(data['player'])
    squad_size = np.asarray(data['squad_size'])
    team = jnp.asarray(data['team'])
    timeplayed = jnp.asarray(data['timeplayed'])
    kills = jnp.asarray(data['kills'])
    deaths = jnp.asarray(data['deaths'])
    quits = jnp.asarray(data['quits'])
    time = jnp.asarray(data['time'])
    L = jnp.asarray(data['L'])
    outcome = jnp.asarray(data['outcome'])
    squad_max = 6
    
    self.svi_prng_key = jax.random.key(seed)
    
    self.guide = AutoLowRankMultivariateNormal(trueskill2_model, init_loc_fn = init_to_mean, init_scale = 0.1, rank = 10)
    svi = SVI(trueskill2_model, guide = self.guide, optim = Adam(lr), loss = TraceMeanField_ELBO())
    self.svi_results = svi.run(self.svi_prng_key,
                              num_steps, 
                              player, 
                              time, 
                              team, 
                              L,
                              timeplayed,
                              kills,
                              deaths,
                              quits,
                              squad_size,
                              outcome,
                              squad_max,
                              )
    self.svi_sampling_prng_key = jax.random.key(seed + 1)

    predictive = Predictive(trueskill2_model,
                            guide = self.guide,
                            params = self.svi_results.params,
                            num_samples = num_samples,
                            return_sites = list(theta) + ["skill_init", "skill_next"])

    self.svi_samples = predictive(self.svi_sampling_prng_key,
                                  player,
                                  time, 
                                  team, 
                                  L,
                                  timeplayed,
                                  kills,
                                  deaths,
                                  quits,
                                  squad_size,
                                  outcome,
                                  squad_max,)
    return self.svi_results, self.svi_samples
    
  
  def divergence(self):
    divergence = self.mcmc.get_extra_fields()["diverging"]
    num_divergences = int(divergence.sum())
    percent_of_div = jnp.round((num_divergences / len(divergence))*100,2)
    return percent_of_div
    
  
  