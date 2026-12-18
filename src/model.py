import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer.reparam import LocScaleReparam
from numpyro.contrib.control_flow import scan
from numpyro import handlers



'''
The full model is (written by Mukund Hari):

p(s,theta | r, c) ∝ P(theta) * P(s|theta) * jnp.prod(integral(P(r_g|p_g, c_g, theta)*P(p_g|s, c_g, theta)dp_g)

P(theta) = jnp.prod(theta)

p(s|theta) = jnp.prod(P(skill_init)) * jnp.prod(P(skill_next|skill_prev))
P(skill_init) ~ dist.Normal(m0, jnp.sqrt(v0))
P(skill_next|skill_prev) = s_i ~ dist.Normal(skill_prev + experinceOffset[jnp.min(n,EXP_CAP)], jnp.sqrt(jnp.square(gamme) + jnp.square(tau) * time_diff))
#skill_prev is just the previous skill, the sampled value; at init it is the sampled value of skill_init

P(r_g|p_g, c_g, theta) = P(O_g|p_g) * jnp.prod(P(kills_i|p_g)*P(deaths_i||p_g)*P(quits_i|p_g))
P(kills_i|p_g) ~ jnp.max(0, Normal((w_p_k*p_i + w_o_k*p_opp_i)*timeplayed_i, jnp.sqrt(v_k*timeplayed_i))) #sqrt because NumPyro want std
P(deaths_i|p_g) ~ jnp.max(0, Normal((w_p_d*p_i + w_o_d*p_opp_i)*timeplayed_i, jnp.sqrt(v_d*timeplayed_i))) #sqrt because NumPyro want std
P(quits_i = 1|p_g) ~ (1 - (1-p_u)*(1-p_r * jax.scipy.stats.norm.cdf(-(p_i-p_opp_i - m_q)/jnp.sqrt(v_q)))
P(quits_i|p_g) ~ Bernouli(P(quits_i = 1|p_g))

P(p_i|s, c_g, theta) = p_i ~ Normal(s_i + squadOffset, jnp.square(beta)) #
p_opp_i = jnp.sum(timeplayed_j * p_j), j not in team i / jnp.sum(timeplayed_j)

P(Og|cg) is deterministic; it is an indicator function. The formula is:
TA = jnp.sum(timeplayed_i * p_i /L)
TB = jnp.sum(timeplayed_j * p_j /L)
where p_i, p_j ~ Normal(s_i + squadOffset, jnp.square(beta))
d = TA - TB
P(O_g|c_g) = 1A if d > eps, 1B if d < -eps, draw otherwise
if d > eps:
  P(Og|cg) = 1A
elif d < -eps:
  p(og|cg) = 1B
else:
  draw
P(p_g|s, c_g, theta) = jnp.prod(P(p_i|s, c_g, theta))
#For NUTS/VI, use the soft version: P(A wins | p_g) = Phi((d - eps)/sigma_soft), small fixed sigma_soft for the indicator function

'''
#Fixed, no prior (for identifiability)
#beta = 1.0                              #performance noise std
m0 = 1.0                                #initial skill mean
#v0 = 1.0                                #initial skill variance
#squadOffset_1 = 0 (fixed, prepended in the model)

#Sizes
EXP_CAP = 200                           #experience capped at 200 matches

#Hyperparameters
sigma_sq = 1                            #squadOffset_k prior std
miu_exp, sigma_exp = 0.0, 0.1           #experienceOffset prior
scale_w = 1.0                           #kill/death weight priors
scale_v_kd = 1.0                        #kills/deaths variance priors
scale_m_q = 1.0                         #ragequit threshold prior
scale_v_q = 1.0                         #ragequit threshold noise prior
a_u, b_u = 1.0, 19.0                    #p_u pseudocounts (a = unrelated quits, b = non unrelated quits); prob of quitting due to disconnects
a_r, b_r = 1.0, 1.0                     #p_r pseudocounts (a = perf-related quit, b = not perf-related quitter); prob of quitting due to ragequitting AND underperforming
scale_gamma = 0.1                       #skill drift per match std prior
scale_tau = 0.05                        #skill drift per unit time std prior
scale_eps = 0.5                         #draw margin prior
scale_v0 = 1.0
scale_beta = 1.0

#theta (priors) in parameterized form
#Normal, TruncatedNormal are all (mean, std_dev, UB/LB)
#TruncatedNormal dists are all zero mean and given a std (typically 1)
theta = {
  #Performance boost for squad size k >= 2
  "squadOffset" : dist.Normal(0.0, sigma_sq),                #expanded to squad_max - 1 in P_theta
  #Skill shift by matches played (0..200)
  "experienceOffset" : dist.Normal(miu_exp, sigma_exp).expand([EXP_CAP + 1]),
  #Own performance -> kills (positive)
  "w_p_k" : dist.TruncatedNormal(0.0, scale_w, low = 0.0),
  #Opponents' performance -> kills (negative)
  "w_o_k" : dist.TruncatedNormal(0.0, scale_w, high=0.0),   #Normal cut off above 0 = negative HalfNormal
  #Own performance -> deaths (negative)
  "w_p_d" : dist.TruncatedNormal(0.0, scale_w, high=0.0),   #Normal cut off above 0 = negative HalfNormal
  #Opponents' performance -> deaths (positive)
  "w_o_d" : dist.TruncatedNormal(0.0, scale_w, low = 0.0),
  #Kills variance
  "v_k" : dist.TruncatedNormal(0.0, scale_v_kd, low = 0.0),
  #Deaths variance
  "v_d" : dist.TruncatedNormal(0.0, scale_v_kd, low = 0.0),
  #Ragequit threshold (<= 0)
  "m_q" : dist.TruncatedNormal(0.0, scale_m_q, high=0.0),   #Normal cut off above 0 = negative HalfNormal
  #Ragequit threshold noise
  "v_q" : dist.TruncatedNormal(0.0, scale_v_q, low = 0.0),
  #Probability of an unrelated quit (disconnect)
  "p_u" : dist.Beta(a_u, b_u),
  #Probability a quit is performance-related
  "p_r" : dist.Beta(a_r, b_r),
  #Skill drift per match (std)
  "gamma" : dist.HalfNormal(scale_gamma),
  #Skill drift per unit time (std)
  "tau" : dist.HalfNormal(scale_tau),
  #Draw margin
  "eps" : dist.HalfNormal(scale_eps),
  #Initial skill variance
  "v0" : dist.TruncatedNormal(0.0, scale_v0, low = 0),
  #Randomness in Game (Beta)
  "beta" : dist.TruncatedNormal(0.0, scale_beta, low = 0)
}

#Initial skill: s_i^{t0} ~ N(m0, v0)
def skill_init(**params):
  return dist.Normal(m0, jnp.sqrt(params["v0"]))

#n is number of matches played before this match

#Skill at later match: s_i^t ~ N(skill_init^{t-1} + experienceOffset_n, gamma^2 + tau^2 * dt)
def skill_next(s_prev, n, time_diff, **theta):
  mean = s_prev + theta["experienceOffset"][jnp.minimum(n, EXP_CAP)]
  var = jnp.sqrt(jnp.square(theta["gamma"]) + jnp.square(theta["tau"]) * time_diff)
  return dist.Normal(mean, var)

SIGMA_SOFT = 0.1                        #small fixed sigma_soft for the soft indicator function (docstring, last line)

# 'i' mean player i (like Player = Mukund Hari)

#P(theta) = Product over k of P(theta_k): samples every parameter in the theta prior dict; output is a dict {name: sampled value}
def P_theta(squad_max):
  params = {}
  for name, prior in theta.items():
    if name == "squadOffset":
      prior = prior.expand([squad_max - 1])                                       #one offset per squad size 2..squad_max
    params[name] = numpyro.sample(name, prior)
  #NumPyro also records log P(θ_k) for that site (NumPyro call has a trace, and the logprob is computed from trace once NUTS is done)
  return params


#P(skill_init): samples player i's skill at their first match from skill_init; output is s_i (scalar)
def P_skill_init(i):
  return numpyro.sample(f"s_{i}_0", skill_init)


#P(skill_next|skill_prev): samples player i's skill at their n-th match (n >= 1) from skill_next(skill_prev, n, time_diff); output is s_i (scalar)
def P_skill_next(i, skill_prev, n, time_diff, **params):
  return numpyro.sample(f"s_{i}_{n}", skill_next(skill_prev, n, time_diff, **params))


#P(s|theta) = Product over i of P(skill_init_i) * Product over i, t of P(skill_next_i^t | skill_prev_i^{t-1})
#player (G,N), time (G,); output is skill (G,N)
def P_s(player, time, **params):
  G, N = player.shape

  #every game g and position j each player was in, in time order (one list per player id)
  #np, not jnp: under NUTS jnp ops are traced, and nonzero needs real values
  games = []
  for i in np.unique(player):
    g, j = np.nonzero(player == i)
    games.append(list(zip(g.tolist(), j.tolist())))
  K = max(len(v) for v in games)
  game_idx, pos_idx = jnp.asarray([v + [(G, 0)] * (K - len(v)) for v in games]).transpose(2, 0, 1)   #(P,K) each, padded with game G
  dt = jnp.diff(time[game_idx], axis=1)                                              #(P,K-1) time between a player's games

  #Product over i of P(skill_init_i), non-centered (v0 is learned)
  with handlers.reparam(config={"skill_init": LocScaleReparam(0)}):
    skill_0 = numpyro.sample("skill_init", skill_init(**params).expand([len(games)]))   #(P,)

  #Product over i, t of P(skill_next_i^t | skill_prev_i^{t-1}), non-centered
  def next_skill(skill_prev, t):
    with handlers.reparam(config={"skill_next": LocScaleReparam(0)}):
      skill_t = numpyro.sample("skill_next", skill_next(skill_prev, t, dt[:, t - 1], **params))   #(P,)
    return skill_t, skill_t
  _, skill_rest = scan(next_skill, skill_0, jnp.arange(1, K))                        #(K-1,P)

  skill = jnp.concatenate([skill_0[:, None], skill_rest.T], axis=1)                  #(P,K)
  return jnp.zeros((G, N)).at[game_idx, pos_idx].set(skill, mode="drop")             #(G,N)


#P(p|s, c, theta): samples every player's performance in every game, p ~ Normal(s + squadOffset, beta); output is performance (G,N)
def P_performance(skill, squad_size, **params):
  squadOffset = jnp.concatenate([jnp.zeros(1), params["squadOffset"]])                #squadOffset_1 = 0 prepended
  return numpyro.sample("player_performance", dist.Normal(skill + squadOffset[squad_size - 1], params["beta"]))


#TA = sum(timeplayed_i * p_i / L) over team A, TB = sum(timeplayed_j * p_j / L) over team B; output is (TA, TB)
def TA_TB(performance, team, timeplayed, L):
  #TA and TB are GxN, where team A/B's values are kept, TB/TA values are 0, then summed to (G,) 
  TA = jnp.where(team == 0, timeplayed * performance, 0.0).sum(axis = -1) / L
  TB = jnp.where(team == 1, timeplayed * performance, 0.0).sum(axis = -1) / L
  return TA, TB


#P(O_g|p_g): soft version of the indicator (for NUTS), d = TA - TB; adds the likelihood of the observed outcome; output is (P_A, P_B, P_draw)
#P(A wins) = Phi((d - eps)/sigma_soft), P(B wins) = Phi((-d - eps)/sigma_soft) (mirror of A), P(draw) = 1 - P(A wins) - P(B wins)
#Performance is GxN
def P_O(performance, team, timeplayed, L, outcome, **params):
  TA, TB = TA_TB(performance, team, timeplayed, L) #diff = (G,) - (G,) = (G,)
  diff = TA - TB
  P_A = jax.scipy.stats.norm.cdf((diff - params["eps"]) / SIGMA_SOFT)
  P_B = jax.scipy.stats.norm.cdf((-diff - params["eps"]) / SIGMA_SOFT)
  P_draw = 1.0 - P_A - P_B #P_draw = (G,)
  probs = jnp.clip(jnp.column_stack([P_A, P_B, P_draw]), 1e-12, 1.0) #clip so log(0) never happens; (G,3) from col stack
  numpyro.sample("outcomes", dist.Categorical(probs=probs / probs.sum(axis = -1, keepdims=True)), obs=outcome)
  return P_A, P_B, P_draw


#P(kills_i|p_g) ~ jnp.max(0, Normal((w_p_k*p_i + w_o_k*p_opp_i)*timeplayed_i, jnp.sqrt(v_k*timeplayed_i))); output is kills (G,N)
def P_kills(performance_i, performance_opp, timeplayed, kills, **params):
  mu = (params["w_p_k"] * performance_i + params["w_o_k"] * performance_opp) * timeplayed
  std = jnp.sqrt(params["v_k"] * timeplayed)                                #sqrt because NumPyro wants std
  if kills is None:
    censored = False
  else:
    censored = (kills == 0)
  return numpyro.sample("kills", dist.LeftCensoredDistribution(dist.Normal(mu, std), censored=censored), obs=kills)


#P(deaths_i|p_g) ~ jnp.max(0, Normal((w_p_d*p_i + w_o_d*p_opp_i)*timeplayed_i, jnp.sqrt(v_d*timeplayed_i))); output is deaths (G,N)
def P_deaths(performance_i, performance_opp, timeplayed, deaths, **params):
  mu = (params["w_p_d"] * performance_i + params["w_o_d"] * performance_opp) * timeplayed
  std = jnp.sqrt(params["v_d"] * timeplayed)                                #sqrt because NumPyro wants std
  if deaths is None:
    censored = False
  else:
    censored = (deaths == 0)
  return numpyro.sample("deaths", dist.LeftCensoredDistribution(dist.Normal(mu, std), censored=censored), obs=deaths)


#P(quits_i|p_g) ~ Bernoulli(P(quits_i = 1|p_g)), P(quits_i = 1|p_g) = 1 - (1-p_u)*(1-p_r * Phi(-(p_i-p_opp_i - m_q)/jnp.sqrt(v_q))); output is P(quit) (G,N)
def P_quits(performance_i, performance_opp, quits, **params):
  P_quit = 1 - (1 - params["p_u"]) * (1 - params["p_r"] * jax.scipy.stats.norm.cdf(-(performance_i - performance_opp - params["m_q"]) / jnp.sqrt(params["v_q"])))
  numpyro.sample("quits", dist.Bernoulli(probs=P_quit), obs=quits)
  return P_quit


#P(r_g|p_g, c_g, theta) = P(O_g|p_g) * Product over i in g of P(kills_i|p_g)*P(deaths_i|p_g)*P(quits_i|p_g): adds every result likelihood for all games; no output
def P_r(team, timeplayed, L, outcome, kills, performance, deaths, quits, **params):
  G, N = performance.shape
  total_timeplayed_A = jnp.where(team == 0, timeplayed, 0.0).sum(axis = -1) #(G,)
  total_timeplayed_B = jnp.where(team == 1, timeplayed, 0.0).sum(axis = -1) #(G,)
  TA, TB = TA_TB(performance, team, timeplayed, L) #TA, TB (G,)
  avg_A = TA * L / total_timeplayed_A #(G,)
  avg_B = TB * L / total_timeplayed_B #(G,)
  
  #need to broadcast to (G,N) -> expand_dims gives (G,1), then broadcasting works 
  performance_opp = jnp.where(team == 0, jnp.expand_dims(avg_B, -1), jnp.expand_dims(avg_A, -1))
  
  with numpyro.plate("games", G):
    P_O(performance, team, timeplayed, L, outcome, **params)
   
  #numpyro only takes negative dimension args 
  with numpyro.plate("games", G, dim = -2), numpyro.plate("players", N, dim = -1):
    P_kills(performance, performance_opp, timeplayed, kills, **params)
    P_deaths(performance, performance_opp, timeplayed, deaths, **params)
    P_quits(performance, performance_opp, quits, **params)


#p(s, theta | r, c) ∝ P(theta) * P(s|theta) * Product over g of integral(P(r_g|p_g, c_g, theta)*P(p_g|s, c_g, theta)dp_g)
#The integral over p_g is done by sampling p_g as latent variables; NUTS averages over them. Run with NUTS(trueskill2_model) on the (G,N) data arrays.
def trueskill2_model(player, time, team, L, timeplayed, kills, deaths, quits, squad_size, outcome, squad_max):
  squad_max = max(squad_max, int(squad_size.max()))
  params = P_theta(squad_max)
  #skill = (G,N)
  skill = P_s(player, time, **params)
  performance = P_performance(skill, squad_size, **params)
  return P_r(team, timeplayed, L, outcome, kills, performance, deaths, quits, **params)
