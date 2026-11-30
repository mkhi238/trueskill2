import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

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
beta = 1.0                              #performance noise std
m0 = 1.0                                #initial skill mean
v0 = 1.0                                #initial skill variance
#squadOffset_1 = 0 (fixed, prepended in the model)

#Sizes
SQUAD_MAX = 4                           #largest squad size k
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

#theta (priors) in parameterized form
#Normal, TruncatedNormal are all (mean, std_dev, UB/LB)
#TruncatedNormal dists are all zero mean and given a std (typically 1)
theta = {
  #Performance boost for squad size k >= 2
  "squadOffset" : dist.Normal(0.0, sigma_sq).expand([SQUAD_MAX - 1]),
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
}

#Initial skill: s_i^{t0} ~ N(m0, v0)
skill_init = dist.Normal(m0, jnp.sqrt(v0))

#n is # of matches played before this match

#Skill at later match: s_i^t ~ N(skill_init^{t-1} + experienceOffset_n, gamma^2 + tau^2 * dt)
def skill_next(s_prev, n, time_diff, **theta):
  mean = s_prev + theta["experienceOffset"][jnp.minimum(n, EXP_CAP)]
  var = jnp.sqrt(jnp.square(theta["gamma"]) + jnp.square(theta["tau"]) * time_diff)
  return dist.Normal(mean, var)

SIGMA_SOFT = 0.1                        #small fixed sigma_soft for the soft indicator function (docstring, last line)

# 'i' mean player i (like Player = Mukund Hari)

#P(theta) = Product over k of P(theta_k): samples every parameter in the theta prior dict; output is a dict {name: sampled value}
def P_theta():
  params = {}
  for name, prior in theta.items():
    params[name] = numpyro.sample(name, prior)
  #NumPyro also records log P(θ_k) for that site (NumPyro call has a trace, and the logprob is computed from trace once NUTS is done)
  return params


#P(skill_init): samples player i's skill at their first match from skill_init; output is s_i (scalar)
def P_skill_init(i):
  return numpyro.sample(f"s_{i}_0", skill_init)


#P(skill_next|skill_prev): samples player i's skill at their k-th match (k >= 1) from skill_next(skill_prev, n, time_diff); output is s_i (scalar)
def P_skill_next(i, k, skill_prev, n, time_diff, **params):
  return numpyro.sample(f"s_{i}_{k}", skill_next(skill_prev, n, time_diff, **params))


#P(s|theta) = Product over i of P(skill_init_i) * Product over i, t of P(skill_next_i^t|skill_prev_i^{t-1}): goes through the matches in time order and samples each player's skill,
#with P_skill_init on their first match and P_skill_next (skill_prev = their previously sampled skill) after that;
#output is s, a list over matches of {player id: s_i}
def P_s(matches, **params):
  skill_prev, n, last_time = {}, {}, {}
  s = []
  for match in matches:
    s_g = {}
    for player in match["players"]:
      i = player["player"]
      if i not in skill_prev:
        n[i] = 0
        s_i = P_skill_init(i)
      else:
        n[i] += 1                                                                     #n = matches played before this one
        s_i = P_skill_next(i, n[i], skill_prev[i], n[i], match["time"] - last_time[i], **params)
      skill_prev[i], last_time[i], s_g[i] = s_i, match["time"], s_i
    s.append(s_g)
  return s


#P(p_i|s, c_g, theta): samples player i's performance in match g, p_i ~ Normal(s_i + squadOffset, jnp.square(beta)); output is p_i (scalar)
def P_p_i(g, i, s_i, squad_size, **params):
  squadOffset = jnp.concatenate([jnp.zeros(1), params["squadOffset"]])                #squadOffset_1 = 0 prepended
  return numpyro.sample(f"p_{g}_{i}", dist.Normal(s_i + squadOffset[squad_size - 1], beta))


#P(p_g|s, c_g, theta) = Product over i in g of P(p_i|s, c_g, theta): samples the performance of every player in match g; output is p_g, {player id: p_i}
def P_p_g(g, match, s_g, **params):
  p_g = {}
  for player in match["players"]:
    i = player["player"]
    p_g[i] = P_p_i(g, i, s_g[i], player["squad_size"], **params)
  return p_g


#p_opp_i = sum(timeplayed_j * p_j) / sum(timeplayed_j), j not in player i's team; output is p_opp_i (scalar)
def p_opp_i(player, match, p_g):
  sum_tp_p = 0.0
  sum_tp = 0.0
  for opp in match["players"]:
    if opp["team"] != player["team"]:
      sum_tp_p = sum_tp_p + opp["timeplayed"] * p_g[opp["player"]]
      sum_tp = sum_tp + opp["timeplayed"]
  return sum_tp_p / sum_tp


#TA = sum(timeplayed_i * p_i / L) over team A, TB = sum(timeplayed_j * p_j / L) over team B; output is (TA, TB)
def TA_TB(match, p_g):
  TA = 0.0
  TB = 0.0
  for player in match["players"]:
    if player["team"] == 0:
      TA = TA + player["timeplayed"] * p_g[player["player"]] / match["L"]
    else:
      TB = TB + player["timeplayed"] * p_g[player["player"]] / match["L"]
  return TA, TB


#P(O_g|p_g): soft version of the indicator (for NUTS), d = TA - TB; adds the likelihood of the observed outcome; output is (P_A, P_B, P_draw)
#P(A wins) = Phi((d - eps)/sigma_soft), P(B wins) = Phi((-d - eps)/sigma_soft) (mirror of A), P(draw) = 1 - P(A wins) - P(B wins)
def P_O_g(g, match, p_g, **params):
  TA, TB = TA_TB(match, p_g)
  d = TA - TB
  P_A = jax.scipy.stats.norm.cdf((d - params["eps"]) / SIGMA_SOFT)
  P_B = jax.scipy.stats.norm.cdf((-d - params["eps"]) / SIGMA_SOFT)
  P_draw = 1.0 - P_A - P_B
  probs = jnp.clip(jnp.stack([P_A, P_B, P_draw]), 1e-12, 1.0) #clip so log(0) never happens
  numpyro.sample(f"O_{g}", dist.Categorical(probs=probs / probs.sum()), obs=match["outcome"])
  return P_A, P_B, P_draw


#Censored-at-0 Normal: log-likelihood of an observed count x under jnp.max(0, Normal(mu, std)); output is the log-likelihood (scalar)
#max(0, X) moves all the probability of X <= 0 onto the single value 0, so:
#  x > 0  -> log of the Normal density at x
#  x == 0 -> log P(X <= 0) = log Phi((0 - mu)/std)
def censored_normal_logp(x, mu, std):
  if x > 0:
    return dist.Normal(mu, std).log_prob(x)
  return jax.scipy.stats.norm.logcdf((0.0 - mu) / std)


#P(kills_i|p_g) ~ jnp.max(0, Normal((w_p_k*p_i + w_o_k*p_opp_i)*timeplayed_i, jnp.sqrt(v_k*timeplayed_i))); output is the log-likelihood (scalar)
#NumPyro has no censored Normal distribution, so numpyro.factor adds the censored log-likelihood straight into the model's log density
def P_kills_i(g, player, p_i, p_opp, **params):
  mu = (params["w_p_k"] * p_i + params["w_o_k"] * p_opp) * player["timeplayed"]
  std = jnp.sqrt(params["v_k"] * player["timeplayed"])                                #sqrt because NumPyro wants std
  if player["kills"] is None:                                                         #no data (simulation): draw the Normal; caller applies max(0, .)
    return numpyro.sample(f"kills_{g}_{player['player']}", dist.Normal(mu, std))
  logp = censored_normal_logp(player["kills"], mu, std)
  numpyro.factor(f"kills_{g}_{player['player']}", logp)
  return logp


#P(deaths_i|p_g) ~ jnp.max(0, Normal((w_p_d*p_i + w_o_d*p_opp_i)*timeplayed_i, jnp.sqrt(v_d*timeplayed_i))); output is the log-likelihood (scalar)
#Same censored Normal as kills, added with numpyro.factor
def P_deaths_i(g, player, p_i, p_opp, **params):
  mu = (params["w_p_d"] * p_i + params["w_o_d"] * p_opp) * player["timeplayed"]
  std = jnp.sqrt(params["v_d"] * player["timeplayed"])                                #sqrt because NumPyro wants std
  if player["deaths"] is None:                                                        #no data (simulation): draw the Normal; caller applies max(0, .)
    return numpyro.sample(f"deaths_{g}_{player['player']}", dist.Normal(mu, std))
  logp = censored_normal_logp(player["deaths"], mu, std)
  numpyro.factor(f"deaths_{g}_{player['player']}", logp)
  return logp


#P(quits_i|p_g) ~ Bernoulli(P(quits_i = 1|p_g)), P(quits_i = 1|p_g) = 1 - (1-p_u)*(1-p_r * Phi(-(p_i-p_opp_i - m_q)/jnp.sqrt(v_q))); output is P(quits_i = 1|p_g)
def P_quits_i(g, player, p_i, p_opp, **params):
  P_quit = 1 - (1 - params["p_u"]) * (1 - params["p_r"] * jax.scipy.stats.norm.cdf(-(p_i - p_opp - params["m_q"]) / jnp.sqrt(params["v_q"])))
  numpyro.sample(f"quits_{g}_{player['player']}", dist.Bernoulli(probs=P_quit), obs=player["quits"])
  return P_quit


#P(r_g|p_g, c_g, theta) = P(O_g|p_g) * Product over i in g of P(kills_i|p_g)*P(deaths_i|p_g)*P(quits_i|p_g): adds every result likelihood of match g; no output
def P_r_g(g, match, p_g, **params):
  P_O_g(g, match, p_g, **params)
  for player in match["players"]:
    p_i = p_g[player["player"]]
    p_opp = p_opp_i(player, match, p_g)
    P_kills_i(g, player, p_i, p_opp, **params)
    P_deaths_i(g, player, p_i, p_opp, **params)
    P_quits_i(g, player, p_i, p_opp, **params)


#p(s, theta | r, c) ∝ P(theta) * P(s|theta) * Product over g of integral(P(r_g|p_g, c_g, theta)*P(p_g|s, c_g, theta)dp_g)
#The integral over p_g is done by sampling p_g as latent variables; NUTS averages over them. Run with NUTS(trueskill2_model) on `matches`.
def trueskill2_model(matches):
  params = P_theta()
  s = P_s(matches, **params)
  for g, match in enumerate(matches):
    p_g = P_p_g(g, match, s[g], **params)
    P_r_g(g, match, p_g, **params)
