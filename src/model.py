import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.distributions.transforms import AffineTransform
from numpyro.infer import MCMC, NUTS, MixedHMC, HMCGibbs


def NegHalfNormal(hn_scale):
  #-X with X ~ HalfNormal(scale), support (-inf, 0]
  return dist.TransformedDistribution(dist.HalfNormal(hn_scale), AffineTransform(0.0, scale = -1.0))


#Fixed, no prior (for identifiability)
beta = 1.0                              #performance noise std
m0 = 0.0                                #initial skill mean
v0 = 1.0                                #initial skill variance
#squadOffset_1 = 0 (fixed, prepended in the model)

#Sizes
SQUAD_MAX = 4                           #largest squad size k
EXP_CAP = 200                           #experience capped at 200 matches

#Hyperparameters
sigma_sq = 0.5                          #squadOffset_k prior std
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
theta = {
  #Performance boost for squad size k >= 2
  "squadOffset" : dist.Normal(0.0, sigma_sq).expand([SQUAD_MAX - 1]),
  #Skill shift by matches played (0..200)
  "experienceOffset" : dist.Normal(miu_exp, sigma_exp).expand([EXP_CAP + 1]),
  #Own performance -> kills (positive)
  "w_p_k" : dist.HalfNormal(scale_w),
  #Opponents' performance -> kills (negative)
  "w_o_k" : NegHalfNormal(scale_w),
  #Own performance -> deaths (negative)
  "w_p_d" : NegHalfNormal(scale_w),
  #Opponents' performance -> deaths (positive)
  "w_o_d" : dist.HalfNormal(scale_w),
  #Kills variance
  "v_k" : dist.HalfNormal(scale_v_kd),
  #Deaths variance
  "v_d" : dist.HalfNormal(scale_v_kd),
  #Ragequit threshold (<= 0)
  "m_q" : NegHalfNormal(scale_m_q),
  #Ragequit threshold noise
  "v_q" : dist.HalfNormal(scale_v_q),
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

#Skill at later match: s_i^t ~ N(skill_init^{t-1} + experienceOffset_n, gamma^2 + tau^2 * dt)
def skill_next(s_prev, n, time_diff, theta):
  return dist.Normal(s_prev + theta["experienceOffset"][jnp.minimum(n, EXP_CAP)],
                     jnp.sqrt(jnp.sqaure(theta["gamma"]) + jnp.square(theta["tau"]) * time_diff))
#
transition = skill_next()

