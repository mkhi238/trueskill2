import os
import jax
import numpy as np
import matplotlib
matplotlib.use("Agg")                                                       #no display in WSL: write the plots to files
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, norm
from model import m0, SIGMA_SOFT, EXP_CAP


#predicts every test match from a fitted model's posterior samples, then prints accuracy and log-loss against two baselines
#samples: dict of posterior samples, chains pooled (mcmc.get_samples())
#train, test: dicts of (G,N) / (G,) arrays, as run_nuts takes; output is (P_A, P_B), P(team 0 wins) and P(team 1 wins) per test match
#rank: optional {player id: rank}, for the skill vs rank check; plot_dir: where the plots go (none if None); name: file name prefix
def evaluate(samples, train, test, rank=None, plot_dir=None, name="model"):
  s = {k: np.asarray(v) for k, v in samples.items()}
  S = len(s["eps"])

  #each player's skill over their train games, as in P_s: row p = p-th smallest id, column t = their t-th game
  ids = np.unique(train["player"])
  skill = np.concatenate([s["skill_init"][:, :, None], np.swapaxes(s["skill_next"], 1, 2)], axis=2)   #(S,P,K)
  n_games = np.array([(train["player"] == i).sum() for i in ids])
  last_time = np.array([train["time"][(train["player"] == i).any(1)].max() for i in ids])
  last_skill = skill[:, np.arange(len(ids)), n_games - 1]                   #(S,P) skill at each player's last train game
  row = {int(i): p for p, i in enumerate(ids)}

  P_A, P_B, gap, skill_test, skill_var = [], [], [], [], []
  for g in range(len(test["time"])):
    w = np.asarray(test["timeplayed"][g] / test["L"][g])                    #(N,) time weights, as in TA_TB
    sign = np.where(test["team"][g] == 0, 1.0, -1.0)
    mean, var = np.empty((S, len(w))), np.empty((S, len(w)))
    for j, i in enumerate(test["player"][g]):
      p = row.get(int(i))
      if p is None:                                                         #never seen in train: prior skill
        mean[:, j], var[:, j] = m0, s["v0"]
      else:                                                                 #last train skill, one skill_next step forward
        mean[:, j] = last_skill[:, p] + s["experienceOffset"][:, min(n_games[p], EXP_CAP)]
        var[:, j] = s["gamma"] ** 2 + s["tau"] ** 2 * (test["time"][g] - last_time[p])
    diff_mean = (sign * w * mean).sum(1)                                    #E[TA - TB]
    diff_var = (w ** 2 * (s["beta"][:, None] ** 2 + var)).sum(1)                          #performance noise + skill uncertainty
    sd = np.sqrt(SIGMA_SOFT ** 2 + diff_var)
    P_A.append(float(jax.scipy.stats.norm.cdf((diff_mean - s["eps"]) / sd).mean()))
    P_B.append(float(jax.scipy.stats.norm.cdf((-diff_mean - s["eps"]) / sd).mean()))
    gap.append(float(diff_mean.mean()))                                     #predicted team skill gap, team 0 - team 1
    skill_test.append(mean)                                                 #(S,N) pre-match skill, for the kills/deaths check
    skill_var.append(var)                                                   #(S,N) its variance, for the paper-style checks

  P_A, P_B, outcome = np.array(P_A), np.array(P_B), np.asarray(test["outcome"])
  P_observed = np.where(outcome == 0, P_A, P_B)
  seen = np.isin(test["player"], ids)                                       #(G,N) was this player in train
  rate_0 = (np.asarray(train["outcome"]) == 0).mean()                       #team 0's win rate in train
  print(f"test matches {len(outcome)}, team 0 won {(outcome == 0).mean():.3f}; player slots seen in train {seen.mean():.3f}")
  print(f"model:          accuracy {((P_A > P_B) == (outcome == 0)).mean():.3f}  log-loss {-np.log(P_observed).mean():.3f}")
  print(f"50/50:          accuracy   -    log-loss {np.log(2):.3f}")
  print(f"team-0 rate {rate_0:.2f}: accuracy {((outcome == 0) == (rate_0 >= 0.5)).mean():.3f}  log-loss {-np.log(np.where(outcome == 0, rate_0, 1 - rate_0)).mean():.3f}")

  #only matches where at least half the lobby was seen in train (where skill estimates should matter most)
  known = seen.sum(1) >= seen.shape[1] // 2
  print(f"6+ known players ({known.sum()} matches, team 0 won {(outcome[known] == 0).mean():.3f}):")
  print(f"  model:        accuracy {((P_A > P_B) == (outcome == 0))[known].mean():.3f}  log-loss {-np.log(P_observed[known]).mean():.3f}")
  print(f"  team-0 rate:  accuracy {((outcome == 0) == (rate_0 >= 0.5))[known].mean():.3f}  log-loss {-np.log(np.where(outcome == 0, rate_0, 1 - rate_0))[known].mean():.3f}")

  #1. calibration: predicted P(team 0 wins) in bins vs how often team 0 actually won
  bins = np.linspace(0, 1, 11)
  b = np.clip(np.digitize(P_A, bins) - 1, 0, 9)
  print("\ncalibration (predicted P(team 0 wins) -> actual):")
  for k in range(10):
    if (b == k).sum():
      print(f"  {bins[k]:.1f}-{bins[k+1]:.1f}: {(b == k).sum():4d} matches  predicted {P_A[b == k].mean():.3f}  actual {(outcome[b == k] == 0).mean():.3f}")
  print(f"P_A percentiles 10/25/50/75/90: {np.round(np.percentile(P_A, [10, 25, 50, 75, 90]), 3)}")

  #2. skill spread: posterior sd of each player's last train skill vs games played, and the spread of skill means
  sd_skill = last_skill.std(0)                                              #(P,)
  mean_skill = last_skill.mean(0)                                           #(P,)
  print(f"\nskill means across players: sd {mean_skill.std():.3f}, 10/50/90 pct {np.round(np.percentile(mean_skill, [10, 50, 90]), 3)}")
  for lo, hi in ((1, 1), (2, 4), (5, 9), (10, 10**6)):
    m = (n_games >= lo) & (n_games <= hi)
    print(f"  {lo}-{hi if hi < 10**6 else '+'} train games: {m.sum():6d} players  posterior sd {sd_skill[m].mean():.3f}  sd of means {mean_skill[m].std():.3f}")
  gap = np.array(gap)
  print(f"predicted team gap: sd {gap.std():.3f}, |gap| median {np.median(np.abs(gap)):.3f}")

  #3. expected kills/deaths from pre-match skill, as P_kills/P_deaths compute them: (w_p*p + w_o*p_opp)*timeplayed, clipped at 0
  tp = np.asarray(test["timeplayed"])                                       #(G,N)
  team = np.asarray(test["team"])
  sk = np.stack(skill_test, axis=1)                                         #(S,G,N)
  tp_A, tp_B = np.where(team == 0, tp, 0).sum(1), np.where(team == 1, tp, 0).sum(1)
  avg_A = (np.where(team == 0, tp, 0) * sk).sum(-1) / tp_A                  #(S,G) team averages, as avg_A/avg_B in P_r
  avg_B = (np.where(team == 1, tp, 0) * sk).sum(-1) / tp_B
  sk_opp = np.where(team == 0, avg_B[..., None], avg_A[..., None])          #(S,G,N)
  print("\nkills/deaths on test (expected from pre-match skill vs actual):")
  for stat, wp, wo in (("kills", "w_p_k", "w_o_k"), ("deaths", "w_p_d", "w_o_d")):
    pred = np.maximum((s[wp][:, None, None] * sk + s[wo][:, None, None] * sk_opp) * tp, 0).mean(0)   #(G,N)
    actual = np.asarray(test[stat])
    #baseline: each player's train rate per minute x timeplayed; unseen players get the overall train rate
    rate_all = np.asarray(train[stat]).sum() / np.asarray(train["timeplayed"]).sum()
    p_train = np.searchsorted(ids, train["player"].ravel())                #row of each train slot's player
    rate = np.bincount(p_train, np.asarray(train[stat]).ravel()) / np.bincount(p_train, np.asarray(train["timeplayed"]).ravel())   #(P,)
    base = np.where(seen, rate[np.minimum(np.searchsorted(ids, test["player"]), len(ids) - 1)], rate_all) * tp
    print(f"  {stat:6s}: model MSE {((pred - actual) ** 2).mean():6.2f}  bias {(pred - actual).mean():+.2f} | "
          f"player-rate baseline MSE {((base - actual) ** 2).mean():6.2f}  bias {(base - actual).mean():+.2f} | "
          f"overall-rate MSE {((rate_all * tp - actual) ** 2).mean():6.2f} | actual mean {actual.mean():.2f}, var {actual.var():.2f}")
    if stat == "kills":
      pred_k, actual_k = pred, actual
    else:
      pred_d, actual_d = pred, actual

  #5. paper-style calibration (TrueSkill2 paper, Section 6): group player slots by a factor, compare the model's predicted rate with the actual rate
  #predictions drawn from the model: skill ~ N(pre-match mean, var), performance ~ N(skill, beta^2), kills/deaths ~ max(0, Normal(mu, v*timeplayed))
  rng = np.random.default_rng(0)
  perf = sk + np.sqrt(np.stack(skill_var, axis=1)) * rng.standard_normal(sk.shape) + s["beta"][:, None, None] * rng.standard_normal(sk.shape)   #(S,G,N)
  perf_A = (np.where(team == 0, tp, 0) * perf).sum(-1) / tp_A
  perf_B = (np.where(team == 1, tp, 0) * perf).sum(-1) / tp_B
  perf_opp = np.where(team == 0, perf_B[..., None], perf_A[..., None])     #(S,G,N), as performance_opp in P_r
  draw = {}
  for stat, wp, wo, v in (("kills", "w_p_k", "w_o_k", "v_k"), ("deaths", "w_p_d", "w_o_d", "v_d")):
    mu = (s[wp][:, None, None] * perf + s[wo][:, None, None] * perf_opp) * tp
    draw[stat] = np.maximum(mu + np.sqrt(s[v][:, None, None] * tp) * rng.standard_normal(mu.shape), 0)   #(S,G,N)
  P_quit = (1 - (1 - s["p_u"][:, None, None]) * (1 - s["p_r"][:, None, None] * norm.cdf(-(perf - perf_opp - s["m_q"][:, None, None]) / np.sqrt(s["v_q"][:, None, None])))).mean(0)   #(G,N), as P_quits
  P_win = np.where(team == 0, P_A[:, None], P_B[:, None])                   #(G,N) predicted P(this player's team wins)
  won = outcome[:, None] == team                                            #(G,N)
  quits = np.asarray(test["quits"])
  idx = np.minimum(np.searchsorted(ids, test["player"]), len(ids) - 1)      #(G,N) row of each test player (only valid where seen)
  exp = np.where(seen, n_games[idx], 0)                                     #(G,N) train games before this match
  cal = {"exp": [], "rate": {}, "len": []}

  print("\npaper-style calibration (per player slot, predicted vs actual):")
  print("  by train games:")
  for lo, hi in ((0, 0), (1, 1), (2, 4), (5, 9), (10, 10**6)):
    m = (exp >= lo) & (exp <= hi)
    cal["exp"].append((f"{lo}-{hi}" if hi < 10**6 else f"{lo}+", P_win[m].mean(), won[m].mean(), P_quit[m].mean(), quits[m].mean()))
    print(f"    {cal['exp'][-1][0]:>5s}: {m.sum():5d} slots  win rate predicted {P_win[m].mean():.3f} actual {won[m].mean():.3f}  |  quit rate predicted {P_quit[m].mean():.4f} actual {quits[m].mean():.4f}")
  for stat in ("kills", "deaths"):
    p_train = np.searchsorted(ids, train["player"].ravel())
    rate = (np.bincount(p_train, np.asarray(train[stat]).ravel()) / np.bincount(p_train, np.asarray(train["timeplayed"]).ravel()))[idx]   #(G,N) train rate per minute
    edges = np.quantile(rate[seen], [0.2, 0.4, 0.6, 0.8])
    q = np.digitize(rate, edges)
    cal["rate"][stat] = []
    print(f"  {stat} by previous {stat} rate (seen players, quintiles):")
    for k in range(5):
      m = seen & (q == k)
      cal["rate"][stat].append((rate[m].mean(), draw[stat][:, m].mean(), np.asarray(test[stat])[m].mean()))
      print(f"    rate {rate[m].min():.3f}-{rate[m].max():.3f}/min: {m.sum():5d} slots  predicted {draw[stat][:, m].mean():.2f}  actual {np.asarray(test[stat])[m].mean():.2f}")
  L = np.broadcast_to(np.asarray(test["L"])[:, None], tp.shape)
  edges = np.quantile(np.asarray(test["L"]), [0.2, 0.4, 0.6, 0.8])
  q = np.digitize(L, edges)
  print("  by match length (quintiles): mean and variance, predicted vs actual")
  for k in range(5):
    m = q == k
    row_k, row_d = (draw["kills"][:, m], np.asarray(test["kills"])[m]), (draw["deaths"][:, m], np.asarray(test["deaths"])[m])
    cal["len"].append((L[m].mean(), row_k[0].mean(), row_k[1].mean(), row_k[0].var(), row_k[1].var(), row_d[0].mean(), row_d[1].mean(), row_d[0].var(), row_d[1].var()))
    print(f"    L {L[m].min():5.1f}-{L[m].max():5.1f}: {m.sum():5d} slots  kills mean {row_k[0].mean():5.2f} vs {row_k[1].mean():5.2f}, var {row_k[0].var():5.2f} vs {row_k[1].var():5.2f}"
          f"  |  deaths mean {row_d[0].mean():5.2f} vs {row_d[1].mean():5.2f}, var {row_d[0].var():5.2f} vs {row_d[1].var():5.2f}")

  #4. skill vs rank (Spearman), players with a rank given
  if rank is not None:
    has = np.array([int(i) in rank for i in ids])
    r = np.array([rank.get(int(i), np.nan) for i in ids])
    rho_all = spearmanr(mean_skill[has], r[has]).statistic
    many = has & (n_games >= 5)
    rho_5 = spearmanr(mean_skill[many], r[many]).statistic
    print(f"\nskill vs rank: Spearman {rho_all:.3f} ({has.sum()} players); players with 5+ train games {rho_5:.3f} ({many.sum()})")

  if plot_dir is not None:
    os.makedirs(plot_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ok = [k for k in range(10) if (b == k).sum() >= 10]                     #bins with too few matches only add noise
    x = np.array([P_A[b == k].mean() for k in ok]); y = np.array([(outcome[b == k] == 0).mean() for k in ok]); n = np.array([(b == k).sum() for k in ok])
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax[0].errorbar(x, y, yerr=np.sqrt(y * (1 - y) / n), fmt="o", capsize=3, label="test matches (± 1 SE)")
    for xi, yi, ni in zip(x, y, n):
      ax[0].annotate(f"n={ni}", (xi, yi), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax[0].set_xlim(0.2, 0.8); ax[0].set_ylim(0.2, 0.8)
    ax[0].set_ylabel("observed team 0 win rate"); ax[0].legend(loc="upper left"); ax[0].set_title("Calibration (bins with 10+ matches)")
    ax[0].set_xlabel("predicted P(team 0 wins)")
    ax[1].hist(P_A, bins=40); ax[1].set_xlim(0.2, 0.8); ax[1].set_xlabel("predicted P(team 0 wins)"); ax[1].set_ylabel("matches"); ax[1].set_title("Predictions on test")
    fig.tight_layout(); fig.savefig(f"{plot_dir}/{name}_calibration.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].scatter(n_games, sd_skill, s=3, alpha=0.3); ax[0].set_xscale("log")
    ax[0].set_xlabel("train games"); ax[0].set_ylabel("posterior sd of skill"); ax[0].set_title("Skill uncertainty vs games")
    ax[1].hist(mean_skill, bins=60); ax[1].set_xlabel("posterior mean skill"); ax[1].set_title("Skill means across players")
    ax[2].hist(gap, bins=40); ax[2].set_xlabel("predicted team skill gap (team 0 - team 1)"); ax[2].set_title("Predicted gap per test match")
    fig.tight_layout(); fig.savefig(f"{plot_dir}/{name}_skill_spread.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, (stat, p, y) in zip(ax, (("kills", pred_k, actual_k), ("deaths", pred_d, actual_d))):
      a.scatter(p.ravel(), y.ravel() + np.random.default_rng(0).uniform(-0.3, 0.3, y.size), s=3, alpha=0.2)
      top = max(p.max(), y.max())
      a.plot([0, top], [0, top], "k--", lw=1)
      a.set_xlabel(f"expected {stat} (pre-match skill)"); a.set_ylabel(f"actual {stat} (jittered)"); a.set_title(f"Test {stat}")
    fig.tight_layout(); fig.savefig(f"{plot_dir}/{name}_kills_deaths.png", dpi=120); plt.close(fig)

    if rank is not None:
      fig, ax = plt.subplots(figsize=(6, 4.5))
      ax.scatter(r[has], mean_skill[has], s=3, alpha=0.2, label="all")
      ax.scatter(r[many], mean_skill[many], s=4, alpha=0.5, label="5+ train games")
      ax.set_xlabel("Deadlock rank"); ax.set_ylabel("posterior mean skill"); ax.legend()
      ax.set_title(f"Skill vs rank (Spearman {rho_all:.2f}, 5+ games {rho_5:.2f})")
      fig.tight_layout(); fig.savefig(f"{plot_dir}/{name}_skill_vs_rank.png", dpi=120); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))                         #main: kills/deaths by previous rate, kills by match length
    for a, stat in zip(ax[:2], ("kills", "deaths")):
      c = cal["rate"][stat]
      a.plot([x[0] for x in c], [x[1] for x in c], "o-", label="predicted"); a.plot([x[0] for x in c], [x[2] for x in c], "s--", label="observed")
      a.set_xlabel(f"previous {stat} per minute (train)"); a.set_ylabel(f"{stat} per game"); a.set_title(f"{stat.capitalize()} by previous {stat} rate"); a.legend()
    x = [c[0] for c in cal["len"]]
    ax[2].plot(x, [c[1] for c in cal["len"]], "o-", color="C0", label="mean predicted"); ax[2].plot(x, [c[2] for c in cal["len"]], "s--", color="C0", label="mean observed")
    ax[2].plot(x, [c[3] for c in cal["len"]], "o-", color="C1", label="variance predicted"); ax[2].plot(x, [c[4] for c in cal["len"]], "s--", color="C1", label="variance observed")
    ax[2].set_xlabel("match length (minutes)"); ax[2].set_title("Kills by match length"); ax[2].legend()
    fig.tight_layout(); fig.savefig(f"{plot_dir}/{name}_paper_calibration.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))                         #appendix: win and quit rate by experience, deaths by match length
    labels = [c[0] for c in cal["exp"]]
    for a, i, what in ((ax[0], 1, "win rate"), (ax[1], 3, "quit rate")):
      a.plot(labels, [c[i] for c in cal["exp"]], "o-", label="predicted"); a.plot(labels, [c[i + 1] for c in cal["exp"]], "s--", label="observed")
      a.set_xlabel("train games"); a.set_ylabel(what); a.set_title(f"{what.capitalize()} by experience"); a.legend()
    ax[0].set_ylim(0.4, 0.6)
    x = [c[0] for c in cal["len"]]
    ax[2].plot(x, [c[5] for c in cal["len"]], "o-", color="C0", label="mean predicted"); ax[2].plot(x, [c[6] for c in cal["len"]], "s--", color="C0", label="mean observed")
    ax[2].plot(x, [c[7] for c in cal["len"]], "o-", color="C1", label="variance predicted"); ax[2].plot(x, [c[8] for c in cal["len"]], "s--", color="C1", label="variance observed")
    ax[2].set_xlabel("match length (minutes)"); ax[2].set_title("Deaths by match length"); ax[2].legend()
    fig.tight_layout(); fig.savefig(f"{plot_dir}/{name}_paper_calibration_extra.png", dpi=150); plt.close(fig)
    print(f"\nplots written to {plot_dir}/{name}_*.png")
  return P_A, P_B
