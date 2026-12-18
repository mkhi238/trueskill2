#Unit tests for the `matches` data fed to NUTS(trueskill2_model)
#Run from the repo root: .venv/bin/python -m pytest tests

import copy
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro import handlers
from numpyro.infer.util import log_density
from pydantic import ValidationError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import model                                   # noqa: E402
from infer import InferTrueSkill2                # noqa: E402
from data.data_generator import validate_matches              # noqa: E402


def make_player(i, team, squad_size=1, timeplayed=30.0, kills=5.0, deaths=3.0, quits=0):
  return {"player": i, "team": team, "squad_size": squad_size, "timeplayed": timeplayed,
          "kills": kills, "deaths": deaths, "quits": quits}


#3 matches, 4 players, 2v2, sorted by time; includes a 0-kill player (censored branch) and a party of 2
@pytest.fixture
def matches():
  return [
    {"time": 0.0, "L": 30.0, "outcome": 0, "players": [
      make_player(0, 0, squad_size=2), make_player(1, 0, squad_size=2),
      make_player(2, 1), make_player(3, 1, kills=0.0)]},
    {"time": 1.0, "L": 25.0, "outcome": 1, "players": [
      make_player(0, 0, timeplayed=25.0), make_player(2, 0, timeplayed=25.0),
      make_player(1, 1, timeplayed=25.0), make_player(3, 1, timeplayed=10.0, quits=1)]},
    {"time": 3.0, "L": 30.0, "outcome": 2, "players": [
      make_player(0, 0), make_player(3, 0), make_player(1, 1), make_player(2, 1)]},
  ]


def test_valid_matches_pass(matches):
  assert validate_matches(matches) == matches


#match dicts -> the model's arguments: (G,N) per-player arrays, (G,) per-match arrays, squad_max
def to_model_args(matches):
  per_player = lambda key: jnp.asarray([[pl[key] for pl in m["players"]] for m in matches])
  per_match = lambda key: jnp.asarray([m[key] for m in matches])
  squad_size = np.asarray([[pl["squad_size"] for pl in m["players"]] for m in matches])   #NumPy, as in infer.run_nuts
  return (np.asarray([[pl["player"] for pl in m["players"]] for m in matches]), per_match("time"), per_player("team"), per_match("L"), per_player("timeplayed"),
          per_player("kills"), per_player("deaths"), per_player("quits"), squad_size, per_match("outcome"),
          int(squad_size.max()))


#run the model once with fixed data and return its trace and the latent values it drew
def prior_draw(args, seed=0):
  trace = handlers.trace(handlers.seed(model.trueskill2_model, jax.random.PRNGKey(seed))).get_trace(*args)
  params = {name: site["value"] for name, site in trace.items()
            if site["type"] == "sample" and not site["is_observed"]}
  return trace, params


def test_valid_matches_give_finite_log_density(matches):
  #Draw one point from the prior, then score the data there: this is the potential NUTS starts from
  args = to_model_args(validate_matches(matches))
  _, params = prior_draw(args)
  logp, _ = log_density(model.trueskill2_model, args, {}, params)
  assert jnp.isfinite(logp)


def test_model_site_shapes(matches):
  #performance is the one (G,N) latent; outcomes (G,) and kills/deaths/quits (G,N) are scored as data
  trace, _ = prior_draw(to_model_args(matches))
  G, N = 3, 4
  assert trace["player_performance"]["value"].shape == (G, N) and not trace["player_performance"]["is_observed"]
  assert trace["outcomes"]["value"].shape == (G,) and trace["outcomes"]["is_observed"]
  for name in ("kills", "deaths", "quits"):
    assert trace[name]["value"].shape == (G, N) and trace[name]["is_observed"]


def test_player_order_does_not_change_log_density(matches):
  #P_r finds teams with the team mask, so reordering players inside a match must give the same log density
  args = to_model_args(matches)
  _, params = prior_draw(args)
  logp, _ = log_density(model.trueskill2_model, args, {}, params)

  reordered = copy.deepcopy(matches)
  for m in reordered:
    m["players"].reverse()
  params_reordered = dict(params, player_performance=params["player_performance"][:, ::-1])
  logp_reordered, _ = log_density(model.trueskill2_model, to_model_args(reordered), {}, params_reordered)
  assert jnp.allclose(logp, logp_reordered, rtol=1e-5)


@pytest.mark.parametrize("squad_max, expected", [(1, 1), (6, 5)])
def test_squad_max_raised_to_data(matches, squad_max, expected):
  #one squadOffset per squad size 2..squad_max; the fixture has a party of 2, so squad_max is raised to at least 2
  args = to_model_args(matches)[:-1] + (squad_max,)
  _, params = prior_draw(args)
  assert params["squadOffset"].shape == (expected,)


def test_simulate_matches():
  #simulated matches pass validation, every result is filled in, and truth holds the latents only
  sim = InferTrueSkill2(n_players=6, n_matches=5, team_size=2, match_length=1.0, lam=2.0, seed=0)
  matches, truth = sim.simulate_matches()
  assert len(matches) == 5
  for m in matches:
    assert m["outcome"] in (0, 1, 2)
    for pl in m["players"]:
      assert pl["kills"] >= 0 and pl["deaths"] >= 0 and pl["quits"] in (0, 1)
  assert truth["player_performance"].shape == (5, 4)
  assert not any(name.startswith(("outcomes", "kills", "deaths", "quits")) for name in truth)


def test_run_nuts_smoke(matches):
  #a tiny NUTS run on the fixture: catches tracer errors (e.g. jnp data used as Python ints) and gives finite samples
  sim = InferTrueSkill2(n_players=4, n_matches=3, team_size=2, match_length=30.0, lam=2.0, seed=0)
  sim.matches = validate_matches(matches)
  keys = ("player", "time", "team", "L", "timeplayed", "kills", "deaths", "quits", "squad_size", "outcome")
  sim.data = dict(zip(keys, to_model_args(sim.matches)))      #same order as to_model_args; zip drops its squad_max
  mcmc = sim.run_nuts(sim.data, num_warmup=10, num_samples=10, num_chains=1, seed=0, thinning=1)
  samples = mcmc.get_samples()
  assert samples["player_performance"].shape == (10, 3, 4)
  assert all(jnp.isfinite(v).all() for v in samples.values())


def test_run_svi_smoke(matches):
  #a tiny SVI run on the fixture: the loss stays finite, and the samples hold theta and the skill sites evaluate.py reads
  sim = InferTrueSkill2()
  keys = ("player", "time", "team", "L", "timeplayed", "kills", "deaths", "quits", "squad_size", "outcome")
  data = dict(zip(keys, to_model_args(validate_matches(matches))))
  result, samples = sim.run_svi(data, num_steps=20, num_samples=10, seed=0)
  assert result.losses.shape == (20,) and jnp.isfinite(result.losses).all()
  assert set(samples) == set(model.theta) | {"skill_init", "skill_next"}
  assert samples["skill_init"].shape == (10, 4)          #4 players
  assert samples["skill_next"].shape == (10, 2, 4)       #most games per player is 3 -> 2 later skills
  assert all(jnp.isfinite(v).all() for v in samples.values())


def test_missing_key_rejected(matches):
  del matches[1]["players"][2]["kills"]
  with pytest.raises(ValidationError, match="kills\n  Field required"):
    validate_matches(matches)


def test_unsorted_times_rejected(matches):
  matches[1], matches[2] = matches[2], matches[1]
  with pytest.raises(ValidationError, match="not sorted"):
    validate_matches(matches)


@pytest.mark.parametrize("outcome", [-1, 3])
def test_bad_outcome_rejected(matches, outcome):
  matches[0]["outcome"] = outcome
  with pytest.raises(ValidationError, match="outcome\n  Input should be 0, 1 or 2"):
    validate_matches(matches)


@pytest.mark.parametrize("squad_size", [0, -1])
def test_bad_squad_size_rejected(matches, squad_size):
  matches[0]["players"][0]["squad_size"] = squad_size
  with pytest.raises(ValidationError, match="squad_size"):
    validate_matches(matches)


@pytest.mark.parametrize("timeplayed", [0.0, -5.0])
def test_nonpositive_timeplayed_rejected(matches, timeplayed):
  matches[2]["players"][1]["timeplayed"] = timeplayed
  with pytest.raises(ValidationError, match="timeplayed"):
    validate_matches(matches)


@pytest.mark.parametrize("field", ["kills", "deaths"])
def test_negative_counts_rejected(matches, field):
  matches[0]["players"][3][field] = -1.0
  with pytest.raises(ValidationError, match=field):
    validate_matches(matches)


@pytest.mark.parametrize("quits", [2, -1])
def test_bad_quits_rejected(matches, quits):
  matches[1]["players"][0]["quits"] = quits
  with pytest.raises(ValidationError, match="quits"):
    validate_matches(matches)


@pytest.mark.parametrize("problem", ["one_sided", "duplicate_player"])
def test_bad_rosters_rejected(matches, problem):
  if problem == "one_sided":
    #No opponents -> p_opp_i divides by zero
    for player in matches[0]["players"]:
      player["team"] = 0
    expected = "both teams"
  else:
    #Same player twice -> duplicate NumPyro site names p_{g}_{i}
    matches[2]["players"].append(copy.deepcopy(matches[2]["players"][0]))
    expected = "appear twice"
  with pytest.raises(ValidationError, match=expected):
    validate_matches(matches)
