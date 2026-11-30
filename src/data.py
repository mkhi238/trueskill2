#Pydantic schema for `matches` (data format in model.py, second docstring), checked before it goes to NUTS(trueskill2_model)
#Every constraint guards a place where bad data would make the model crash, silently mis-index, or give log_prob = -inf / NaN

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

from model import SQUAD_MAX


class Player(BaseModel):
  model_config = ConfigDict(extra="forbid")

  player: int                                         #player id
  team: Literal[0, 1]                                 #0 = team A, 1 = team B
  squad_size: int = Field(ge=1, le=SQUAD_MAX)         #indexes squadOffset
  timeplayed: float = Field(gt=0)                     #std = sqrt(v * timeplayed)
  kills: float = Field(ge=0)                          #censored at 0, so counts are >= 0
  deaths: float = Field(ge=0)
  quits: Literal[0, 1]                                #Bernoulli observation


class Match(BaseModel):
  model_config = ConfigDict(extra="forbid")

  time: float
  L: float = Field(gt=0)                              #TA, TB divide by L
  outcome: Literal[0, 1, 2]                           #Categorical over (A wins, B wins, draw)
  players: list[Player]

  @model_validator(mode="after")
  def check_players(self):
    ids = [p.player for p in self.players]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:                                         #duplicate site names p_{g}_{i}
      raise ValueError(f"players {dupes} appear twice")
    teams = {p.team for p in self.players}
    if teams != {0, 1}:                               #p_opp_i divides by the opponents' total time
      raise ValueError(f"both teams need at least one player, got teams {sorted(teams)}")
    return self


class Matches(RootModel[list[Match]]):
  root: list[Match] = Field(min_length=1)

  @model_validator(mode="after")
  def check_sorted(self):
    for g in range(1, len(self.root)):
      if self.root[g].time < self.root[g - 1].time:   #P_s needs time order (time_diff >= 0)
        raise ValueError(f"match {g} not sorted by time ({self.root[g].time} < {self.root[g - 1].time})")
    return self


#Validates matches and returns it as plain dicts (the form trueskill2_model reads); raises pydantic.ValidationError (a ValueError) if invalid
def validate_matches(matches):
  return Matches.model_validate(matches).model_dump()
