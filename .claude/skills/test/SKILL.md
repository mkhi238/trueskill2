---
name: test
description: Run the TrueSkill2 unit tests (tests/test_data.py: data checks, model shapes, simulation and a tiny NUTS run) with pytest and report which pass or fail. Use when the user types /test or asks to run the tests.
---

# Run the unit tests

1. From the repo root (`/home/mukund/trueskill2`), run:

   ```bash
   cd /home/mukund/trueskill2 && .venv/bin/python -m pytest tests -v
   ```

   If arguments were passed to `/test` (e.g. a test name or `-k` expression), append them to the command.
   If pytest is missing from `.venv`, install it with `.venv/bin/python -m pip install pytest` and rerun.

2. Report the result as a table with one row per test function, in file order:

   | # | Test | What it checks | Result |
   |---|------|----------------|--------|
   | 1 | `test_valid_matches_pass` | Valid data passes and comes back unchanged | |
   | 2 | `test_valid_matches_give_finite_log_density` | Valid data gives a finite log density under the model (where NUTS starts) | |
   | 3 | `test_model_site_shapes` | `player_performance` is the (G,N) latent; `outcomes` (G,) and `kills`/`deaths`/`quits` (G,N) are scored as data | |
   | 4 | `test_player_order_does_not_change_log_density` | Reordering players inside a match gives the same log density (teams come from the team mask, not position) | |
   | 5 | `test_squad_max_raised_to_data` | `squadOffset` has `squad_max - 1` entries, and `squad_max` is raised to the data's largest squad | |
   | 6 | `test_simulate_matches` | `simulate_matches` gives valid matches with every result filled in, and `truth` holds only latents | |
   | 7 | `test_run_nuts_smoke` | A tiny NUTS run on the fixture finishes with finite samples (catches tracer errors) | |
   | 8 | `test_run_svi_smoke` | A tiny SVI run on the fixture keeps a finite loss, and its samples hold theta, `skill_init` and `skill_next` (what `evaluate.py` reads) | |
   | 9 | `test_missing_key_rejected` | A missing field is rejected | |
   | 10 | `test_unsorted_times_rejected` | Matches out of time order are rejected | |
   | 11 | `test_bad_outcome_rejected` | An outcome other than 0, 1 or 2 is rejected | |
   | 12 | `test_bad_squad_size_rejected` | A squad_size below 1 is rejected | |
   | 13 | `test_nonpositive_timeplayed_rejected` | A timeplayed of 0 or less is rejected | |
   | 14 | `test_negative_counts_rejected` | Negative kills or deaths are rejected | |
   | 15 | `test_bad_quits_rejected` | A quits value other than 0 or 1 is rejected | |
   | 16 | `test_bad_rosters_rejected` | A one-sided match or a duplicate player is rejected | |

   A test passes only if all its parametrized cases pass. If new tests were added to `tests/`, add rows for them.

3. For any failure, quote the assertion message from the pytest output and say which file and line it points to. Do not change code to make tests pass unless the user asks.
