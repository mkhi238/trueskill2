import os
import duckdb

#save to the Windows D: drive (mounted at /mnt/d in WSL)
OUT_DIR = "/mnt/d/trueskill2_data"
OUT_FILE = os.path.join(OUT_DIR, "deadlock_sample.parquet")
os.makedirs(OUT_DIR, exist_ok=True)   #COPY does not create folders

#the 10 newest lake residual files, read directly (querying lake.match_player stalled)
BASE = "https://data.deadlock-api.com/v1/tables/match_player/g3/residual/"
SRC_FILE = [BASE + name + "-f328e16f5fb5.parquet" for name in [
  "20261215T040333Z-20261215T050033Z",
  "20261215T050033Z-20261215T060433Z",
  "20261215T060433Z-20261215T071933Z",
  "20261215T071933Z-20261215T084033Z",
  "20261215T084033Z-20261215T101233Z",
  "20261215T101233Z-20261215T114833Z",
  "20261215T114833Z-20261215T132133Z",
  "20261215T132133Z-20261215T144652Z",
  "20261215T144652Z-20261215T160052Z",
  "20261215T160052Z-20261215T171100Z",
]]

con = duckdb.connect()
con.execute("""
            INSTALL httpfs;   LOAD httpfs;
            """)

con.execute(f"""
            COPY
            
            (SELECT DISTINCT
            duration_s AS L,
            winning_team AS outcome,
            team AS team,
            kills AS kills,
            deaths AS deaths,
            1 AS squad_size,
            CASE WHEN abandon_match_time_s > 0 THEN abandon_match_time_s ELSE duration_s END AS timeplayed,
            abandon_match_time_s > 0 AS quits,
            account_id AS player,
            match_id,
            start_time,
            game_mode,
            player_slot
            
            FROM read_parquet({SRC_FILE})
            
            WHERE
            match_mode = 'Ranked'
            AND winning_team != 'Spectator'
            AND team != 'Spectator'
            AND match_outcome != 'Error'
            AND game_mode  = 'Normal'
            AND start_time >= '2026-12-01'
            AND match_id IN (
              SELECT match_id
              FROM read_parquet({SRC_FILE})
              WHERE account_id IN (
                SELECT account_id
                FROM read_parquet({SRC_FILE})
                WHERE 
                match_mode = 'Ranked'
                AND winning_team != 'Spectator'
                AND team != 'Spectator'
                AND match_outcome != 'Error'
                AND game_mode = 'Normal'
                AND start_time >= '2026-12-01'
                GROUP BY account_id
                HAVING COUNT(DISTINCT match_id) >= 5
              )
            )
            
            
            ORDER BY start_time, 
            match_id, 
            team, 
            player_slot
            )
            
            TO '{OUT_FILE}' (FORMAT PARQUET);
                      
            """)