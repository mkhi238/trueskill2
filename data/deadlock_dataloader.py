import duckdb
import numpy as np

#the parquet written by data/deadlock_dataimport.py, on the Windows D: drive (mounted at /mnt/d in WSL)
DATA_FILE = "/mnt/d/trueskill2_data/deadlock_sample.parquet"

rows = duckdb.sql(f"""
    SELECT match_id,
           epoch(start_time) / 86400.0                     AS time,        -- days
           L / 60.0                                        AS L,           -- minutes
           CASE outcome WHEN 'Team0' THEN 0 ELSE 1 END     AS outcome,
           player,
           CASE team WHEN 'Team0' THEN 0 ELSE 1 END        AS team,
           kills, deaths, quits::INT AS quits, squad_size,
           timeplayed / 60.0                               AS timeplayed   -- minutes
    FROM '{DATA_FILE}'
    WHERE match_id IN (SELECT match_id FROM '{DATA_FILE}' GROUP BY match_id HAVING count(*) = 12)
    AND match_id IN (SELECT match_id FROM '{DATA_FILE}' WHERE player IN (SELECT player FROM '{DATA_FILE}' GROUP BY player HAVING COUNT(*) >= 10))
    ORDER BY time, match_id, team, player_slot
""").fetchnumpy()

rows['time'] = rows['time'] - rows['time'].min()
n_matches = len(rows["match_id"]) // 12 #total number of matches
split_idx = 0.9
cut = int(n_matches * split_idx) * 12
train_split = {k: v[:cut] for k, v in rows.items()}
test_split  = {k: v[cut:] for k, v in rows.items()}


#flat (12 rows per match) -> (G,12) per player, (G,) per match 
per_match = ("time", "L", "outcome")
for i in train_split.keys():
    if i in per_match:
        train_split[i] = train_split[i][::12] #keep every 12th value
    else:
        train_split[i] = train_split[i].reshape(-1, 12)

for i in test_split.keys():
    if i in per_match:
        test_split[i] = test_split[i][::12] #keep every 12th value
    else:
        test_split[i] = test_split[i].reshape(-1, 12)