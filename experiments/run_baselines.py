"""python -m experiments.run_baselines data/log.xes [more logs] -> results/baselines.csv"""
import sys, os, pandas as pd
from src.logio import load_traces, split_by_case
from src.baselines import dfg_baseline, inductive_miner_baseline

rows = []
for p in sys.argv[1:]:
    traces = load_traces(p, min_activity_freq=5)
    train, test = split_by_case(traces, 0.3, seed=0)
    r = dfg_baseline(train, test); rows.append(dict(log=os.path.basename(p), method="DFG", **r))
    for noise in (0.0, 0.2):
        r = inductive_miner_baseline(train, test, noise); rows.append(dict(log=os.path.basename(p), method=f"IM_{noise}", **r))
    print(pd.DataFrame(rows).tail(3).to_string(), flush=True)
os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv("results/baselines.csv", index=False)
