"""python -m experiments.run_baselines data/*.csv [--no-im]
-> results/baselines.csv (one row per log x method) and results/log_stats.csv.
Split: fixed case-level 70/30 split, seed 0 (the same split the NEAT runs use)."""
import os
import sys
import warnings

import pandas as pd

from src.baselines import dfg_baseline, flower_baseline, star_baseline, inductive_miner_baseline
from src.logio import load_traces, split_by_case, describe, log_name
from src.metrics import LogContext

COLS = ["log", "method", "score", "train_fitness", "test_fitness", "precision_soft",
        "precision_exact", "precision_bigram", "train_accept", "test_accept", "nodes", "edges"]


def main(paths, use_im=True):
    rows, stats = [], []
    for p in paths:
        name = log_name(p)
        traces = load_traces(p)
        train, test = split_by_case(traces, 0.3, seed=0)
        ctx = LogContext(train)
        stats.append(dict(log=name, **describe(traces), train_cases=len(train), test_cases=len(test),
                          walk_cap=ctx.walk_cap, dfg_size=ctx.dfg_size))
        for method, fn in (("DFG", dfg_baseline), ("flower", flower_baseline), ("star", star_baseline)):
            rows.append(dict(log=name, method=method, **fn(train, test, ctx)))
        if use_im:
            for noise in (0.0, 0.2):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = inductive_miner_baseline(train, test, ctx, noise=noise)
                rows.append(dict(log=name, method=f"IM_{noise}", **r))
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows).reindex(columns=COLS)
    df.to_csv("results/baselines.csv", index=False)
    pd.DataFrame(stats).to_csv("results/log_stats.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(pd.DataFrame(stats).to_string(index=False), "\n")
        print(df.to_string(index=False))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args, use_im="--no-im" not in sys.argv)
