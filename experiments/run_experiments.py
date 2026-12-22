"""Main experiment: python -m experiments.run_experiments [--reps 30] [--workers 6] [--logs data/*.csv]

Design (all seeded, resumable):
- for each log and repetition k = 0..K-1: case-level 70/30 split with seed k; NEAT seed k.
  Deterministic baselines (DFG, flower, IM) are evaluated on the same split -> paired by k.
- methods: DFG, flower, IM (noise 0.0), and NEAT variants optimising score A or B:
  NEAT-star, NEAT-dfg, NEAT-guided (star start, guided add-edge 50%), plus ablations of
  NEAT-star and NEAT-dfg: /no-spec (one species), /no-size (w_size=0 while optimising),
  /fixed-thr (lab fixed compatibility threshold 3.0, no adaptation).
- equal budget: population 50, 100 generations (+ initial) = 5050 individuals per NEAT run.
- every final model is scored with the STANDARD metrics (w_size=0.15, both score_A and score_B),
  so ablations that optimise something else stay comparable, on FRESH walks (EVAL_WALKS walks,
  seed EVAL_SEED, the same for every method incl. baselines; IM play-out uses the same seed/count).
  The 500-walk optimisation numbers appear only in the histories and, for the robustness check,
  in the column opt_precision_soft (train soft precision on the optimisation walks).
Outputs (results/ is gitignored):
  results/runs.csv                         one row per (log, rep, method, objective)
  results/history/<log>/<method>__<obj>__rep<k>.csv   per-generation history
  results/genomes/<log>/<method>__<obj>__rep<k>.json  best genome (labels, edges)
A run is complete once its row is in runs.csv; completed keys are skipped on restart.
"""
import argparse
import glob
import json
import math
import os
import time
import warnings
from functools import lru_cache
from multiprocessing import Pool

import pandas as pd

from src.baselines import inductive_miner_baseline
from src.graph_model import START_ID, END_ID, dfg_genome, flower_genome
from src.logio import load_traces, split_by_case, log_name
from src.metrics import LogContext, evaluate, W_PREC
from src.neat_pm.evolution import NeatConfig, run_neat

OUT = "results"
POP, GENS, TEST_FRAC = 50, 100, 0.3
EVAL_WALKS, EVAL_SEED = 2000, 1
NEAT = {  # name -> (NeatConfig overrides, optimisation-context overrides)
    "NEAT-star": (dict(start="star"), {}),
    "NEAT-dfg": (dict(start="dfg"), {}),
    "NEAT-guided": (dict(start="star", guided_add=0.5), {}),
}
for base in ("star", "dfg"):
    NEAT[f"NEAT-{base}/no-spec"] = (dict(start=base, compatibility_threshold=math.inf, target_species=0), {})
    NEAT[f"NEAT-{base}/no-size"] = (dict(start=base), dict(w_size=0.0))
    NEAT[f"NEAT-{base}/fixed-thr"] = (dict(start=base, compatibility_threshold=3.0, target_species=0), {})
OBJECTIVES = ("A", "B")
COLUMNS = ["log", "rep", "method", "objective", "split_seed", "seed", "train_cases", "test_cases",
           "score_A", "score_B", "score", "train_fitness", "test_fitness", "precision_soft",
           "test_precision_soft", "precision_exact", "test_precision_exact", "precision_bigram",
           "test_precision_bigram", "train_accept", "test_accept", "nodes", "edges", "dup_nodes",
           "size_penalty", "runtime", "unique_evals", "cache_hits", "individuals", "pop_size",
           "generations", "final_species", "opt_precision_soft"]


@lru_cache(maxsize=None)
def split(path, rep):
    train, test = split_by_case(load_traces(path), TEST_FRAC, seed=rep)
    return train, test


def dup_nodes(g):
    """Extra copies of activity labels among nodes reachable from START."""
    r = g._reach(START_ID, g.succ()) - {START_ID, END_ID}
    return len(r) - len({g.labels[n] for n in r})


def base_row(path, rep, method, objective, train, test):
    return dict(log=log_name(path), rep=rep, method=method, objective=objective,
                split_seed=rep, train_cases=len(train), test_cases=len(test))


def eval_ctx(train, **kw):
    return LogContext(train, n_walks=EVAL_WALKS, seed=EVAL_SEED, **kw)


def run_baselines(path, rep):
    train, test = split(path, rep)
    ctx, tctx = eval_ctx(train), LogContext(test)
    rows = []
    for method, g in (("DFG", dfg_genome(train)), ("flower", flower_genome(ctx.activities))):
        t0 = time.time()
        r = evaluate(g, train, test, ctx, tctx)
        rows.append(dict(base_row(path, rep, method, "-", train, test), **r,
                         dup_nodes=dup_nodes(g), runtime=time.time() - t0))
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        im = inductive_miner_baseline(train, test, ctx, noise=0.0, test_ctx=tctx,
                                      n_walks=EVAL_WALKS, seed=EVAL_SEED)
    rows.append(dict(base_row(path, rep, "IM", "-", train, test), **im, runtime=time.time() - t0))
    return rows, [], []


def run_neat_task(path, rep, method, objective):
    train, test = split(path, rep)
    cfg_kw, ctx_kw = NEAT[method]
    opt_ctx = LogContext(train, w_prec=W_PREC[objective], **ctx_kw)
    cfg = NeatConfig(pop_size=POP, generations=GENS, seed=rep, **cfg_kw)
    res = run_neat(train, cfg, opt_ctx)
    g = res.best.genome
    r = evaluate(g, train, test, eval_ctx(train, w_prec=W_PREC[objective]), LogContext(test))
    row = dict(base_row(path, rep, method, objective, train, test), **r, dup_nodes=dup_nodes(g),
               seed=rep, runtime=res.runtime, unique_evals=res.evaluations, cache_hits=res.cache_hits,
               individuals=res.evaluations + res.cache_hits, pop_size=POP, generations=GENS,
               final_species=res.history[-1]["species"],
               opt_precision_soft=res.best.metrics["precision_soft"])
    genome = dict(labels={str(k): v for k, v in g.labels.items()},
                  edges=[[s, t] for s, t in sorted(g.edges)])
    return [row], res.history, genome


def task(args):
    path, rep, method, objective = args
    if method == "baselines":
        return args, run_baselines(path, rep)
    return args, run_neat_task(path, rep, method, objective)


def done_keys(runs_csv):
    if not os.path.exists(runs_csv):
        return set()
    df = pd.read_csv(runs_csv, usecols=["log", "rep", "method", "objective"])
    return set(map(tuple, df.astype(str).values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--logs", nargs="+", default=sorted(glob.glob("data/*.csv")))
    ap.add_argument("--methods", nargs="+", default=list(NEAT))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    runs_csv = os.path.join(a.out, "runs.csv")
    os.makedirs(a.out, exist_ok=True)
    done = done_keys(runs_csv)
    tasks = []
    for p in a.logs:
        for rep in range(a.reps):
            if (log_name(p), str(rep), "DFG", "-") not in done:
                tasks.append((p, rep, "baselines", "-"))
            tasks += [(p, rep, m, o) for m in a.methods for o in OBJECTIVES
                      if (log_name(p), str(rep), m, o) not in done]
    print(f"{len(tasks)} tasks to run ({len(done)} rows already done), {a.workers} workers", flush=True)
    t0, n = time.time(), 0
    with Pool(a.workers) as pool:
        for (p, rep, m, o), (rows, hist, genome) in pool.imap_unordered(task, tasks):
            name, tag = log_name(p), f"{m.replace('/', '_')}__{o}__rep{rep}"
            if hist:
                os.makedirs(os.path.join(a.out, "history", name), exist_ok=True)
                pd.DataFrame(hist).to_csv(os.path.join(a.out, "history", name, tag + ".csv"), index=False)
                os.makedirs(os.path.join(a.out, "genomes", name), exist_ok=True)
                with open(os.path.join(a.out, "genomes", name, tag + ".json"), "w") as f:
                    json.dump(genome, f)
            df = pd.DataFrame(rows)
            extra = [c for c in df.columns if c not in COLUMNS]
            assert not extra, f"unexpected columns {extra}"
            df.reindex(columns=COLUMNS).to_csv(runs_csv, mode="a", index=False,
                                               header=not os.path.exists(runs_csv))
            n += 1
            if n % 20 == 0 or n == len(tasks):
                el = time.time() - t0
                print(f"{n}/{len(tasks)} done, {el / 60:.1f} min elapsed, "
                      f"~{el / n * (len(tasks) - n) / 60:.1f} min left", flush=True)


if __name__ == "__main__":
    main()
