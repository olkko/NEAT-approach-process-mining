"""Summary tables + paired significance tests.
python -m analysis.stats [results/runs.csv] -> reports/tables/*.csv|*.md

Pairing: rows are paired by (log, rep): the same split, the same NEAT seed; deterministic
baselines (objective "-") are paired with NEAT runs of either objective.
Tests per (objective, log, comparison, metric), on the K paired differences d = a - b:
  - Wilcoxon signed-rank (two-sided, zero differences dropped; p = 1 if all d == 0)
  - sign test (two-sided binomial on the non-zero differences)
  - effect size: matched-pairs rank-biserial r = (R+ - R-) / (R+ + R-) in [-1, 1]
  - Holm correction within each objective's family (all logs x comparisons x metrics),
    separately for each test.
Significant = Holm-corrected Wilcoxon p < 0.05.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest, rankdata

OUT = "reports/tables"
ALPHA = 0.05
METRICS = {"test_fitness": "test soft fitness", "test_precision_soft": "test soft precision",
           "size": "size (nodes+edges)"}
COMPARISONS = [("NEAT-dfg", "DFG"), ("NEAT-star", "DFG"), ("NEAT-guided", "NEAT-star"),
               ("NEAT-dfg/no-spec", "NEAT-dfg"), ("NEAT-dfg/no-size", "NEAT-dfg"),
               ("NEAT-dfg/fixed-thr", "NEAT-dfg"), ("NEAT-star/no-spec", "NEAT-star"),
               ("NEAT-star/no-size", "NEAT-star"), ("NEAT-star/fixed-thr", "NEAT-star")]
IM_COMPARISONS = [("IM", "DFG"), ("NEAT-dfg", "IM")]       # accept rate + precision only
IM_METRICS = {"test_accept": "test accept rate", "test_precision_soft": "test soft precision"}
SUMMARY_COLS = ["train_fitness", "test_fitness", "precision_soft", "test_precision_soft",
                "test_precision_exact", "test_precision_bigram", "train_accept", "test_accept",
                "nodes", "edges", "size", "dup_nodes", "score_A", "score_B", "runtime"]
MAIN = ["DFG", "flower", "IM", "NEAT-star", "NEAT-dfg", "NEAT-guided"]


def load(path="results/runs.csv"):
    df = pd.read_csv(path)
    df["size"] = df["nodes"] + df["edges"]
    return df


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_test(d):
    d = np.asarray(d, float)
    nz = d[d != 0]
    if len(nz) == 0:
        return dict(p_wilcoxon=1.0, p_sign=1.0, rank_biserial=0.0, n_nonzero=0, n_pos=0)
    ranks = rankdata(np.abs(nz))
    rp, rm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    return dict(p_wilcoxon=float(wilcoxon(nz, zero_method="wilcox").pvalue),
                p_sign=float(binomtest(int((nz > 0).sum()), len(nz), 0.5).pvalue),
                rank_biserial=float((rp - rm) / (rp + rm)), n_nonzero=len(nz), n_pos=int((nz > 0).sum()))


def side(df, method, objective):
    s = df[df.method == method]
    return s if s.objective.eq("-").all() else s[s.objective == objective]


def verdict(r):
    if not r.significant:
        return "no significant difference"
    d = r.median_diff if r.median_diff != 0 else r.mean_diff
    if r.metric.startswith("size"):
        return f"{r.a} {'smaller' if d < 0 else 'larger'}"
    return f"{r.a} {'higher' if d > 0 else 'lower'}"


def compare(df):
    rows = []
    for obj in ("A", "B"):
        for log in sorted(df.log.unique()):
            d = df[df.log == log]
            for comps, metrics in ((COMPARISONS, METRICS), (IM_COMPARISONS, IM_METRICS)):
                for a, b in comps:
                    sa, sb = side(d, a, obj), side(d, b, obj)
                    if sa.empty or sb.empty:
                        continue
                    for m, mname in metrics.items():
                        j = sa.set_index("rep")[[m]].rename(columns={m: "a"}).join(
                            sb.set_index("rep")[[m]].rename(columns={m: "b"}), how="inner").dropna()
                        if j.empty:
                            continue
                        diff = j.a - j.b
                        rows.append(dict(objective=obj, log=log, a=a, b=b, metric=mname, n=len(j),
                                         median_a=j.a.median(), median_b=j.b.median(),
                                         median_diff=diff.median(), mean_diff=diff.mean(),
                                         **paired_test(diff)))
    res = pd.DataFrame(rows)
    for obj in res.objective.unique():
        k = res.objective == obj
        res.loc[k, "p_wilcoxon_holm"] = holm(res.loc[k, "p_wilcoxon"])
        res.loc[k, "p_sign_holm"] = holm(res.loc[k, "p_sign"])
    res["significant"] = res.p_wilcoxon_holm < ALPHA
    res["verdict"] = [verdict(r) for r in res.itertuples()]
    return res


def robustness(df):
    n = df[df.method.str.startswith("NEAT") & df.opt_precision_soft.notna()].copy()
    if n.empty:
        return pd.DataFrame()
    n["diff"] = n.opt_precision_soft - n.precision_soft
    return n.groupby(["log", "method", "objective"])["diff"].agg(
        mean_diff="mean", max_abs_diff=lambda s: s.abs().max()).reset_index()


def md(df, floatfmt="{:.3f}"):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    fmt = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def headline_table(df, objective):
    """mean ± std (median) of the headline metrics, baselines + main NEAT variants."""
    d = df[df.method.isin(MAIN) & df.objective.isin(["-", objective])]
    cols = {"train_fitness": "train fit", "test_fitness": "test fit", "precision_soft": "train prec",
            "test_precision_soft": "test prec", "test_accept": "test acc", "size": "size",
            "dup_nodes": "dup nodes"}
    g = d.groupby(["log", "method"])[list(cols)]
    m, s, q = g.mean(), g.std(), g.median()
    t = pd.DataFrame(index=m.index)
    for c, name in cols.items():
        f = "{:.1f} ± {:.1f} ({:.0f})" if c in ("size", "dup_nodes") else "{:.3f} ± {:.3f} ({:.3f})"
        t[name] = ["–" if np.isnan(a) else f.format(a, b, c_) for a, b, c_ in zip(m[c], s[c], q[c])]
    t = t.reset_index()
    t["_o"] = t.method.map({k: i for i, k in enumerate(MAIN)})
    return t.sort_values(["log", "_o"]).drop(columns="_o").reset_index(drop=True)


def main(path="results/runs.csv"):
    os.makedirs(OUT, exist_ok=True)
    df = load(path)
    g = df.groupby(["log", "method", "objective"])[SUMMARY_COLS]
    g.mean().round(4).to_csv(f"{OUT}/summary_mean.csv")
    g.std().round(4).to_csv(f"{OUT}/summary_std.csv")
    g.median().round(4).to_csv(f"{OUT}/summary_median.csv")
    ga = df.groupby(["method", "objective"])[SUMMARY_COLS]
    agg = ga.mean().round(3).astype(str) + " ± " + ga.std().round(3).astype(str)
    agg.to_csv(f"{OUT}/aggregate_mean_std.csv")
    ga.median().round(4).to_csv(f"{OUT}/aggregate_median.csv")
    tests = compare(df)
    tests.round(6).to_csv(f"{OUT}/paired_tests.csv", index=False)
    rob = robustness(df)
    rob.round(4).to_csv(f"{OUT}/robustness_walks.csv", index=False)
    with open(f"{OUT}/tables.md", "w") as f:
        for obj in ("A", "B"):
            f.write(f"## Headline metrics, objective {obj} (mean ± std (median), {df.rep.nunique()} reps)\n\n")
            f.write(md(headline_table(df, obj)) + "\n\n")
        f.write("## Aggregate across logs (mean ± std over all runs and logs)\n\n")
        f.write(md(agg[["train_fitness", "test_fitness", "precision_soft", "test_precision_soft",
                        "size", "runtime"]]) + "\n\n")
        for obj in ("A", "B"):
            t = tests[tests.objective == obj][["log", "a", "b", "metric", "median_a", "median_b",
                                               "median_diff", "rank_biserial", "n_pos", "n_nonzero",
                                               "p_wilcoxon_holm", "p_sign_holm", "verdict"]]
            f.write(f"## Paired tests, objective {obj} (Holm-corrected within objective)\n\n")
            f.write(md(t, "{:.4g}") + "\n\n")
        if not rob.empty:
            f.write("## Robustness: optimisation walks (500, seed 0) minus fresh walks (2000, seed 1)\n\n")
            f.write(md(rob) + "\n")
    print(f"wrote {OUT}/ ({len(df)} runs, {len(tests)} tests, "
          f"{int(tests.significant.sum())} significant after Holm)")
    return df, tests


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
