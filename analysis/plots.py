"""Figures for the report: python -m analysis.plots [results] -> reports/figures/*.png

Colours (validated reference palette, first three categorical slots, fixed per method):
NEAT-star blue, NEAT-dfg orange, NEAT-guided aqua; baselines are neutral greys with their own
marker shapes. Ablations reuse their base method's hue with a different line style.
Curves are best-so-far values per run (optimisation walks), aggregated as median and IQR
over repetitions.
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from analysis.stats import load

OUT = "reports/figures"
COLOR = {"NEAT-star": "#257de0", "NEAT-dfg": "#f47230", "NEAT-guided": "#00b894",
         "DFG": "#4d4d4d", "IM": "#8c8c8c", "flower": "#b3b3b3"}
MARKER = {"DFG": "s", "IM": "D", "flower": "^", "NEAT-star": "o", "NEAT-dfg": "o", "NEAT-guided": "o"}
MAIN_NEAT = ["NEAT-star", "NEAT-dfg", "NEAT-guided"]
BOX_METHODS = ["DFG", "flower", "IM", "NEAT-star", "NEAT-dfg", "NEAT-guided"]
TEXT, GRID = "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 130})


def load_histories(results="results"):
    frames = []
    for f in glob.glob(os.path.join(results, "history", "*", "*.csv")):
        log = os.path.basename(os.path.dirname(f))
        method, obj, rep = os.path.basename(f)[:-4].split("__")
        h = pd.read_csv(f)
        h["log"], h["method"], h["objective"], h["rep"] = log, method.replace("_", "/"), obj, int(rep[3:])
        frames.append(h)
    h = pd.concat(frames, ignore_index=True)
    h["bsf_size"] = h.bsf_nodes + h.bsf_edges
    return h


def band(ax, h, col, color, label, ls="-"):
    g = h.groupby("generation")[col]
    med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
    ax.fill_between(med.index, q1, q3, color=color, alpha=0.18, linewidth=0)
    ax.plot(med.index, med, color=color, lw=2, ls=ls, label=label)


def ref_line(ax, y, label):
    ax.axhline(y, color=COLOR["DFG"], lw=1, ls=(0, (4, 3)))
    ax.annotate(label, (1.0, y), xycoords=("axes fraction", "data"), ha="right", va="top",
                xytext=(0, -2), textcoords="offset points", fontsize=8, color="#666666")


def fig_curves(h, runs, logs, col, ylabel, fname, dfg_col=None, objectives=("A", "B")):
    fig, axes = plt.subplots(len(objectives), len(logs), figsize=(3.6 * len(logs), 2.9 * len(objectives)),
                             squeeze=False, sharex=True)
    for i, obj in enumerate(objectives):
        for j, log in enumerate(logs):
            ax = axes[i, j]
            for m in MAIN_NEAT:
                band(ax, h[(h.log == log) & (h.method == m) & (h.objective == obj)], col, COLOR[m], m)
            if dfg_col:
                c = dfg_col(obj) if callable(dfg_col) else dfg_col
                ref_line(ax, runs[(runs.log == log) & (runs.method == "DFG")][c].median(), "DFG (median)")
            ax.set_title(f"{log} - objective {obj}", fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(objectives) - 1:
                ax.set_xlabel("generation")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06 if len(objectives) > 1 else 0.1, 1, 1))
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def fig_species(h, logs):
    fig, axes = plt.subplots(2, len(logs), figsize=(3.6 * len(logs), 5.6), squeeze=False, sharex=True)
    for i, base in enumerate(["NEAT-dfg", "NEAT-star"]):
        for j, log in enumerate(logs):
            ax = axes[i, j]
            for suffix, ls, lab in (("", "-", "adaptive threshold (target 5)"),
                                    ("/fixed-thr", "--", "fixed threshold 3.0 (lab)")):
                band(ax, h[(h.log == log) & (h.method == base + suffix) & (h.objective == "A")],
                     "species", COLOR[base], f"{base}: {lab}", ls)
            ax.set_title(f"{log} - {base}, objective A", fontsize=9, color=TEXT)
            ax.set_ylabel("species" if j == 0 else "")
            ax.legend(fontsize=7, loc="center right")
            if i == 1:
                ax.set_xlabel("generation")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "species_vs_generation.png"))
    plt.close(fig)


def fig_scatter(runs, logs, obj):
    fig, axes = plt.subplots(1, len(logs), figsize=(3.9 * len(logs), 3.6), squeeze=False)
    d = runs[runs.objective.isin(["-", obj])]
    for j, log in enumerate(logs):
        ax = axes[0, j]
        for m in ["DFG", "flower"] + MAIN_NEAT:
            s = d[(d.log == log) & (d.method == m)]
            ax.scatter(s.test_fitness, s.test_precision_soft, s=8 + 0.6 * s["size"], c=COLOR[m],
                       marker=MARKER[m], alpha=0.75, edgecolors="white", linewidths=0.8, label=m)
            if m in ("DFG", "flower") and len(s):
                off = (-8, 6) if m == "DFG" else (-8, -12)
                ax.annotate(m, (s.test_fitness.median(), s.test_precision_soft.median()),
                            xytext=off, textcoords="offset points", ha="right", fontsize=8, color=TEXT)
        ax.set_xlabel("test soft fitness")
        ax.set_ylabel("test soft precision" if j == 0 else "")
        ax.set_title(f"{log} - objective {obj}", fontsize=9, color=TEXT)
        ax.set_xlim(-0.02, 1.04)
        ax.set_ylim(-0.02, 1.04)
    h, l = axes[0, 0].get_legend_handles_labels()
    for x in h:
        x.set_sizes([30])
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.99, 0.01, "one point per repetition; marker area ~ size (nodes+edges)",
             ha="right", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, f"precision_vs_fitness_{obj}.png"))
    plt.close(fig)


def fig_boxes(runs, logs, obj):
    metrics = [("test_fitness", "test soft fitness"), ("test_precision_soft", "test soft precision"),
               ("test_accept", "test accept rate"), ("size", "size (nodes+edges), log scale")]
    d = runs[runs.objective.isin(["-", obj])]
    fig, axes = plt.subplots(len(metrics), len(logs), figsize=(3.9 * len(logs), 2.3 * len(metrics)),
                             squeeze=False)
    for i, (col, name) in enumerate(metrics):
        for j, log in enumerate(logs):
            ax = axes[i, j]
            data, pos, colors = [], [], []
            for k, m in enumerate(BOX_METHODS, start=1):
                v = d[(d.log == log) & (d.method == m)][col].dropna()
                if len(v):
                    data.append(v.values); pos.append(k); colors.append(COLOR[m])
                else:
                    ax.text(k, 0.5, "n/a", transform=ax.get_xaxis_transform(), ha="center",
                            va="center", fontsize=7, color="#999999")
            bp = ax.boxplot(data, positions=pos, widths=0.6, patch_artist=True, showfliers=True,
                            medianprops=dict(color=TEXT, lw=1.5),
                            flierprops=dict(marker="o", markersize=3, markerfacecolor="#999999",
                                            markeredgecolor="none"))
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c); patch.set_alpha(0.7); patch.set_edgecolor("white")
            ax.set_xticks(range(1, len(BOX_METHODS) + 1), BOX_METHODS, rotation=35, ha="right", fontsize=7)
            ax.set_xlim(0.4, len(BOX_METHODS) + 0.6)
            if col == "size":
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if j == 0:
                ax.set_ylabel(name, fontsize=8)
            if i == 0:
                ax.set_title(f"{log} - objective {obj}", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"boxplots_{obj}.png"))
    plt.close(fig)


def main(results="results"):
    os.makedirs(OUT, exist_ok=True)
    runs = load(os.path.join(results, "runs.csv"))
    h = load_histories(results)
    logs = sorted(runs.log.unique())
    fig_curves(h, runs, logs, "bsf_score", "best-so-far score (optimised)", "score_vs_generation.png",
               dfg_col=lambda o: f"score_{o}")
    for obj in ("A", "B"):
        fig_curves(h, runs, logs, "bsf_nodes", "nodes (best so far)", f"nodes_vs_generation_{obj}.png",
                   dfg_col="nodes", objectives=(obj,))
        fig_curves(h, runs, logs, "bsf_edges", "edges (best so far)", f"edges_vs_generation_{obj}.png",
                   dfg_col="edges", objectives=(obj,))
        fig_scatter(runs, logs, obj)
        fig_boxes(runs, logs, obj)
    fig_species(h, logs)
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
