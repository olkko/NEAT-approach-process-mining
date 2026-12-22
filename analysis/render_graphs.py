"""Render discovered graphs next to the DFG of the same split.
python -m analysis.render_graphs [results] -> reports/figures/graphs_<log>.png

For each log, the repetition is the one where NEAT-dfg (objective A) has the median test soft
precision (closest to the median, lowest rep on ties), so the example is typical, not the best.
Panels: DFG of that split, NEAT-dfg (A), NEAT-guided (A). Only nodes reachable from START are
drawn; layers = shortest distance from START (END last); edges into the same or an earlier layer
are curved. Duplicate-label nodes (a label on more than one reachable node) get a thick violet
border and a copy number.
"""
import json
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from src.graph_model import Genome, START_ID, END_ID, dfg_genome
from src.logio import load_traces, split_by_case
from experiments.run_experiments import TEST_FRAC

OUT = "reports/figures"
LOGS = {"repairExample": "data/repairExample.csv", "purchasingExample": "data/purchasingExample.csv"}
DUP, TEXT, EDGE = "#6a4ce2", "#191919", "#8c8c8c"


def load_genome(results, log, method, obj, rep):
    with open(os.path.join(results, "genomes", log, f"{method.replace('/', '_')}__{obj}__rep{rep}.json")) as f:
        d = json.load(f)
    return Genome({int(k): v for k, v in d["labels"].items()}, {tuple(e): None for e in d["edges"]})


def typical_rep(runs, log):
    s = runs[(runs.log == log) & (runs.method == "NEAT-dfg") & (runs.objective == "A")]
    med = s.test_precision_soft.median()
    return int(s.assign(dist=(s.test_precision_soft - med).abs()).sort_values(["dist", "rep"]).rep.iloc[0])


def draw(ax, g, title):
    reach = g._reach(START_ID, g.succ())
    G = nx.DiGraph()
    G.add_nodes_from(reach)
    G.add_edges_from((a, b) for a, b in g.edges if a in reach)
    depth = nx.single_source_shortest_path_length(G, START_ID)
    last = max(depth.values()) + 1
    depth[END_ID] = max(last, depth.get(END_ID, 0))
    layers = {}
    for n in sorted(reach, key=lambda n: (depth[n], g.labels[n], n)):
        layers.setdefault(depth[n], []).append(n)
    pos = {}
    for d, ns in layers.items():
        for i, n in enumerate(ns):
            pos[n] = ((i - (len(ns) - 1) / 2) * 1.6, -d)
    counts = {}
    for n in reach - {START_ID, END_ID}:
        counts.setdefault(g.labels[n], []).append(n)
    dup = {n for ns in counts.values() if len(ns) > 1 for n in ns}
    copy_no = {n: i + 1 for ns in counts.values() if len(ns) > 1 for i, n in enumerate(sorted(ns))}
    fwd = [(a, b) for a, b in G.edges if depth[b] > depth[a]]
    back = [(a, b) for a, b in G.edges if depth[b] <= depth[a] and a != b]
    loops = [(a, b) for a, b in G.edges if a == b]
    kw = dict(ax=ax, arrows=True, arrowsize=8, edge_color=EDGE, width=0.9, node_size=1700)
    nx.draw_networkx_edges(G, pos, edgelist=fwd, **kw)
    nx.draw_networkx_edges(G, pos, edgelist=back, connectionstyle="arc3,rad=0.35", style="dashed", **kw)
    nx.draw_networkx_edges(G, pos, edgelist=loops, **kw)
    plain = [n for n in reach if n not in dup and n not in (START_ID, END_ID)]
    nx.draw_networkx_nodes(G, pos, nodelist=plain, ax=ax, node_color="white", edgecolors="#666666",
                           linewidths=1.0, node_size=1700, node_shape="s")
    nx.draw_networkx_nodes(G, pos, nodelist=sorted(dup), ax=ax, node_color="white", edgecolors=DUP,
                           linewidths=2.6, node_size=1700, node_shape="s")
    nx.draw_networkx_nodes(G, pos, nodelist=[START_ID, END_ID], ax=ax, node_color="#4d4d4d",
                           node_size=260, node_shape="o")
    lab = {n: ("START" if n == START_ID else "END" if n == END_ID else
               textwrap.fill(g.labels[n], 12) + (f"\n[copy {copy_no[n]}]" if n in dup else ""))
           for n in reach}
    for n, (x, y) in pos.items():
        off = 0.38 if n in (START_ID, END_ID) else 0
        ax.text(x + off, y, lab[n], fontsize=5.5, ha="left" if off else "center", va="center",
                color=DUP if n in dup else TEXT)
    n_nodes, n_edges = len(reach), G.number_of_edges()
    ax.set_title(f"{title}\n{n_nodes} nodes, {n_edges} edges, {len(dup)} duplicate-label nodes",
                 fontsize=8, color=TEXT)
    ax.axis("off")


def main(results="results"):
    os.makedirs(OUT, exist_ok=True)
    runs = pd.read_csv(os.path.join(results, "runs.csv"))
    for log, path in LOGS.items():
        rep = typical_rep(runs, log)
        train, _ = split_by_case(load_traces(path), TEST_FRAC, seed=rep)
        panels = [("DFG", dfg_genome(train))]
        for m in ("NEAT-dfg", "NEAT-guided"):
            panels.append((f"{m} (objective A)", load_genome(results, log, m, "A", rep)))
        fig, axes = plt.subplots(1, 3, figsize=(17, 11))
        for ax, (title, g) in zip(axes, panels):
            r = runs[(runs.log == log) & (runs.rep == rep) & (runs.method == title.split(" ")[0])
                     & runs.objective.isin(["-", "A"])].iloc[0]
            draw(ax, g, f"{title}: test fit {r.test_fitness:.3f}, test prec {r.test_precision_soft:.3f}")
        fig.suptitle(f"{log}, repetition {rep} (median NEAT-dfg test precision); dashed = edge back to "
                     f"the same or an earlier layer; violet = duplicate-label node", fontsize=9, color=TEXT)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(os.path.join(OUT, f"graphs_{log}.png"), dpi=150)
        plt.close(fig)
        print(f"{log}: rep {rep}")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
