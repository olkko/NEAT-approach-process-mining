"""NEAT genome on top of src.graph_model.Genome, plus the run-wide innovation tracker.

Ported from the lab-06 NEAT code (innovation_tracker.py, gene.py), adapted to process graphs:
- a connection gene is an edge (src, dst); its innovation number is the value in `edges`;
- enabled genes live in `Genome.edges` (that is the phenotype replay/metrics see);
  disabled genes are kept in `disabled` only so crossover/distance can line them up (as in the lab);
- node ids are global: activity nodes get canonical ids (sorted labels), a node created by
  splitting edge-innovation i with label L always gets the same id in every genome of the run.
  Hence a node id always denotes the same label, and the set of enabled edges fully
  determines the phenotype (used as the evaluation-cache key).
"""
from dataclasses import dataclass, field

from ..graph_model import Genome, START, END, START_ID, END_ID, dfg_genome


@dataclass
class InnovationTracker:
    """Historical markings shared by all genomes of a run (lab: InnovationTracker).
    The same edge always gets the same innovation number, the same split the same node."""
    next_node_id: int
    edges: dict = field(default_factory=dict)        # (src, dst) -> innovation number
    splits: dict = field(default_factory=dict)       # (innovation, label) -> node id
    labels: dict = field(default_factory=dict)       # node id -> label (all nodes ever made)

    def edge_innovation(self, src, dst):
        if (src, dst) not in self.edges:
            self.edges[(src, dst)] = len(self.edges)
        return self.edges[(src, dst)]

    def split_node(self, innovation, label):
        key = (innovation, label)
        if key not in self.splits:
            self.splits[key] = self.next_node_id
            self.labels[self.next_node_id] = label
            self.next_node_id += 1
        return self.splits[key]


@dataclass
class NeatGenome(Genome):
    disabled: dict = field(default_factory=dict)     # (src, dst) -> innovation, kept for alignment

    def copy(self):
        return NeatGenome(dict(self.labels), dict(self.edges), self.next_node_id, dict(self.disabled))

    def genes(self):
        """innovation -> ((src, dst), enabled) for all genes, enabled and disabled."""
        out = {i: (e, True) for e, i in self.edges.items()}
        out.update({i: (e, False) for e, i in self.disabled.items()})
        return out

    def key(self):
        """Phenotype identity (ids determine labels, see module docstring)."""
        return frozenset(self.edges)

    def enable(self, src, dst, innov):
        self.disabled.pop((src, dst), None)
        self.edges[(src, dst)] = innov

    def disable(self, src, dst):
        self.disabled[(src, dst)] = self.edges.pop((src, dst))

    def put_node(self, nid, label):
        self.labels[nid] = label
        self.next_node_id = max(self.next_node_id, nid + 1)


def start_genome(kind, activities, train, tracker=None):
    """'star' (complexify from START->a->END) or 'dfg' (start from the directly-follows graph).
    Activity nodes get ids 2.. in sorted-label order in both cases. Returns (genome, tracker)."""
    acts = sorted(set(activities))
    ids = {a: i + 2 for i, a in enumerate(acts)}
    tracker = tracker or InnovationTracker(next_node_id=len(acts) + 2)
    tracker.labels.update({START_ID: START, END_ID: END})
    tracker.labels.update({i: a for a, i in ids.items()})
    g = NeatGenome()
    for a, i in ids.items():
        g.put_node(i, a)
    if kind == "star":
        pairs = [(START_ID, ids[a]) for a in acts] + [(ids[a], END_ID) for a in acts]
    elif kind == "dfg":
        d = dfg_genome(train)
        remap = {START_ID: START_ID, END_ID: END_ID}
        remap.update({n: ids[lab] for n, lab in d.labels.items() if n not in (START_ID, END_ID)})
        pairs = sorted((remap[s], remap[t]) for s, t in d.edges)
    else:
        raise ValueError(f"unknown start genome {kind!r}")
    for s, t in pairs:
        g.add_edge(s, t, tracker.edge_innovation(s, t))
    return g, tracker
