"""Structural mutations, crossover and compatibility distance (ported from lab-06, adapted).

Lab -> here:
- AddConnectionMutation -> add_edge: uniform over absent edges u->v (u != END, v != START,
  self-loops allowed). Unlike the lab, a pair whose gene is currently *disabled* is a candidate
  too (it is re-enabled with its old innovation number): that is the only way to undo a removal.
- SplitNodeMutation -> split_edge: disables u->v, adds u->n->v; the new node's label is drawn
  uniformly from the activities (a duplicate-label node). Node id from the tracker.
- (variant "NEAT-guided", off by default) with prob. p_guided add_edge draws only among absent
  edges whose label pair is a directly-follows pair of the training log (START/END included);
  falls back to uniform if there is none. Plain NEAT (p_guided=0) draws no extra random numbers.
- (new) remove_edge: disables a random enabled edge; rejected if END becomes unreachable.
- MatchingCrossover: genes lined up by innovation; matching genes from either parent at random,
  disabled with prob. 0.75 if disabled in either parent; disjoint/excess from the fitter parent.
  Process edges have no weights, so crossover recombines which matching genes are switched on.
- CompatibilityDistance: c1*E + c2*D + c3*W, where W (lab: mean weight difference) becomes the
  share of matching genes whose enabled state differs.
Every operator returns a NEW genome if it changed something, else the same object;
results are always valid (END reachable from START).
"""
from dataclasses import dataclass

import numpy as np

from ..graph_model import START_ID, END_ID
from .genome import NeatGenome, InnovationTracker


def _pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]


@dataclass
class Mutator:
    """Applies add-edge, remove-edge and split-edge in turn, each with its own rate
    (lab: SequentialMutation)."""
    tracker: InnovationTracker
    activities: list
    rng: np.random.Generator
    p_add: float = 0.5
    p_remove: float = 0.3
    p_split: float = 0.15
    p_guided: float = 0.0
    bigrams: frozenset = frozenset()     # (label, label) directly-follows pairs of the train log

    def __call__(self, g):
        g = self.add_edge(g)
        g = self.remove_edge(g)
        return self.split_edge(g)

    def add_edge(self, g, force=False):
        if not force and self.rng.random() >= self.p_add:
            return g
        nodes = sorted(g.labels)
        cand = [(u, v) for u in nodes if u != END_ID for v in nodes
                if v != START_ID and (u, v) not in g.edges]
        if self.p_guided > 0 and self.rng.random() < self.p_guided:
            lab = g.labels
            guided = [(u, v) for u, v in cand if (lab[u], lab[v]) in self.bigrams]
            cand = guided or cand
        if not cand:
            return g
        u, v = _pick(self.rng, cand)
        child = g.copy()
        child.enable(u, v, self.tracker.edge_innovation(u, v))
        return child

    def remove_edge(self, g, force=False):
        if not force and self.rng.random() >= self.p_remove:
            return g
        if not g.edges:
            return g
        u, v = _pick(self.rng, sorted(g.edges))
        child = g.copy()
        child.disable(u, v)
        return child if child.is_valid() else g     # reject: END no longer reachable

    def split_edge(self, g, force=False, label=None):
        if not force and self.rng.random() >= self.p_split:
            return g
        if not g.edges:
            return g
        u, v = _pick(self.rng, sorted(g.edges))
        label = label if label is not None else _pick(self.rng, self.activities)
        nid = self.tracker.split_node(g.edges[(u, v)], label)
        if nid in g.labels:                          # this split already happened in g
            return g
        child = g.copy()
        child.put_node(nid, label)
        child.disable(u, v)
        child.enable(u, nid, self.tracker.edge_innovation(u, nid))
        child.enable(nid, v, self.tracker.edge_innovation(nid, v))
        return child


def crossover(fitter: NeatGenome, other: NeatGenome, rng, disable_rate=0.75):
    """Lab MatchingCrossover. The fitter parent is passed first (ties: the first one)."""
    go = other.genes()
    child = NeatGenome(labels=dict(fitter.labels), edges={}, next_node_id=fitter.next_node_id)
    for innov, (e, en) in sorted(fitter.genes().items()):
        if innov in go:
            en_o = go[innov][1]
            chosen = en if rng.random() < 0.5 else en_o
            if not en or not en_o:
                chosen = bool(rng.random() >= disable_rate)
            en = chosen
        (child.edges if en else child.disabled)[e] = innov
    return child if child.is_valid() else fitter.copy()


def compatibility_distance(g1: NeatGenome, g2: NeatGenome, c1=1.0, c2=1.0, c3=0.4):
    a, b = g1.genes(), g2.genes()
    i1, i2 = set(a), set(b)
    limit = min(max(i1, default=-1), max(i2, default=-1))
    matching = i1 & i2
    only = (i1 - i2) | (i2 - i1)
    excess = sum(1 for i in only if i > limit)
    disjoint = len(only) - excess
    w = sum(a[i][1] != b[i][1] for i in matching) / len(matching) if matching else 0.0
    return c1 * excess + c2 * disjoint + c3 * w
