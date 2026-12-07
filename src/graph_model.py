"""Genome = directed process graph. THE SHARED CONTRACT between evaluation and NEAT code.

- Nodes have integer ids and a label (activity name, or START/END).
- Several nodes may share a label (duplicate-label nodes give context-dependent behaviour;
  this is what lets the graph be more expressive than a plain directly-follows graph).
- Edges (src, dst) mean "dst may directly follow src". Each edge carries an innovation
  number (None until the NEAT code assigns one) used for crossover/speciation.
- Cycles are allowed (loops); replay/scoring use NFA simulation and bounded random walks.
"""
from dataclasses import dataclass, field

START, END = "<START>", "<END>"
START_ID, END_ID = 0, 1

@dataclass
class Genome:
    labels: dict = field(default_factory=lambda: {START_ID: START, END_ID: END})
    edges: dict = field(default_factory=dict)       # (src, dst) -> innovation number or None
    next_node_id: int = 2

    # ---- construction / mutation primitives (NEAT code builds on these) ----
    def add_node(self, label):
        nid = self.next_node_id
        self.next_node_id += 1
        self.labels[nid] = label
        return nid

    def add_edge(self, src, dst, innov=None):
        """Self-loops are allowed (they model repetition); nothing enters START or leaves END."""
        if dst == START_ID or src == END_ID:
            return False
        if (src, dst) in self.edges:
            return False
        self.edges[(src, dst)] = innov
        return True

    def remove_edge(self, src, dst):
        if (src, dst) not in self.edges:
            return False
        del self.edges[(src, dst)]
        return True

    def split_edge(self, src, dst, label, innov_in=None, innov_out=None):
        """NEAT 'add node': replace src->dst by src->new->dst, new has given label
        (use an existing activity label => duplicate-label node)."""
        if (src, dst) not in self.edges:
            return None
        self.edges.pop((src, dst))
        nid = self.add_node(label)
        self.edges[(src, nid)] = innov_in
        self.edges[(nid, dst)] = innov_out
        return nid

    def copy(self):
        return Genome(dict(self.labels), dict(self.edges), self.next_node_id)

    # ---- structure helpers ----
    def succ(self):
        s = {n: [] for n in self.labels}
        for (a, b) in self.edges:
            s[a].append(b)
        return s

    def _reach(self, start, adj):
        seen, stack = {start}, [start]
        while stack:
            for m in adj[stack.pop()]:
                if m not in seen:
                    seen.add(m); stack.append(m)
        return seen

    def useful_nodes(self):
        """Nodes on some START->END path."""
        fwd = self.succ()
        bwd = {n: [] for n in self.labels}
        for (a, b) in self.edges:
            bwd[b].append(a)
        return self._reach(START_ID, fwd) & self._reach(END_ID, bwd)

    def is_valid(self):
        """Valid = END reachable from START (so the model accepts at least one trace)."""
        return END_ID in self._reach(START_ID, self.succ())

    def size(self):
        """(nodes, edges) reachable from START: everything replay and random walks can touch.
        Counting only nodes on full START->END paths (useful_nodes) was exploited by evolution:
        deleting the last edge into END made a whole replayable path 'free'."""
        r = self._reach(START_ID, self.succ())
        return len(r), sum(1 for (a, b) in self.edges if a in r)

def star_genome(activities):
    """NEAT start genome ('star'): one node per activity (ids in sorted-label order),
    START->each->END and nothing else, so it accepts only one-event traces.
    NEAT idea: start simple, complexify."""
    g = Genome()
    for a in sorted(set(activities)):
        n = g.add_node(a)
        g.add_edge(START_ID, n)
        g.add_edge(n, END_ID)
    return g

def flower_genome(activities):
    """Reference model that accepts every trace over the activities: the star plus all
    activity->activity edges (self-loops included). Fitness 1, precision ~0."""
    g = star_genome(activities)
    nodes = [n for n in g.labels if n not in (START_ID, END_ID)]
    for a in nodes:
        for b in nodes:
            g.add_edge(a, b)
    return g

def dfg_genome(train_traces):
    """Baseline: directly-follows graph of the training traces (one node per activity)."""
    g = Genome()
    node = {}
    for t in train_traces:
        for a in t:
            if a not in node:
                node[a] = g.add_node(a)
    for t in train_traces:
        prev = START_ID
        for a in t:
            g.add_edge(prev, node[a])
            prev = node[a]
        g.add_edge(prev, END_ID)
    return g
