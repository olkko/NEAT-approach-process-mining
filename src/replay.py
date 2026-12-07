"""Replay of traces on a Genome (NFA simulation; handles duplicate labels and loops)."""
from collections import Counter

from .graph_model import Genome, START_ID, END_ID


def _prep(g: Genome):
    succ = g.succ()
    by_label = {}
    for n, lab in g.labels.items():
        by_label.setdefault(lab, set()).add(n)
    return succ, by_label


def replay_trace(trace, succ, by_label):
    """Return (matched_prefix_len, accepted).
    matched_prefix_len: longest prefix of the trace the model can follow.
    accepted: whole trace followed AND END reachable directly after the last event."""
    cur = {START_ID}
    matched = 0
    for a in trace:
        cand = by_label.get(a, ())
        nxt = {v for u in cur for v in succ[u] if v in cand}
        if not nxt:
            return matched, False
        cur = nxt
        matched += 1
    return matched, any(END_ID in succ[u] for u in cur)


def fitness_traces(g: Genome, traces):
    """traces: list of traces or a Counter {trace: count}. Each distinct trace is replayed
    once and weighted by its frequency.
    Returns dict: accept_rate (exact replay), fitness (soft, in [0,1]).
    soft fitness per trace = (matched_prefix + accepted) / (len + 1)."""
    var = traces if isinstance(traces, Counter) else Counter(traces)
    n = sum(var.values())
    if n == 0:
        return dict(accept_rate=0.0, fitness=0.0)
    succ, by_label = _prep(g)
    acc = soft = 0.0
    for t, c in var.items():
        m, ok = replay_trace(t, succ, by_label)
        acc += c * ok
        soft += c * (m + ok) / (len(t) + 1)
    return dict(accept_rate=acc / n, fitness=soft / n)


class PrefixTrie:
    """Prefix tree of a set of traces: child[(node, label)] -> node; root is 0."""

    def __init__(self, traces):
        self.child, self.terminal = {}, set()
        nxt = 1
        for t in set(traces):
            node = 0
            for a in t:
                key = (node, a)
                if key not in self.child:
                    self.child[key] = nxt
                    nxt += 1
                node = self.child[key]
            self.terminal.add(node)

    def match(self, seq):
        """(length of the longest prefix of seq in the trie, seq is a complete trace)."""
        node = 0
        for i, a in enumerate(seq):
            node = self.child.get((node, a))
            if node is None:
                return i, False
        return len(seq), node in self.terminal
