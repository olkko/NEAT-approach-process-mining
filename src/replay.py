"""Replay of traces on a Genome (NFA simulation; handles duplicate labels and loops)."""
from .graph_model import Genome, START_ID, END_ID

def _prep(g: Genome):
    succ = g.succ()
    by_label = {}
    for n, lab in g.labels.items():
        by_label.setdefault(lab, set()).add(n)
    return succ, by_label

def replay_trace(trace, succ, by_label, end_reach):
    """Return (matched_prefix_len, accepted).
    matched_prefix_len: longest prefix of the trace the model can follow.
    accepted: whole trace followed AND END reachable directly after the last event."""
    cur = {START_ID}
    matched = 0
    for a in trace:
        cand = by_label.get(a, set())
        nxt = {v for u in cur for v in succ[u] if v in cand}
        if not nxt:
            return matched, False
        cur = nxt
        matched += 1
    return matched, any(END_ID in succ[u] for u in cur)

def fitness_traces(g: Genome, traces):
    """Returns dict: accept_rate (exact replay), fitness (soft, in [0,1]).
    soft fitness per trace = (matched_prefix + accepted) / (len + 1)."""
    succ, by_label = _prep(g)
    n = len(traces)
    if n == 0:
        return dict(accept_rate=0.0, fitness=0.0)
    acc = 0
    soft = 0.0
    cache = {}
    for t in traces:
        if t not in cache:
            m, ok = replay_trace(t, succ, by_label, None)
            cache[t] = (m, ok)
        m, ok = cache[t]
        acc += ok
        soft += (m + ok) / (len(t) + 1)
    return dict(accept_rate=acc / n, fitness=soft / n)
