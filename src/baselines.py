"""Baselines, scored with the same metrics as the evolved models:
DFG (one node per activity, all observed directly-follows edges), flower (accepts everything),
star (the NEAT start genome) and optionally Inductive Miner (pm4py)."""
from collections import Counter

from .graph_model import dfg_genome, flower_genome, star_genome
from .metrics import LogContext, evaluate, precision_scores


def dfg_baseline(train, test, ctx=None):
    return evaluate(dfg_genome(train), train, test, ctx)


def flower_baseline(train, test, ctx=None):
    return evaluate(flower_genome({a for t in train for a in t}), train, test, ctx)


def star_baseline(train, test, ctx=None):
    return evaluate(star_genome({a for t in train for a in t}), train, test, ctx)


def inductive_miner_baseline(train, test, ctx=None, noise=0.0, n_walks=None, seed=0, test_ctx=None):
    """Comparable metrics only: accept rates (token-based replay of the Petri net) and
    precision of play-out traces w.r.t. the training (and test) traces. Soft fitness is not defined for IM
    and its size (places + transitions, arcs) is NOT comparable to graph size."""
    import pm4py
    from pm4py.objects.log.obj import EventLog, Trace, Event
    ctx = ctx or LogContext(train)

    def mklog(ts):
        L = EventLog()
        for i, t in enumerate(ts):
            tr = Trace([Event({"concept:name": a}) for a in t])
            tr.attributes["concept:name"] = str(i)
            L.append(tr)
        return L

    tree = pm4py.discover_process_tree_inductive(mklog(train), noise_threshold=noise)
    net, im, fm = pm4py.convert_to_petri_net(tree)
    def accept(traces):  # replay each distinct trace once, weight by frequency
        var = Counter(traces)
        keys = list(var)
        diag = pm4py.conformance_diagnostics_token_based_replay(mklog(keys), net, im, fm)
        return sum(var[t] for t, d in zip(keys, diag) if d["trace_is_fit"]) / max(1, len(traces))

    import random
    state = random.getstate()        # pm4py's tree play-out uses the global `random` module
    random.seed(seed)
    try:
        played = pm4py.play_out(tree, parameters={"num_traces": n_walks or ctx.n_walks})
    finally:
        random.setstate(state)
    walks = [(tuple(e["concept:name"] for e in tr), True) for tr in played]
    out = dict(train_accept=accept(train), test_accept=accept(test), **precision_scores(walks, ctx))
    if test_ctx is not None:
        out.update({f"test_{k}": v for k, v in precision_scores(walks, test_ctx).items()})
    return out
