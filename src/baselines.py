"""Baselines, scored with the same metrics as the evolved models:
DFG (one node per activity, all observed directly-follows edges), flower (accepts everything),
star (the NEAT start genome) and optionally Inductive Miner (pm4py)."""
from .graph_model import dfg_genome, flower_genome, star_genome
from .metrics import LogContext, evaluate, precision_scores


def dfg_baseline(train, test, ctx=None):
    return evaluate(dfg_genome(train), train, test, ctx)


def flower_baseline(train, test, ctx=None):
    return evaluate(flower_genome({a for t in train for a in t}), train, test, ctx)


def star_baseline(train, test, ctx=None):
    return evaluate(star_genome({a for t in train for a in t}), train, test, ctx)


def inductive_miner_baseline(train, test, ctx=None, noise=0.0, n_walks=None, seed=0):
    """Comparable metrics only: test accept rate (token-based replay of the Petri net) and
    precision of play-out traces w.r.t. training traces. Soft fitness is not defined for IM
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
    diag = pm4py.conformance_diagnostics_token_based_replay(mklog(test), net, im, fm)
    test_accept = sum(1 for d in diag if d["trace_is_fit"]) / max(1, len(diag))
    played = pm4py.play_out(tree, parameters={"num_traces": n_walks or ctx.n_walks})
    walks = [(tuple(e["concept:name"] for e in tr), True) for tr in played]
    return dict(test_accept=test_accept, **precision_scores(walks, ctx))
