"""Baselines: (1) DFG from training traces, (2) Inductive Miner (pm4py), scored comparably."""
from .graph_model import dfg_genome
from .metrics import evaluate, precision_from_language

def dfg_baseline(train, test, **kw):
    return evaluate(dfg_genome(train), train, test, **kw)

def inductive_miner_baseline(train, test, noise=0.0, n_walks=500, max_len=60, seed=0):
    """Same comparable metrics: test accept rate (exact replay via token replay) and
    precision of sampled play-out traces w.r.t. training variants. NOTE: 'fitness' (soft)
    is not defined for IM here; compare on test_accept and precision."""
    import pm4py
    from pm4py.objects.log.obj import EventLog, Trace, Event
    def mklog(ts):
        L = EventLog()
        for i, t in enumerate(ts):
            tr = Trace([Event({"concept:name": a}) for a in t]); tr.attributes["concept:name"] = str(i)
            L.append(tr)
        return L
    tree = pm4py.discover_process_tree_inductive(mklog(train), noise_threshold=noise)
    net, im, fm = pm4py.convert_to_petri_net(tree)
    diag = pm4py.conformance_diagnostics_token_based_replay(mklog(test), net, im, fm)
    test_accept = sum(1 for d in diag if d["trace_is_fit"]) / max(1, len(diag))
    played = pm4py.play_out(tree, parameters={"num_traces": n_walks})
    sampled = [tuple(e["concept:name"] for e in tr) for tr in played]
    prec = precision_from_language(sampled, set(train))
    n_nodes = len(net.places) + len(net.transitions); n_edges = len(net.arcs)
    return dict(test_accept=test_accept, precision=prec, nodes=n_nodes, edges=n_edges)
