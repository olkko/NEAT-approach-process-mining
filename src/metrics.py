"""Precision (random-walk), complexity, scalar score, and the shared evaluate() contract."""
import random
from .graph_model import Genome, START_ID, END_ID
from .replay import fitness_traces

def sample_language(g: Genome, n_walks=500, max_len=60, seed=0):
    """Random walks START->END; returns list of label tuples (None for walks that
    dead-end or exceed max_len)."""
    rng = random.Random(seed)
    succ = g.succ()
    out = []
    for _ in range(n_walks):
        cur, seq, ok = START_ID, [], False
        for _ in range(max_len + 1):
            nbrs = succ[cur]
            if not nbrs:
                break
            cur = rng.choice(nbrs)
            if cur == END_ID:
                ok = True
                break
            seq.append(g.labels[cur])
        out.append(tuple(seq) if ok else None)
    return out

def precision_from_language(sampled, train_variants):
    """Fraction of sampled model behaviours that occur in the training log.
    Walks that never reach END count as unsupported. Works for ANY model that can
    be sampled (also Inductive Miner play-out), so it is comparable across methods."""
    if not sampled:
        return 0.0
    return sum(1 for s in sampled if s is not None and s in train_variants) / len(sampled)

def complexity(g: Genome):
    n, e = g.size()
    return n, e

def evaluate(g: Genome, train, test, n_walks=500, max_len=60, seed=0,
             w_size=0.002, w_prec=1.0, w_fit=1.0):
    """THE shared evaluation contract. Returns a dict of metrics + scalar 'score'.
    Evolution should optimise on `train` only; report `test` metrics at the end."""
    train_set = set(train)
    ftr = fitness_traces(g, train)
    fte = fitness_traces(g, test)
    prec = precision_from_language(sample_language(g, n_walks, max_len, seed), train_set)
    n, e = complexity(g)
    score = w_fit * ftr["fitness"] + w_prec * prec - w_size * (n + e)
    return dict(score=score,
                train_fitness=ftr["fitness"], train_accept=ftr["accept_rate"],
                test_fitness=fte["fitness"], test_accept=fte["accept_rate"],
                precision=prec, nodes=n, edges=e)
