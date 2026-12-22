"""Precision (random-walk), complexity, scalar score, and the shared evaluate() contract.

Metrics (all computed against TRAIN behaviour; test is only replayed):
  fitness (soft)      mean over traces of (matched prefix + accepted) / (len + 1), frequency-weighted
  accept_rate         share of traces replayed exactly (secondary)
  precision_soft      mean over random walks of (longest prefix in train prefix trie
                      + [walk is exactly a train trace]) / (walk length + 1)
  precision_exact     share of walks that are exactly a train trace (reported only)
  precision_bigram    mean over walks of the share of its directly-follows pairs
                      (START/END included) seen in train (sanity check)
  size                nodes + edges on START->END paths
  score_A = train_fitness + precision_soft - w_size * (nodes + edges) / (DFG nodes + DFG edges)
  score_B = train_fitness + 0.5 * precision_soft - (same size penalty)
  `score` is the one being optimised: LogContext(w_prec=1.0) -> A (default), w_prec=0.5 -> B.
Final reporting (`evaluate`) also scores the SAME walks against the TEST log (test_precision_*)
and replays the test traces (test_fitness, test_accept).
Walks: uniform successor choice, n_walks walks from a fixed seed (the same random stream for
every genome), capped at walk_cap activities (default ceil(1.5 * longest train trace)).
"""
import math
import random
from collections import Counter

from .graph_model import Genome, START, END, START_ID, END_ID, dfg_genome
from .replay import fitness_traces, PrefixTrie

N_WALKS, SEED, W_SIZE, CAP_FACTOR = 500, 0, 0.15, 1.5
W_PREC = {"A": 1.0, "B": 0.5}


class LogContext:
    """Everything about the TRAIN log that scoring needs, precomputed once per log."""

    def __init__(self, train, n_walks=N_WALKS, seed=SEED, w_size=W_SIZE,
                 cap_factor=CAP_FACTOR, walk_cap=None, w_prec=1.0):
        self.variants = Counter(train)
        self.activities = sorted({a for t in self.variants for a in t})
        self.trie = PrefixTrie(self.variants)
        self.bigrams = set()
        for t in self.variants:
            seq = (START,) + t + (END,)
            self.bigrams.update(zip(seq, seq[1:]))
        self.max_len = max((len(t) for t in self.variants), default=0)
        self.walk_cap = walk_cap or math.ceil(cap_factor * self.max_len)
        self.n_walks, self.seed, self.w_size, self.w_prec = n_walks, seed, w_size, w_prec
        n, e = dfg_genome(list(self.variants)).size()
        self.dfg_size = n + e


def sample_walks(g: Genome, n_walks=N_WALKS, max_len=60, seed=SEED):
    """Random walks from START. Returns [(label tuple, reached_end)]; a walk stops at END,
    at a node without successors, or after max_len activities."""
    rng = random.Random(seed)
    succ = g.succ()
    out = []
    for _ in range(n_walks):
        cur, seq, ok = START_ID, [], False
        while True:
            nbrs = succ[cur]
            if not nbrs:
                break
            cur = nbrs[int(rng.random() * len(nbrs))]
            if cur == END_ID:
                ok = True
                break
            if len(seq) == max_len:
                break
            seq.append(g.labels[cur])
        out.append((tuple(seq), ok))
    return out


def precision_scores(walks, ctx: LogContext):
    """Exact, soft and bigram precision of sampled behaviour w.r.t. the training log.
    Works for any model that can be sampled (also Inductive Miner play-out: reached_end=True)."""
    if not walks:
        return dict(precision_soft=0.0, precision_exact=0.0, precision_bigram=0.0)
    soft = exact = bigram = 0.0
    for seq, ended in walks:
        k, complete = ctx.trie.match(seq)
        hit = ended and complete
        exact += hit
        soft += (k + hit) / (len(seq) + 1)
        path = (START,) + seq + ((END,) if ended else ())
        pairs = list(zip(path, path[1:]))
        bigram += sum(p in ctx.bigrams for p in pairs) / len(pairs) if pairs else 0.0
    n = len(walks)
    return dict(precision_soft=soft / n, precision_exact=exact / n, precision_bigram=bigram / n)


def scores(fitness, precision_soft, penalty, w_prec=1.0):
    return dict(score=fitness + w_prec * precision_soft - penalty,
                score_A=fitness + W_PREC["A"] * precision_soft - penalty,
                score_B=fitness + W_PREC["B"] * precision_soft - penalty)


def evaluate_train(g: Genome, ctx: LogContext, walks=None):
    """Train-only metrics + scalar score (what evolution optimises)."""
    ftr = fitness_traces(g, ctx.variants)
    walks = walks if walks is not None else sample_walks(g, ctx.n_walks, ctx.walk_cap, ctx.seed)
    prec = precision_scores(walks, ctx)
    n, e = g.size()
    penalty = ctx.w_size * (n + e) / ctx.dfg_size
    return dict(**scores(ftr["fitness"], prec["precision_soft"], penalty, ctx.w_prec),
                train_fitness=ftr["fitness"], train_accept=ftr["accept_rate"],
                **prec, nodes=n, edges=e, size_penalty=penalty)


def evaluate(g: Genome, train, test, ctx: LogContext = None, test_ctx: LogContext = None, **ctx_kw):
    """THE shared evaluation contract: train metrics + scores, plus test replay and precision of
    the same walks w.r.t. the test log. Evolution optimises on `train` only (evaluate_train)."""
    ctx = ctx or LogContext(train, **ctx_kw)
    walks = sample_walks(g, ctx.n_walks, ctx.walk_cap, ctx.seed)
    r = evaluate_train(g, ctx, walks)
    fte = fitness_traces(g, test)
    r.update(test_fitness=fte["fitness"], test_accept=fte["accept_rate"])
    if test:
        test_ctx = test_ctx or LogContext(test)
        r.update({f"test_{k}": v for k, v in precision_scores(walks, test_ctx).items()})
    return r
