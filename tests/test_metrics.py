"""Hand-checked values for replay weighting, prefix trie and the three precision measures."""
from collections import Counter

from src.graph_model import Genome, START_ID, END_ID, dfg_genome, flower_genome
from src.metrics import LogContext, precision_scores, sample_walks, evaluate_train
from src.replay import fitness_traces, PrefixTrie

TRAIN = [("A", "B", "C")] * 3 + [("A", "C")]


def test_fitness_is_frequency_weighted_and_counter_equivalent():
    g = dfg_genome([("A", "C")])                       # accepts only A,C
    r = fitness_traces(g, TRAIN)
    assert r == fitness_traces(g, Counter(TRAIN))
    # A,B,C: matched 1 of 3, not accepted -> 1/4 ; A,C: (2+1)/3 = 1
    assert abs(r["fitness"] - (3 * 0.25 + 1.0) / 4) < 1e-12 and r["accept_rate"] == 0.25


def test_trie():
    t = PrefixTrie(TRAIN)
    assert t.match(("A", "B", "C")) == (3, True)
    assert t.match(("A", "B")) == (2, False)           # prefix but not a complete trace
    assert t.match(("A", "X", "C")) == (1, False)
    assert t.match(()) == (0, False)


def test_precision_formulas():
    ctx = LogContext(TRAIN)
    walks = [(("A", "C"), True),                       # exact: soft (2+1)/3=1, bigram 3/3
             (("A", "B"), True),                       # soft 2/3, bigrams S-A ok, A-B ok, B-E no -> 2/3
             (("C",), False)]                          # no END: soft 0/2, bigram S-C no -> 0
    p = precision_scores(walks, ctx)
    assert abs(p["precision_exact"] - 1 / 3) < 1e-12
    assert abs(p["precision_soft"] - (1 + 2 / 3 + 0) / 3) < 1e-12
    assert abs(p["precision_bigram"] - (1 + 2 / 3 + 0) / 3) < 1e-12


def test_walk_cap_and_flower():
    ctx = LogContext(TRAIN)
    assert ctx.walk_cap == 5                           # ceil(1.5 * 3)
    g = Genome(); a = g.add_node("A")
    g.add_edge(START_ID, a); g.add_edge(a, a)          # never reaches END
    walks = sample_walks(g, 3, ctx.walk_cap, 0)
    assert all(len(s) == 5 and not ok for s, ok in walks)
    fl = evaluate_train(flower_genome(ctx.activities), ctx)
    assert fl["train_fitness"] == 1.0 and fl["precision_exact"] < fl["precision_soft"] < 0.6


def test_size_counts_dead_end_paths():
    """Regression: cutting the edge into END must not make the replayable path free."""
    g = dfg_genome([("A", "B", "C")])
    n0, e0 = g.size()
    c = [n for n, l in g.labels.items() if l == "C"][0]
    g.remove_edge(c, END_ID)
    g.add_edge(START_ID, END_ID)                       # keep it valid
    assert g.size() == (n0, e0)                        # one edge out, one edge in
    orphan = g.add_node("X"); g.add_edge(orphan, END_ID)
    assert g.size() == (n0, e0)                        # unreachable from START: free


def test_size_penalty_is_normalised_by_dfg():
    ctx = LogContext(TRAIN)
    r = evaluate_train(dfg_genome(TRAIN), ctx)
    assert abs(r["size_penalty"] - ctx.w_size) < 1e-12  # the DFG itself pays exactly w_size


def test_score_variants_and_test_precision():
    from src.metrics import evaluate
    test = [("A", "C")]
    a = evaluate(dfg_genome(TRAIN), TRAIN, test, LogContext(TRAIN))
    b = evaluate(dfg_genome(TRAIN), TRAIN, test, LogContext(TRAIN, w_prec=0.5))
    assert a["score"] == a["score_A"] and b["score"] == b["score_B"] and a["score_B"] == b["score_B"]
    assert abs(a["score_A"] - a["score_B"] - 0.5 * a["precision_soft"]) < 1e-12
    # same walks, scored against a smaller log: A,B,C walks are not in the test log
    assert a["test_precision_exact"] <= a["precision_exact"]
    assert 0 <= a["test_precision_soft"] <= a["precision_soft"]
