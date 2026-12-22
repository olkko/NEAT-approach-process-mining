"""Unit tests for src.neat_pm: innovation tracking, crossover, distance, mutations keep
validity, offspring allocation, speciation ablation, caching and determinism."""
import os
import subprocess
import sys

import numpy as np

from src.graph_model import START_ID, END_ID
from src.metrics import LogContext
from src.neat_pm.genome import InnovationTracker, NeatGenome, start_genome
from src.neat_pm.operators import Mutator, crossover, compatibility_distance
from src.neat_pm.evolution import Neat, NeatConfig, run_neat, Species, Individual
from tests.test_smoke import toy

TRAIN = [("A", "B", "C")] * 3 + [("A", "C")]
ACTS = ["A", "B", "C"]


class ScriptedRng:
    """Like the lab's mocked generator: random() returns the scripted draws in order,
    integers(n) always returns 0 (the first candidate)."""
    def __init__(self, draws):
        self.draws = list(draws)

    def random(self):
        assert self.draws, "more random draws than scripted"
        return self.draws.pop(0)

    def integers(self, n):
        return 0


def genome(edges, tracker, labels=None):
    g = NeatGenome()
    for nid, lab in (labels or {2: "A", 3: "B", 4: "C"}).items():
        g.put_node(nid, lab)
    for s, t in edges:
        g.add_edge(s, t, tracker.edge_innovation(s, t))
    return g


# ---------------- innovation tracking ----------------
def test_same_structural_change_gets_same_innovation_and_node():
    tr = InnovationTracker(next_node_id=5)
    g1 = genome([(START_ID, 2), (2, END_ID)], tr)
    g2 = genome([(START_ID, 2), (2, END_ID)], tr)
    assert g1.edges == g2.edges                                     # same innovation numbers
    # split the same edge (integers -> 0: first edge) with the same label in two genomes
    m = Mutator(tr, ACTS, ScriptedRng([]))
    a, b = m.split_edge(g1, force=True, label="B"), m.split_edge(g2, force=True, label="B")
    new = set(a.labels) - set(g1.labels)
    assert new == set(b.labels) - set(g2.labels) and len(new) == 1
    assert a.edges == b.edges and a.disabled == b.disabled
    c = m.split_edge(g1, force=True, label="C")                     # same edge, other label
    assert set(c.labels) - set(g1.labels) != new                   # -> a different node
    n_before = len(tr.edges)
    genome([(START_ID, 2)], tr)                                     # an old edge: no new number
    assert len(tr.edges) == n_before


def test_start_genomes_share_canonical_ids():
    s, tr = start_genome("star", ACTS, TRAIN)
    d, _ = start_genome("dfg", ACTS, TRAIN, tr)
    assert {n: l for n, l in s.labels.items()} == {n: l for n, l in d.labels.items()}
    assert s.edges[(START_ID, 2)] == d.edges[(START_ID, 2)]         # shared gene, same number
    assert s.is_valid() and d.is_valid()


# ---------------- crossover ----------------
def test_crossover_aligns_by_innovation():
    tr = InnovationTracker(next_node_id=5)
    fit = genome([(START_ID, 2), (2, 3), (3, END_ID), (2, END_ID)], tr)
    other = genome([(START_ID, 2), (2, 4), (4, END_ID)], tr)
    # matching gene: START->2 only. Draw 0.1 -> take fitter's state; nothing disabled.
    child = crossover(fit, other, ScriptedRng([0.1]))
    assert child.edges == fit.edges and not child.disabled          # disjoint/excess from fitter only
    assert (2, 4) not in child.edges and 4 not in {b for _, b in child.edges}


def test_crossover_disabled_gene_rule():
    tr = InnovationTracker(next_node_id=5)
    fit = genome([(START_ID, 2), (2, END_ID), (START_ID, 3), (3, END_ID)], tr)
    other = genome([(START_ID, 2), (2, END_ID), (START_ID, 3), (3, END_ID)], tr)
    other.disable(START_ID, 3)
    # genes in innovation order: S->2, 2->E, S->3 (disabled in other), 3->E
    child = crossover(fit, other, ScriptedRng([0.1, 0.1, 0.9, 0.5, 0.1]))
    assert (START_ID, 3) in child.disabled                          # 0.5 < 0.75 -> disabled
    child = crossover(fit, other, ScriptedRng([0.1, 0.1, 0.9, 0.8, 0.1]))
    assert (START_ID, 3) in child.edges                             # 0.8 >= 0.75 -> enabled


def test_crossover_never_returns_invalid():
    tr = InnovationTracker(next_node_id=5)
    fit = genome([(START_ID, 2), (2, END_ID)], tr)
    other = genome([(START_ID, 2), (2, END_ID)], tr)
    other.disable(2, END_ID); other.add_edge(START_ID, END_ID, tr.edge_innovation(START_ID, END_ID))
    child = crossover(fit, other, ScriptedRng([0.1, 0.9, 0.1]))     # would disable 2->END
    assert child.is_valid() and child.edges == fit.edges            # fallback: copy of fitter


# ---------------- compatibility distance ----------------
def test_compatibility_distance_by_hand():
    tr = InnovationTracker(next_node_id=5)
    g1 = genome([(START_ID, 2), (2, END_ID), (2, 3)], tr)           # innovations 0,1,2
    g2 = genome([(START_ID, 2), (2, END_ID), (3, END_ID), (2, 4)], tr)  # 0,1,3,4
    g2.disable(2, END_ID)
    # matching {0,1}; limit=min(2,4)=2: only-in-1 {2} disjoint, only-in-2 {3,4} excess
    # W = 1 of 2 matching genes differs in enabled state = 0.5
    assert abs(compatibility_distance(g1, g2, 1.0, 2.0, 0.4) - (2 * 1.0 + 1 * 2.0 + 0.4 * 0.5)) < 1e-12
    assert compatibility_distance(g1, g1) == 0.0


# ---------------- mutations ----------------
def test_mutations_keep_validity_and_never_modify_parent():
    ctx = LogContext(toy())
    for kind in ("star", "dfg"):
        g, tr = start_genome(kind, ctx.activities, list(ctx.variants))
        m = Mutator(tr, ctx.activities, np.random.default_rng(1), 0.6, 0.6, 0.3)
        for _ in range(400):
            before = (dict(g.edges), dict(g.disabled), dict(g.labels))
            child = m(g)
            assert (g.edges, g.disabled, g.labels) == before        # parent untouched
            assert child.is_valid()
            for (s, t), i in {**child.edges, **child.disabled}.items():
                assert tr.edges[(s, t)] == i                        # numbers come from the tracker
                assert child.labels[s] == tr.labels[s] and child.labels[t] == tr.labels[t]
            assert not set(child.edges) & set(child.disabled)
            g = child


def test_remove_edge_rejects_disconnection_and_split_inserts_duplicate():
    tr = InnovationTracker(next_node_id=5)
    g = genome([(START_ID, 2), (2, END_ID)], tr)
    m = Mutator(tr, ACTS, ScriptedRng([]))
    assert m.remove_edge(g, force=True) is g                        # only path: rejected
    s = m.split_edge(g, force=True, label="A")                      # A -> (new A) duplicate label
    new = (set(s.labels) - set(g.labels)).pop()
    assert s.labels[new] == "A" and (START_ID, 2) in s.disabled
    assert (START_ID, new) in s.edges and (new, 2) in s.edges and s.is_valid()


# ---------------- evolution pieces ----------------
def test_offspring_allocation_sums_and_shares():
    ind = lambda f: Individual(None, {"score": f})
    sp = [Species(ind(1), [ind(1.0), ind(1.0)], 1, 0), Species(ind(3), [ind(3.0)], 3, 0)]
    counts = Neat.allocate(sp, 10)
    assert sum(counts) == 10 and counts[1] > counts[0]              # mean fitness, not sum
    assert Neat.allocate(sp, 7) in ([2, 5], [1, 6])


def small_cfg(**kw):
    return NeatConfig(**{**dict(pop_size=16, generations=8, seed=3), **kw})


def test_no_speciation_means_one_species_and_cache_accounting():
    tr = toy()
    r = run_neat(tr, small_cfg(compatibility_threshold=float("inf")))
    assert all(h["species"] == 1 for h in r.history)
    assert r.evaluations + r.cache_hits == 16 * 9                  # every individual counted once
    assert r.best.fitness >= max(h["best_score"] for h in r.history) - 1e-12


def test_determinism_with_seed():
    tr = toy()
    a, b = run_neat(tr, small_cfg()), run_neat(tr, small_cfg())
    strip = lambda h: [{k: v for k, v in x.items() if k != "elapsed"} for x in h]
    assert strip(a.history) == strip(b.history) and a.best.genome.key() == b.best.genome.key()
    c = run_neat(tr, small_cfg(seed=4))
    assert strip(c.history) != strip(a.history)


def test_determinism_across_hash_seeds():
    """Activity labels are strings: set/dict iteration must not leak PYTHONHASHSEED."""
    code = ("from tests.test_neat import small_cfg; from tests.test_smoke import toy;"
            "from src.neat_pm.evolution import run_neat;"
            "r = run_neat(toy(), small_cfg()); print(sorted(r.best.genome.edges), r.best.fitness)")
    out = set()
    for hs in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        out.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                               text=True, check=True).stdout)
    assert len(out) == 1


def test_guided_add_edge_uses_train_bigrams():
    ctx = LogContext(TRAIN)
    g, tr = start_genome("star", ctx.activities, TRAIN)
    m = Mutator(tr, ctx.activities, np.random.default_rng(0), p_guided=1.0, bigrams=frozenset(ctx.bigrams))
    for _ in range(30):
        c = m.add_edge(g, force=True)
        (u, v), = set(c.edges) - set(g.edges)
        assert (c.labels[u], c.labels[v]) in ctx.bigrams
    # (plain NEAT draws no extra random numbers when guided_add=0; checked manually that the
    #  purchasing/dfg/seed-0 run still gives 1.8039 with 22/31 as before the feature)
    rg = run_neat(toy(), small_cfg(guided_add=0.5))
    assert rg.evaluations + rg.cache_hits == 16 * 9


def test_history_best_so_far_is_monotone():
    h = run_neat(toy(), small_cfg()).history
    s = [x["bsf_score"] for x in h]
    assert s == sorted(s) and all(x["bsf_score"] >= x["best_score"] for x in h)
