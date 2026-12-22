"""NEAT loop for process graphs (ported from lab-06 neat_evolution.py, speciation.py,
offspring_allocator.py, species.py).

Per generation (lab order): speciate the current generation (representatives = random members
of the previous generation's species; join the first compatible species, else found a new one),
drop stagnant species (the best species is always kept), divide the offspring between species
by explicit fitness sharing (weight = mean shifted fitness of the species, largest-remainder
rounding), and breed each species from its best `survival_threshold` members: the champion is
copied unchanged if the species has more than `min_champion_species_size` members (elitism),
the other children come from mutation only (`mutation_only_rate`) or crossover + mutation.

Fitness = evaluate_train(...)["score"] on TRAIN only, cached by phenotype (set of enabled edges).
No speciation (ablation) = compatibility_threshold=inf, i.e. one species (as in the lab CLI).
"""
import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from ..metrics import LogContext, evaluate_train
from .genome import start_genome
from .operators import Mutator, crossover, compatibility_distance


@dataclass
class NeatConfig:
    pop_size: int = 50
    generations: int = 100            # new generations after the initial one
    seed: int = 0
    start: str = "star"               # "star" (complexify) or "dfg" (ablation)
    guided_add: float = 0.0           # >0: variant NEAT-guided (add-edge prefers train bigrams)
    p_add: float = 0.5
    p_remove: float = 0.3
    p_split: float = 0.15
    c1: float = 1.0                   # excess
    c2: float = 1.0                   # disjoint
    c3: float = 0.4                   # enabled-state mismatch of matching genes
    compatibility_threshold: float = 3.0   # initial value (lab default); math.inf -> no speciation
    target_species: int = 5           # adapt the threshold towards this many species (0: fixed,
                                      # as in the lab; with 3.0 fixed nearly every genome was its own species)
    threshold_step: float = 0.3
    survival_threshold: float = 0.2
    mutation_only_rate: float = 0.25
    min_champion_species_size: int = 5
    max_stagnation: int = 15
    disable_rate: float = 0.75


@dataclass
class Individual:
    genome: object
    metrics: dict

    @property
    def fitness(self):
        return self.metrics["score"]


@dataclass
class Species:
    representative: Individual
    members: list
    best_fitness: float
    last_improvement: int

    @property
    def best(self):
        return max(self.members, key=lambda m: m.fitness)        # first on ties

    def ordered(self):
        return sorted(self.members, key=lambda m: m.fitness, reverse=True)  # stable


@dataclass
class NeatResult:
    best: Individual
    history: list
    config: dict
    evaluations: int
    cache_hits: int
    runtime: float
    tracker: object = field(repr=False, default=None)


class Neat:
    def __init__(self, train, cfg: NeatConfig, ctx: LogContext = None):
        self.cfg = cfg
        self.ctx = ctx or LogContext(train)
        self.rng = np.random.default_rng(cfg.seed)
        self.start, self.tracker = start_genome(cfg.start, self.ctx.activities, list(self.ctx.variants))
        self.mutate = Mutator(self.tracker, self.ctx.activities, self.rng,
                              cfg.p_add, cfg.p_remove, cfg.p_split,
                              cfg.guided_add, frozenset(self.ctx.bigrams))
        self.cache, self.hits = {}, 0
        self.threshold = cfg.compatibility_threshold
        self.species = []

    # ---- evaluation (cached) ----
    def evaluate(self, g):
        k = g.key()
        if k in self.cache:
            self.hits += 1
        else:
            self.cache[k] = evaluate_train(g, self.ctx)
        return Individual(g, self.cache[k])

    # ---- speciation (lab Speciation) ----
    def speciate(self, individuals, gen):
        cfg = self.cfg
        new = [Species(s.members[int(self.rng.integers(len(s.members)))], [], s.best_fitness,
                       s.last_improvement) for s in self.species]
        for ind in individuals:
            for sp in new:
                if compatibility_distance(sp.representative.genome, ind.genome,
                                          cfg.c1, cfg.c2, cfg.c3) < self.threshold:
                    sp.members.append(ind)
                    break
            else:
                new.append(Species(ind, [ind], ind.fitness, gen))
        alive = [s for s in new if s.members]
        for s in alive:
            if s.best.fitness > s.best_fitness:
                s.best_fitness, s.last_improvement = s.best.fitness, gen
        return alive

    def adapt_threshold(self):
        cfg = self.cfg
        if cfg.target_species and math.isfinite(self.threshold):
            if len(self.species) < cfg.target_species:
                self.threshold = max(cfg.threshold_step, self.threshold - cfg.threshold_step)
            elif len(self.species) > cfg.target_species:
                self.threshold += cfg.threshold_step

    # ---- offspring allocation (lab OffspringAllocator, explicit fitness sharing) ----
    @staticmethod
    def allocate(species, total, min_weight=1e-6):
        lo = min(0.0, min(m.fitness for s in species for m in s.members))
        w = np.array([sum(m.fitness - lo + min_weight for m in s.members) / len(s.members)
                      for s in species])
        alloc = w / w.sum() * total
        out = np.floor(alloc).astype(int)
        for i in np.argsort(alloc - out, kind="stable")[::-1][: total - int(out.sum())]:
            out[i] += 1
        return out.tolist()

    # ---- reproduction (lab NeatEvolution._reproduce / _make_child) ----
    def reproduce(self, sp, n):
        cfg = self.cfg
        if n == 0:
            return []
        parents = sp.ordered()[: max(1, int(len(sp.members) * cfg.survival_threshold))]
        kids = [sp.best.genome] if len(sp.members) > cfg.min_champion_species_size else []
        while len(kids) < n:
            p1 = parents[int(self.rng.integers(len(parents)))]
            if len(parents) == 1 or self.rng.random() < cfg.mutation_only_rate:
                kids.append(self.mutate(p1.genome))
                continue
            p2 = parents[int(self.rng.integers(len(parents)))]
            fit, weak = (p1, p2) if p1.fitness >= p2.fitness else (p2, p1)
            kids.append(self.mutate(crossover(fit.genome, weak.genome, self.rng, cfg.disable_rate)))
        return kids

    def record(self, gen, pop, t0, bsf):
        b = max(pop, key=lambda m: m.fitness)
        return dict(generation=gen, best_score=b.fitness,
                    bsf_score=bsf.fitness, bsf_nodes=bsf.metrics["nodes"], bsf_edges=bsf.metrics["edges"],
                    mean_score=float(np.mean([m.fitness for m in pop])),
                    best_nodes=b.metrics["nodes"], best_edges=b.metrics["edges"],
                    mean_nodes=float(np.mean([m.metrics["nodes"] for m in pop])),
                    mean_edges=float(np.mean([m.metrics["edges"] for m in pop])),
                    best_train_fitness=b.metrics["train_fitness"],
                    best_precision_soft=b.metrics["precision_soft"],
                    best_train_accept=b.metrics["train_accept"],
                    species=len(self.species), threshold=self.threshold,
                    unique_evals=len(self.cache), elapsed=time.time() - t0)

    def run(self, verbose=False):
        cfg, t0 = self.cfg, time.time()
        pop = [self.evaluate(self.start)] + [self.evaluate(self.mutate(self.start))
                                             for _ in range(cfg.pop_size - 1)]
        best, history = None, []
        for gen in range(cfg.generations + 1):
            b = max(pop, key=lambda m: m.fitness)
            if best is None or b.fitness > best.fitness:
                best = b                                   # best-so-far (first on ties)
            self.species = self.speciate(pop, gen)
            history.append(self.record(gen, pop, t0, best))
            if verbose and (gen % 10 == 0 or gen == cfg.generations):
                h = history[-1]
                print(f"gen {gen:3d} best {h['best_score']:.4f} mean {h['mean_score']:.4f} "
                      f"n/e {h['best_nodes']}/{h['best_edges']} species {h['species']} "
                      f"fit {h['best_train_fitness']:.3f} prec {h['best_precision_soft']:.3f}", flush=True)
            if gen == cfg.generations:
                break
            self.adapt_threshold()
            top = max(self.species, key=lambda s: s.best.fitness)
            self.species = [s for s in self.species
                            if s is top or gen - s.last_improvement < cfg.max_stagnation]
            counts = self.allocate(self.species, cfg.pop_size)
            pop = [self.evaluate(g) for s, n in zip(self.species, counts) for g in self.reproduce(s, n)]
        return NeatResult(best, history, asdict(cfg), len(self.cache), self.hits,
                          time.time() - t0, self.tracker)


def run_neat(train, cfg: NeatConfig = None, ctx: LogContext = None, verbose=False):
    return Neat(train, cfg or NeatConfig(), ctx).run(verbose)
