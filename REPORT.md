# Evolving process models with a NEAT-like algorithm (EA course project #16)

## 1. Problem and research question

Process discovery builds a model of a process from an event log: for each case, the
ordered list of activities that happened. We evolve the simplest such model, a directed
**process graph** (activities as nodes, explicit START and END, edge u→v = "v may directly
follow u", loops allowed, no concurrency), with a NEAT-like algorithm.

**Research question.** Can a NEAT-like algorithm discover a compact process graph that fits
the training traces and performs well on held-out cases?

**Short answer.** Only when it starts from the directly-follows graph (DFG). NEAT-dfg
significantly raises test precision over the DFG on all three logs, at a small,
significant cost in test fitness on two of them. Started from the minimal "star" graph,
as NEAT normally starts, it produces compact models that fail on held-out cases; on
purchasingExample it fails completely. Speciation, the part of NEAT meant to protect new
structure, does not help on these logs.

## 2. Data and preprocessing

Three CSV event logs (Disco/ProM exports) from `data/`:

| log | cases | variants | activities | mean length | max length | train / test cases | walk cap | DFG size (n+e) |
|---|---|---|---|---|---|---|---|---|
| logExample | 3885 | 354 | 6 | 1.94 | 30 | 2720 / 1165 | 45 | 52 |
| purchasingExample | 608 | 70 | 21 | 15.0 | 44 | 426 / 182 | 66 | 55 |
| repairExample | 1104 | 61 | 8 | 7.0 | 15 | 773 / 331 | 23 | 35 |

(Split and walk-cap columns are for repetition 0; the cap is ⌈1.5 × longest training trace⌉.)

**Preprocessing** (`src/logio.py`):
- The files use CR line endings and columns named `Case ID`/`Activity`; the loader maps these to the standard names.
- Dates are parsed with explicit formats, because `9.3.10 8:05` is day-first.
- Only `lifecycle:transition = complete` events are kept. This drops a single unfinished event in repairExample.
- Events within a case are ordered by **start** time, with file order breaking ties. On repairExample this reproduces the exporting tool's 60 variants exactly; ordering by completion time gave 61 variants and 19 inconsistent variant labels, because activities overlap.
- No activity filtering was applied, since no activity occurs fewer than 5 times.

**logExample is a weak benchmark.** 64% of its cases are a single event, and its DFG contains
44 of the 48 possible edges, so the DFG is almost the flower model.

**Split.** A case-level 70/30 split, never splitting a case. For repetition k the split seed is k
and the NEAT seed is k. Every method sees the same 30 splits, so all comparisons are paired
by repetition.

## 3. Genome, replay and metrics

**Genome** (`src/graph_model.py`): nodes with integer ids and labels; START = 0, END = 1;
edges `(u, v)` carry a NEAT innovation number. Several nodes may share a label
(**duplicate-label nodes**), which lets one activity behave differently in different
contexts. A genome is valid if END is reachable from START.

**Replay** (`src/replay.py`): NFA simulation, so duplicate labels and loops are handled. Each
distinct trace is replayed once and weighted by its frequency.
- *Soft fitness* of a trace = (longest replayable prefix + [trace accepted]) / (length + 1).
- *Accept rate* = share of traces replayed exactly (secondary).

**Precision** (`src/metrics.py`): uniform random walks from START, capped at the walk cap.
- *Soft precision* = mean over walks of (longest prefix of the walk that is a prefix of a
  training trace + [walk is exactly a training trace]) / (walk length + 1). This is the
  headline precision.
- *Exact precision* = share of walks that are exactly a training trace.
- *Bigram precision* = share of a walk's directly-follows pairs seen in training (a sanity check).
- *Test precision* scores the same walks against the test log.

**Size** = nodes + edges **reachable from START**. Penalty = 0.15 × size / (size of the DFG of the
same training set).

**Two objectives.**
- `score_A = fitness + soft precision − penalty` (the original formula)
- `score_B = fitness + 0.5 × soft precision − penalty`

NEAT optimises one of them, on the training set only.

**Two loopholes found during development** (both fixed before the experiments):
1. *Size loophole.* Size originally counted only nodes on complete START→END paths. Evolution
   learned to delete the last edge into END: the whole main path of purchasingExample then
   counted as free, while still earning about 95% of the soft fitness, because replay and
   walks still follow it. Size now counts everything reachable from START, with a
   regression test.
2. *Precision on many-variant logs.* Exact precision is near 0 when most traces are unique,
   so soft precision was added and used in the score instead.

**Evaluation protocol.** During evolution, precision uses 500 walks with seed 0, the same for
every genome. Every final model, baselines included, is re-scored on **fresh walks**
(2,000 walks, seed 1, the same for all methods). The tables and tests use the fresh numbers;
the 500-walk numbers appear only in the generation histories.

## 4. NEAT adaptation (`src/neat_pm/`, ported from lab-06)

| mechanism | lab-06 | here |
|---|---|---|
| innovation tracking | one tracker per run: same (src,dst) → same number, same split → same node | same; split nodes keyed by (innovation, label), so a node id always means the same label |
| crossover | align by innovation; matching genes from either parent; disabled with p=0.75 if disabled in either; disjoint/excess from the fitter parent | same; genes have no weights, so crossover recombines which matching edges are on |
| compatibility distance | c1·E + c2·D + c3·W (W = mean weight difference) | W = share of matching genes whose enabled state differs; c1=c2=1, c3=0.4 |
| speciation | first compatible representative, else a new species; fixed threshold 3.0 | same, but the threshold **adapts** (±0.3 per generation) towards 5 species |
| fitness sharing, offspring | mean shifted fitness per species, largest-remainder rounding | same |
| stagnation | species without improvement for 15 generations stop breeding; the best species is kept | same |
| reproduction, elitism | top 20% are parents, champion copied if species size > 5, 25% mutation-only | same |
| mutations | add connection, split node (+ weight mutation) | **add edge** (may re-enable a disabled gene), **remove edge** (new), **split edge** (inserts a node with a random existing activity label, i.e. a duplicate-label node); rates 0.5 / 0.3 / 0.15 |
| validity | n/a | mutations leaving END unreachable are rejected; an invalid crossover child falls back to a copy of the fitter parent |

Why the threshold adapts: with the lab's fixed threshold of 3.0, nearly every genome forms its
own species (median about 42 species in a population of 50, see `species_vs_generation.png`).
That removes most selection pressure and disables elitism, which needs a species larger than 5.
There is no node-label-change mutation, because it would break the id→label invariant that
crossover alignment and the evaluation cache rely on.

**Variants.**
- `NEAT-star`: starts from the star genome (START→a→END for each activity), i.e. complexification.
- `NEAT-dfg`: starts from the DFG.
- `NEAT-guided`: star start, but with probability 0.5 add-edge picks only label pairs that occur
  directly one after another in the training traces. It is a separately named variant and
  never mixed into the plain NEAT results.

**Ablations** of NEAT-star and NEAT-dfg:
- `/no-spec`: one species (threshold ∞, as in the lab code);
- `/no-size`: penalty weight 0 while optimising, but reported with the standard penalty;
- `/fixed-thr`: the lab's fixed threshold of 3.0.

**Baselines.** DFG; flower (accepts everything; fitness 1, precision about 0); Inductive Miner
(pm4py, noise 0.0), compared on accept rate and precision only. IM's size counts Petri-net
places and transitions, which is not comparable to graph size, and its soft fitness is undefined.

## 5. Experimental setup

- **Repetitions:** 3 logs × 30 repetitions.
- **Budget:** population 50, 100 generations plus the initial one, i.e. **5,050 individuals
  evaluated per NEAT run** for every variant. Cached repeats count toward the budget; distinct
  evaluations number about 3,400–4,500.
- **Objectives:** every NEAT variant and ablation runs once with objective A and once with B.
- **Size:** 1,890 result rows. The run took 34 minutes on 6 processes, about 3.3 CPU-hours of
  NEAT. Median runtime per run: NEAT-star 5.4 s, NEAT-dfg 7.7 s, NEAT-guided 5.6 s, fixed-threshold
  ablations 8.7–12.2 s (more species to manage), DFG 0.01 s, IM 0.16 s.
- **Statistics** (`analysis/stats.py`): for each log, comparison and metric, over the 30 paired
  differences:
  - Wilcoxon signed-rank test and sign test, both two-sided;
  - median difference and matched-pairs rank-biserial r;
  - Holm correction within each objective's family of 93 tests.

  "Significant" means Holm-corrected Wilcoxon p < 0.05. Full tables are in
  `reports/tables/tables.md` and `paired_tests.csv`.
- **Reproduction:** `python -m experiments.run_experiments`, then `python -m analysis.stats`,
  `python -m analysis.plots` and `python -m analysis.render_graphs`.

## 6. Results

### 6.1 Headline metrics, objective A (mean ± std over 30 repetitions, fresh walks)

| log | method | train fitness | test fitness | train precision | **test precision** | test accept | size |
|---|---|---|---|---|---|---|---|
| logExample | DFG | 1.000 ± 0.000 | 1.000 ± 0.001 | 0.391 ± 0.009 | 0.357 ± 0.021 | 1.000 ± 0.001 | 52.9 ± 0.3 |
| logExample | flower | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.378 ± 0.012 | 0.349 ± 0.019 | 1.000 ± 0.000 | 56.0 ± 0.0 |
| logExample | IM | – | – | 0.408 ± 0.016 | 0.365 ± 0.038 | 1.000 ± 0.000 | – |
| logExample | NEAT-star | 0.847 ± 0.024 | 0.846 ± 0.025 | 0.997 ± 0.005 | 0.968 ± 0.055 | 0.801 ± 0.024 | 20.2 ± 4.7 |
| logExample | NEAT-dfg | 0.883 ± 0.061 | 0.882 ± 0.059 | 0.925 ± 0.058 | 0.879 ± 0.099 | 0.846 ± 0.058 | 36.2 ± 17.9 |
| logExample | NEAT-guided | 0.856 ± 0.021 | 0.855 ± 0.026 | 0.997 ± 0.003 | 0.964 ± 0.044 | 0.804 ± 0.025 | 21.7 ± 3.8 |
| purchasing | DFG | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.909 ± 0.008 | 0.872 ± 0.021 | 1.000 ± 0.000 | 55.0 ± 0.0 |
| purchasing | flower | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.000 | 1.000 ± 0.000 | 506.0 ± 0.0 |
| purchasing | IM | – | – | 0.631 ± 0.005 | 0.614 ± 0.014 | 0.998 ± 0.003 | – |
| purchasing | NEAT-star | 0.215 ± 0.053 | 0.212 ± 0.053 | 0.617 ± 0.244 | 0.617 ± 0.244 | 0.086 ± 0.055 | 13.6 ± 8.2 |
| purchasing | NEAT-dfg | 0.978 ± 0.011 | 0.978 ± 0.011 | 0.971 ± 0.022 | 0.961 ± 0.035 | 0.957 ± 0.036 | 51.2 ± 2.8 |
| purchasing | NEAT-guided | 0.541 ± 0.174 | 0.540 ± 0.177 | 0.757 ± 0.294 | 0.755 ± 0.293 | 0.296 ± 0.136 | 33.4 ± 20.7 |
| repair | DFG | 1.000 ± 0.000 | 0.999 ± 0.001 | 0.712 ± 0.050 | 0.640 ± 0.013 | 0.997 ± 0.003 | 34.1 ± 0.9 |
| repair | flower | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.025 ± 0.001 | 0.025 ± 0.001 | 1.000 ± 0.000 | 90.0 ± 0.0 |
| repair | IM | – | – | 0.770 ± 0.119 | 0.654 ± 0.084 | 0.999 ± 0.002 | – |
| repair | NEAT-star | 0.425 ± 0.100 | 0.422 ± 0.101 | 0.976 ± 0.046 | 0.830 ± 0.110 | 0.089 ± 0.111 | 15.2 ± 6.9 |
| repair | NEAT-dfg | 0.999 ± 0.001 | 0.999 ± 0.001 | 0.784 ± 0.071 | 0.686 ± 0.021 | 0.997 ± 0.005 | 39.0 ± 4.2 |
| repair | NEAT-guided | 0.847 ± 0.136 | 0.844 ± 0.138 | 0.859 ± 0.089 | 0.754 ± 0.090 | 0.722 ± 0.252 | 34.6 ± 7.0 |

**Objective B** (NEAT rows; the baselines don't depend on the objective):

| log | method | test fitness | test precision | test accept | size |
|---|---|---|---|---|---|
| logExample | NEAT-star | 0.881 ± 0.024 | 0.934 ± 0.071 | 0.826 ± 0.028 | 24.7 ± 3.6 |
| logExample | NEAT-dfg | 0.948 ± 0.020 | 0.802 ± 0.059 | 0.917 ± 0.034 | 48.3 ± 7.4 |
| logExample | NEAT-guided | 0.861 ± 0.027 | 0.966 ± 0.027 | 0.812 ± 0.026 | 21.8 ± 5.2 |
| purchasing | NEAT-star | 0.251 ± 0.054 | 0.762 ± 0.227 | 0.107 ± 0.048 | 12.5 ± 5.9 |
| purchasing | NEAT-dfg | 0.980 ± 0.013 | 0.950 ± 0.041 | 0.961 ± 0.043 | 51.3 ± 2.2 |
| purchasing | NEAT-guided | 0.592 ± 0.124 | 0.791 ± 0.236 | 0.299 ± 0.052 | 31.5 ± 12.1 |
| repair | NEAT-star | 0.587 ± 0.095 | 0.802 ± 0.100 | 0.188 ± 0.182 | 25.3 ± 7.3 |
| repair | NEAT-dfg | 0.999 ± 0.001 | 0.677 ± 0.017 | 0.998 ± 0.002 | 36.2 ± 2.8 |
| repair | NEAT-guided | 0.979 ± 0.040 | 0.685 ± 0.035 | 0.949 ± 0.089 | 40.2 ± 5.7 |

**Aggregate across the three logs** (mean over all runs, objective A):

| method | test fitness | test precision | test accept | size |
|---|---|---|---|---|
| DFG | 1.000 | 0.623 | 0.999 | 47.3 |
| IM | – | 0.544 | 0.999 | – |
| NEAT-dfg | 0.953 | 0.842 | 0.934 | 42.1 |
| NEAT-guided | 0.746 | 0.824 | 0.607 | 29.9 |
| NEAT-star | 0.493 | 0.805 | 0.325 | 16.4 |

Under objective B: NEAT-dfg 0.976 / 0.809 / 0.958 / 45.3. Medians are in
`reports/tables/aggregate_median.csv`. Averaging across logs mixes very different logs; read
the per-log rows first.

### 6.2 Significance (objective A; Holm-corrected Wilcoxon p, rank-biserial r)

**NEAT-dfg vs DFG**
- logExample: test precision +0.53 (median; p < 0.001, r = 1.0), test fitness −0.10 (p < 0.001,
  r = −1.0), size −10.5 (p = 0.004).
- purchasing: test precision +0.09 (p < 0.001, r = 0.99), test fitness −0.02 (p < 0.001), size −4
  (p < 0.001).
- repair: test precision +0.04 (p < 0.001, r = 1.0); test fitness **not significantly
  different**; size **+3.5, i.e. larger** than the DFG (p < 0.001).

**NEAT-star vs DFG**
- Test fitness is significantly lower on all logs: median −0.16, −0.78 and −0.58.
- Models are significantly smaller.
- Test precision is higher on logExample and repair, and **lower on purchasing** (−0.33,
  p < 0.001). See 7.1.

**NEAT-guided vs NEAT-star**
- purchasing and repair: test fitness much higher (+0.35 and +0.41, p < 0.001), with larger models.
- repair: test precision slightly lower (−0.06, p = 0.039).
- logExample: no significant difference on any metric.

**Ablations vs full NEAT**
- `NEAT-dfg/no-spec` (one species) is **not worse** than full NEAT-dfg:
  - logExample: smaller models (−25) with higher test precision (+0.09, p = 0.009), but lower
    test fitness (−0.06, p = 0.013);
  - purchasing: higher test precision (+0.03, p = 0.003), smaller (−3), slightly lower fitness
    (−0.01, p = 0.013);
  - repair: no significant difference.
- `NEAT-star/no-spec` raises test precision on purchasing (+0.47, p = 0.001), lowers test fitness
  on repair (−0.06, p = 0.013), and shows no significant difference on logExample.
- `/fixed-thr` (the lab's speciation) is significantly worse than the adaptive threshold on test
  precision for NEAT-dfg on every log: −0.18, −0.06, −0.02. It also gives larger models on
  logExample. Adaptive speciation is better than the lab's version, but not better than no
  speciation at all.
- `/no-size` gives significantly larger models everywhere: +35.5, +4, +16.5 for NEAT-dfg;
  +21.5, +84.5, +19 for NEAT-star. Fitness is higher where significant, and precision is lower on
  logExample and, for NEAT-star, on purchasing. The penalty does what it is meant to do.

**IM**
- vs DFG: test precision is lower on purchasing (−0.26, p < 0.001) and not different on the other
  two logs; test accept is higher on repair (p = 0.010).
- NEAT-dfg vs IM: test precision is higher on logExample and purchasing (p < 0.001), not
  different on repair; test accept is lower on logExample and purchasing.

**Under objective B** the directions of NEAT-dfg vs DFG are the same, with smaller precision
gains and smaller fitness losses. The NEAT-dfg size difference on logExample is no longer
significant, and the NEAT-dfg/no-spec differences on purchasing disappear.

Summary: 117 of 186 tests are significant after Holm. Absence of significance is listed explicitly
in the tables and is a real result: for example, speciation makes no difference on repair, and
NEAT-guided makes no difference on logExample.

### 6.3 Figures (`reports/figures/`)

- `score_vs_generation.png`: best-so-far score (median and IQR). NEAT-dfg starts at the DFG level
  and creeps up. NEAT-star and NEAT-guided climb from far below; on purchasing they stay far
  below the DFG.
- `nodes_vs_generation_{A,B}.png`, `edges_vs_generation_{A,B}.png`: size trajectories.
- `species_vs_generation.png`: about 5 species with the adaptive threshold against about 42 with
  the lab's fixed threshold.
- `precision_vs_fitness_{A,B}.png`: test precision against test fitness, with marker area
  proportional to size.
- `boxplots_{A,B}.png`: test fitness, test precision, test accept and size per method and log.
- `graphs_repairExample.png`, `graphs_purchasingExample.png`: typical models (the repetition
  with the median NEAT-dfg test precision) next to the DFG of the same split.

### 6.4 Example models

- **purchasing, repetition 17.** NEAT-dfg keeps all 23 nodes but has **two copies of "Create
  Purchase Order"**, both reached from "Settle Conditions With Supplier". Test precision rises
  from 0.879 (DFG) to 0.962 at test fitness 0.985. NEAT-guided on the same split keeps only the
  first 6 activities (8 nodes, 11 edges): precision 0.926, but test fitness 0.485.
- **repair, repetition 2.** NEAT-dfg duplicates "Analyze Defect" and "Repair (Complex)"
  (4 duplicate-label nodes, 12 nodes and 33 edges against the DFG's 10 and 24). Test precision
  rises from 0.653 to 0.677 at test fitness 0.995.

Across the 30 repair runs, 16 NEAT-dfg models contain at least one duplicate-label node.

## 7. Discussion, limitations and failures

1. **NEAT-star fails on purchasing (negative result).** Starting from the star, add-edge chooses
   uniformly among about 480 candidate pairs (23 nodes). The population settles on short, very
   precise models covering only the first activities. Test fitness is 0.21 and accept rate 0.09;
   even test precision is below the DFG's. Complexification from a minimal genome, NEAT's central
   idea, does not reach the DFG's quality on a 21-activity log within 5,050 evaluations.
   NEAT-guided, which prefers edges seen in the log, raises test fitness to 0.54 but stays far
   below the DFG.
2. **The logExample loophole: dropping behaviour pays under objective A.** Because precision is
   weighted as much as fitness, a model that ignores part of the behaviour gets a higher score
   than the DFG. NEAT-star loses about 15% of test fitness (0.846) and NEAT-dfg about 12% (0.882),
   yet their median score_A (1.78 and 1.69) is far above the DFG's (1.24). Objective B roughly
   halves the loss for NEAT-dfg (test fitness 0.948) but barely changes NEAT-star (0.881). Both
   are artefacts of the scalar score on a log where 64% of cases are a single event; which
   trade-off is "right" is a modelling decision that evolution cannot settle.
3. **Speciation does not help.** No speciation matches or beats full NEAT-dfg on all three logs.
   The lab's fixed threshold is clearly worse. A plausible reason is that a genome without
   weights changes little per mutation, so protecting innovations matters less than selection
   pressure.
4. **Train vs test precision on repairExample.** The DFG's soft precision is 0.712 against train
   but 0.640 against test (30-repetition means; 0.75 against 0.65 on split 0). On split 0, one
   truncated case, `(Register, Analyze Defect)`, gives the DFG an early exit
   `Analyze Defect → END`, and 24% of the uniform random walks take it. Those walks are exactly
   a training trace but never a test trace, which inflates train precision. Such a truncated
   case is in the training set in 19 of 30 splits. NEAT-dfg does **not** remove this exit: it
   keeps it in 20 of 30 runs. Its repair gains come from other edits, mainly duplicate-label
   nodes.
5. **Duplicate nodes and the precision measure.** Under uniform random walks, duplicating a node
   also changes how often the walk takes each branch, even where the set of accepted traces
   stays the same. Part of NEAT-dfg's precision gain on repair may therefore re-weight the
   walk towards frequent paths rather than make the model stricter. We did not separate these
   two effects; a language-based precision (e.g. alignment- or automaton-based) would.
6. **Robustness of precision to the walk sample.** The optimisation-walk precision (500 walks,
   seed 0) minus the fresh-walk precision (2,000 walks, seed 1):
   - pilot (3 repetitions, main methods): at most 0.011;
   - full run (1,620 NEAT runs): mean +0.006, 95th percentile 0.030, maximum 0.064 (largest for
     the no-size ablations, 0.058–0.064; at most 0.049 for the main variants).

   The positive mean shows a small optimistic bias from evaluating on the optimisation walks.
   The headline numbers use fresh walks, so this bias does not affect the tables or tests.
7. **Inductive Miner is not comparable on size**, and soft fitness is undefined for it; it is
   compared on accept rate and precision only. Its play-out had to be seeded to be reproducible.
8. **Limits of the model class and the data.**
   - The graphs have no concurrency: interleavings must be enumerated as edges, which is why the
     DFG of repair (where activities overlap) has low precision.
   - The three logs are small teaching logs. logExample is nearly unstructured.
   - Results may differ on real logs with thousands of variants (e.g. Sepsis, BPI 2012), which
     were not run.
9. **Other design choices that affect results:**
   - the adaptive threshold (target 5 species), which replaced the lab's fixed threshold;
   - the size penalty weight 0.15 and its normalisation by the DFG size;
   - uniform random walks as the precision measure;
   - common random walks during optimisation (every genome is scored on the same 500 walks).

## 8. Conclusion

A NEAT-like algorithm can improve on the DFG, but only when it starts from it. NEAT-dfg gives
significantly higher test precision on all three logs (median +0.04 to +0.53) for a small fitness
loss (0 to −0.10). Its models are smaller than the DFG on two logs and slightly larger on repair.
The two characteristic NEAT ingredients did not help:
- *complexification from a minimal genome* fails on the 21-activity purchasing log;
- *speciation* is matched or beaten by a single species.

The scalar score also has a weakness: on a log dominated by single-event cases it rewards models
that ignore 12–15% of the behaviour.
