# neat_pm: NEAT-like evolution of process graphs

Ported from the lab-06 NEAT code (`~/Documents/labs/evol_algo/lab-06`, `neural_network_synthesis/neat`),
adapted to `src.graph_model.Genome`. Usage:

```python
from src.neat_pm.evolution import NeatConfig, run_neat
res = run_neat(train, NeatConfig(start="star", seed=0))   # or start="dfg"
res.best.genome, res.best.metrics, res.history            # history: one dict per generation
```

| file | lab counterpart | what changed |
|---|---|---|
| `genome.py` | `innovation_tracker.py`, `gene.py`, `genotype.py` | genes are edges; disabled genes kept in `NeatGenome.disabled`; split nodes keyed by (innovation, label) |
| `operators.py` | `add_connection_mutation.py`, `split_node_mutation.py`, `matching_crossover.py`, `compability_distance.py` | add-edge may re-enable a disabled gene; new remove-edge; split inserts a duplicate-label node; distance's weight term = share of matching genes with a different enabled state |
| `evolution.py` | `neat_evolution.py`, `speciation.py`, `offspring_allocator.py`, `species.py` | same algorithm; evaluation cache by phenotype; adaptive compatibility threshold (target 5 species) |

Fitness = `src.metrics.evaluate_train(genome, ctx)["score"]` on TRAIN only. Invalid genomes
(END unreachable from START) are never produced: such mutations are rejected, invalid crossover
children fall back to a copy of the fitter parent. No node-label-change mutation (it would break
"a node id always denotes the same label", which crossover alignment and the cache rely on).
Ablation "no speciation" = `compatibility_threshold=math.inf` (one species), as in the lab CLI.
