# neat_pm (your friend's part)
Adapt the lab-06 NEAT code to `src.graph_model.Genome`:
- innovation numbers: assign per (src_label, dst_label) pair or per (src_id,dst_id) globally, store in `Genome.edges` values
- mutations: add_edge, remove_edge, split_edge (new node with a label drawn from existing activities)
- crossover aligned by innovation number; compatibility distance; speciation
- fitness = `src.metrics.evaluate(genome, train, test)["score"]`  (optimise on TRAIN only; keep test for final report)
- start from `minimal_genome(activities)` (complexify) -- also try starting from `dfg_genome`
