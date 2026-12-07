# Evolving process models (NEAT-like) -- EA course project #16
Run: `python -m venv venv && venv/bin/pip install pm4py pandas scipy numpy matplotlib networkx pytest`,
then `venv/bin/python -m pytest tests` and `venv/bin/python -m experiments.run_baselines data/*.csv`.
Layout: src/logio (load+split by case), graph_model (Genome = shared contract), replay, metrics (evaluate), baselines, neat_pm (evolution).
Metrics (see src/metrics.py): soft fitness and soft precision (headline), accept rate, exact and bigram precision,
size = nodes + edges reachable from START; score = fitness + soft precision - 0.15 * size / DFG size.
Start genomes: star (NEAT complexification), dfg; flower = accept-everything reference.
