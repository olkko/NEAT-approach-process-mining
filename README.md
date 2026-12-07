# Evolving process models (NEAT-like) -- EA course project #16
Run: `pip install pm4py pandas scipy numpy matplotlib` then `python -m tests.test_smoke`,
`python -m experiments.run_baselines data/<log>.xes`.
Layout: src/logio (load+split by case), graph_model (Genome = shared contract), replay, metrics (evaluate), baselines, neat_pm (evolution).
Metrics: fitness (soft, prefix-based), accept_rate (exact replay), precision (random-walk vs train variants), size, scalar score.
