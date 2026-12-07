import random
from src.graph_model import minimal_genome, dfg_genome
from src.metrics import evaluate
from src.logio import split_by_case

def toy():
    rng = random.Random(1); out = []
    for _ in range(300):
        t = ["A", rng.choice(["B", "C"])]
        d = ["D", "E"]; rng.shuffle(d); t += d
        t += ["F"] * rng.choice([0, 1, 2]); t.append("G"); out.append(tuple(t))
    return out

def test_dfg_vs_flower():
    tr = toy(); train, test = split_by_case(tr, 0.3, 0)
    dfg = evaluate(dfg_genome(train), train, test)
    flower = evaluate(minimal_genome({a for t in tr for a in t}), train, test)
    assert dfg["test_accept"] > 0.9 and dfg["precision"] > flower["precision"]
    assert flower["test_accept"] < dfg["test_accept"]
    print(dfg, flower)

def test_remove_edge_with_innovation_zero():
    from src.graph_model import Genome, START_ID, END_ID
    g = Genome(); n = g.add_node("A")
    assert g.add_edge(START_ID, n, innov=0) and g.add_edge(n, END_ID, innov=1)
    assert g.remove_edge(START_ID, n) and not g.remove_edge(START_ID, n)
    assert not g.add_edge(n, START_ID) and not g.add_edge(END_ID, n) and g.add_edge(n, n)

if __name__ == "__main__":
    test_dfg_vs_flower(); test_remove_edge_with_innovation_zero()
