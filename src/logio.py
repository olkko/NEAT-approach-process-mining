"""Load an event log -> list of traces (tuples of activity names); split by case."""
import random
from collections import Counter

def load_traces(path, min_activity_freq=0):
    """Return list of traces (tuple of str), one per case, ordered by timestamp.
    Activities rarer than min_activity_freq (event count) are dropped from traces."""
    import pm4py
    if path.endswith(".csv"):
        import pandas as pd
        df = pd.read_csv(path)
        df = pm4py.format_dataframe(df, case_id="case:concept:name",
                                    activity_key="concept:name", timestamp_key="time:timestamp")
        df = df.sort_values(["case:concept:name", "time:timestamp"], kind="stable")
        traces = [tuple(g["concept:name"]) for _, g in df.groupby("case:concept:name", sort=False)]
    else:  # XES: events already ordered within each trace
        log = pm4py.read_xes(path, return_legacy_log_object=True)
        traces = [tuple(e["concept:name"] for e in tr) for tr in log]
    if min_activity_freq:
        freq = Counter(a for t in traces for a in t)
        keep = {a for a, c in freq.items() if c >= min_activity_freq}
        traces = [tuple(a for a in t if a in keep) for t in traces]
        traces = [t for t in traces if t]
    return traces

def split_by_case(traces, test_frac=0.3, seed=0):
    """Case-level split (never splits a case)."""
    rng = random.Random(seed)
    idx = list(range(len(traces)))
    rng.shuffle(idx)
    n_test = int(len(idx) * test_frac)
    test = [traces[i] for i in idx[:n_test]]
    train = [traces[i] for i in idx[n_test:]]
    return train, test

def variants(traces):
    """Counter of distinct traces (use for fast replay: evaluate each variant once)."""
    return Counter(traces)
