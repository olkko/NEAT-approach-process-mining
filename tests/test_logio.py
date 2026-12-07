"""Loader regression test: lifecycle filtering + timestamp ordering, XES and CSV."""
import os
import tempfile
import warnings
from datetime import datetime, timedelta

import pandas as pd

from src.logio import load_traces, split_by_case

TRUE = {"c1": ("A", "B", "C"), "c2": ("A", "C", "B", "B")}


def _frame():
    rows, t0 = [], datetime(2020, 1, 1)
    for k, (case, tr) in enumerate(TRUE.items()):
        for j, a in enumerate(tr):
            for lc, dm in (("start", 0), ("complete", 30)):
                rows.append({"case:concept:name": case, "concept:name": a, "lifecycle:transition": lc,
                             "time:timestamp": t0 + timedelta(days=k, hours=j, minutes=dm)})
    return pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)  # events stored out of order


def test_lifecycle_and_order():
    import pm4py
    df = _frame()
    with tempfile.TemporaryDirectory() as d:
        csv, xes = os.path.join(d, "l.csv"), os.path.join(d, "l.xes")
        df.to_csv(csv, index=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm4py.write_xes(df, xes)
        for p in (csv, xes):
            got = sorted(load_traces(p))
            assert got == sorted(TRUE.values()), (p, got)
        assert sorted(load_traces(csv, lifecycle=None))[0][:2] == ("A", "A")  # filter can be disabled


def test_disco_style_csv():
    """'Case ID'/'Activity' columns, CR line endings, day-first dates, start-time ordering.
    Row order in the file is scrambled; 'X' starts before 'Y' but completes after it."""
    text = ("Case ID,Activity,Start Date,End Date\r"
            "k1,Y,9.3.10 8:10,9.3.10 8:20\r"
            "k1,X,9.3.10 8:05,9.3.10 8:30\r"
            "k2,B,1.4.10 9:00,1.4.10 9:01\r"
            "k1,Z,10.3.10 7:00,10.3.10 7:01\r"   # next day: day-first parsing matters
            "k2,A,12.3.10 9:00,12.3.10 9:01\r")  # 12 March, before 1 April
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "disco.csv")
        with open(p, "w", newline="") as f:
            f.write(text)
        assert load_traces(p) == [("X", "Y", "Z"), ("A", "B")]


def test_split_is_case_level_and_seeded():
    traces = [(str(i),) for i in range(100)]
    a = split_by_case(traces, 0.3, seed=1)
    assert a == split_by_case(traces, 0.3, seed=1)
    assert len(a[1]) == 30 and set(a[0]).isdisjoint(a[1]) and len(a[0]) + len(a[1]) == 100


if __name__ == "__main__":
    test_lifecycle_and_order(); test_split_is_case_level_and_seeded(); print("ok")
