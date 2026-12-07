"""Load an event log -> list of traces (tuples of activity names); split by case.

Both XES (.xes, .xes.gz) and CSV go through the same dataframe pipeline:
  1. if a `lifecycle:transition` column exists, keep only 'complete' events
     (BPI 2012 etc. have start/schedule/complete; without this every activity is doubled);
  2. sort events within each case by start time if given, else completion time (ties: file order);
  3. one trace per case, cases in order of first appearance.
"""
import os
import random
import warnings
from collections import Counter

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")

CASE, ACT, TS, LC = "case:concept:name", "concept:name", "time:timestamp", "lifecycle:transition"
START_TS = "_start_ts"
# Column aliases (Disco/ProM-style CSV exports) -> standard names. Events are ordered by
# start time if present, else completion time; ties keep file position.
ALIASES = {
    CASE: ["Case ID", "case_id", "CaseID", "case"],
    ACT: ["Activity", "activity", "Activity name"],
    TS: ["Complete Timestamp", "End Date", "end_timestamp", "End Timestamp", "timestamp"],
    START_TS: ["Start Timestamp", "Start Date", "start_timestamp"],
}
DATE_FORMATS = ["%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%d.%m.%y %H:%M", "%d.%m.%Y %H:%M", "%d.%m.%y %H:%M:%S", "%d.%m.%Y %H:%M:%S"]


def _parse_dates(col):
    """Parse with the first explicit format that fits every value (day-first formats like
    '9.3.10 8:05' are ambiguous for pandas' guesser); fall back to ISO/mixed parsing."""
    import pandas as pd
    s = col.astype(str)
    for fmt in DATE_FORMATS:
        out = pd.to_datetime(s, format=fmt, errors="coerce", utc=True)
        if out.notna().all():
            return out
    return pd.to_datetime(col, utc=True, errors="coerce", format="mixed")


def _standardise(df):
    for std, alts in ALIASES.items():
        if std not in df.columns:
            for a in alts:
                if a in df.columns:
                    df = df.rename(columns={a: std})
                    break
    return df


def _read_df(path):
    import pandas as pd
    import pm4py
    if path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = pm4py.read_xes(path)
    df = _standardise(df)
    missing = [c for c in (CASE, ACT) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; have {list(df.columns)[:15]}")
    return df


def load_traces(path, min_activity_freq=0, lifecycle="complete"):
    """Return list of traces (tuple of str), one per case, ordered by timestamp.
    lifecycle: keep only events with this lifecycle:transition (case-insensitive) if the
    column exists and contains that value; None disables the filter.
    Activities rarer than min_activity_freq (event count) are dropped from traces."""
    import pandas as pd
    df = _read_df(path)  # columns standardised to CASE/ACT/TS/START_TS/LC
    if lifecycle and LC in df.columns:
        lc = df[LC].astype(str).str.lower()
        if (lc == lifecycle).any():
            df = df[lc == lifecycle]
    df = df.dropna(subset=[CASE, ACT]).copy()
    df[CASE] = df[CASE].astype(str)
    df[ACT] = df[ACT].astype(str)
    df["_pos"] = range(len(df))
    # Order by start time if the log has it (reproduces the exporter's variants on
    # repairExample, where activities overlap), else by completion time; ties keep file order.
    key = START_TS if START_TS in df.columns else TS if TS in df.columns else None
    keys = [CASE]
    if key:
        c = df[key]
        df[key] = pd.to_datetime(c, utc=True) if pd.api.types.is_datetime64_any_dtype(c) else _parse_dates(c)
        keys.append(key)
    df = df.sort_values(keys + ["_pos"], kind="stable")
    first = df.groupby(CASE, sort=False)["_pos"].min().sort_values()
    groups = {c: tuple(g[ACT]) for c, g in df.groupby(CASE, sort=False)}
    traces = [groups[c] for c in first.index]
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


def describe(traces):
    """Quick log statistics (cases, variants, activities, trace length)."""
    lens = [len(t) for t in traces]
    return dict(cases=len(traces), variants=len(set(traces)),
                activities=len({a for t in traces for a in t}),
                mean_len=sum(lens) / max(1, len(lens)), max_len=max(lens, default=0))


def log_name(path):
    """Short name for result tables: file name without extension(s), spaces -> '_'."""
    base = os.path.basename(path)
    for ext in (".xes.gz", ".xes", ".csv"):
        if base.endswith(ext):
            base = base[: -len(ext)]
    return base.replace(" ", "_")
