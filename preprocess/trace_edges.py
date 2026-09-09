"""Per-run call/datastore edge tables extracted from RCAEval trace files.

Each row is one (bucket, caller, callee) pair with the statistics the *caller*
can measure from its own spans:

  * service -> service : the caller's client span (generic ``GET``/``POST``) wraps
    exactly one cross-service child, so its duration is the caller-side latency
    of that call (network + callee time), which is what a caller observes locally.
  * service -> datastore : the service's own driver span (``find ts.orders``,
    ``update ts.consign-record``, ...) measured inside the calling service.

Nothing here needs a node to read another node's spans: every row of caller `i`
is derived from spans recorded by `i`.
"""

import re
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

TRACE_COLS = [
    "traceID",
    "spanID",
    "serviceName",
    "operationName",
    "startTimeMillis",
    "duration",
    "statusCode",
    "parentSpanID",
]

# mongo/mysql driver spans: "<verb> <db>.<collection>"
DB_OP_RE = re.compile(
    r"^(find|update|insert|delete|count|aggregate|getMore|remove|save)\s"
)
DB_SUFFIXES = ("-mongo", "-mysql")

EDGE_COLUMNS = [
    "bucket",
    "caller",
    "callee",
    "kind",
    "calls",
    "lat_mean",
    "lat_p95",
    "errors",
]


def read_inject_time(case_dir: Path) -> int:
    txt = (case_dir / "inject_time.txt").read_text().strip()
    if not txt:
        raise ValueError(f"empty inject_time.txt in {case_dir}")
    return int(txt)


def datastore_of(service: str, known_nodes: set[str]) -> str | None:
    """'ts-order-service' -> 'ts-order-mongo' / 'ts-order-mysql' if the model has that node."""
    if not service.endswith("-service"):
        return None
    stem = service[: -len("-service")]
    for suf in DB_SUFFIXES:
        if stem + suf in known_nodes:
            return stem + suf
    return None


def _load_spans(trace_csv: Path) -> pd.DataFrame:
    # engine="pyarrow": the default C parser segfaults on some RE2-TT trace files
    df = pd.read_csv(trace_csv, usecols=TRACE_COLS, engine="pyarrow")
    text_columns = [
        "traceID",
        "spanID",
        "serviceName",
        "operationName",
        "parentSpanID",
    ]
    for column in text_columns:
        if df[column].map(lambda value: isinstance(value, bytes)).any():
            df[column] = df[column].map(
                lambda value: value.decode("utf-8", errors="strict")
                if isinstance(value, bytes)
                else value
            )
    df = df.dropna(subset=["spanID", "serviceName"])
    if df["spanID"].duplicated().any():
        df = df.drop_duplicates(subset="spanID", keep="first")
    return df


def build_run_edge_table(
    trace_csv: Path,
    inject_time: int,
    bucket_sec: int,
    known_nodes: set[str],
) -> pd.DataFrame:
    """Bucketed edge table for one run. `bucket` 0 starts at the injection second.

    `known_nodes` is the model's node list; it decides which datastore nodes exist.
    """
    if bucket_sec < 1:
        raise ValueError(f"bucket_sec must be >= 1, got {bucket_sec}")
    df = _load_spans(trace_csv)

    span_service = df.set_index("spanID")["serviceName"]
    span_duration = df.set_index("spanID")["duration"]
    df["caller"] = df["parentSpanID"].map(span_service)
    df["is_err"] = df["statusCode"].fillna(0).astype(float) > 0

    # ---- service -> service, timed on the caller's client span -----------------
    cross = df[df["caller"].notna() & (df["caller"] != df["serviceName"])].copy()
    n_children = cross.groupby("parentSpanID")["spanID"].transform("size")
    fanout = cross[n_children > 1]
    if len(fanout):
        ambiguous_parent_ids = set(fanout["parentSpanID"])
        warnings.warn(
            f"{trace_csv}: dropping {len(fanout)} cross-service spans whose "
            f"{len(ambiguous_parent_ids)} parent span(s) each contain multiple calls; "
            "caller-side latency cannot be assigned to one callee",
            RuntimeWarning,
        )
        cross = cross[~cross["parentSpanID"].isin(ambiguous_parent_ids)].copy()
    cross["lat"] = cross["parentSpanID"].map(span_duration)
    if cross["lat"].isna().any():
        missing = int(cross["lat"].isna().sum())
        raise ValueError(
            f"{trace_csv}: {missing} cross-service spans have an unresolved parent span"
        )
    cross["callee"] = cross["serviceName"]
    cross["kind"] = "call"
    # the client span's start is the caller's view of when the call happened
    cross["t"] = (
        cross["parentSpanID"].map(df.set_index("spanID")["startTimeMillis"]) // 1000
    )

    # ---- service -> datastore, timed on the service's own driver span ----------
    db = df[df["operationName"].str.match(DB_OP_RE, na=False)].copy()
    db["callee"] = db["serviceName"].map(lambda s: datastore_of(s, known_nodes))
    db = db[db["callee"].notna()]
    db["caller"] = db["serviceName"]
    db["lat"] = db["duration"]
    db["kind"] = "db"
    db["t"] = db["startTimeMillis"] // 1000

    edges = pd.concat(
        [
            cross[["caller", "callee", "kind", "t", "lat", "is_err"]],
            db[["caller", "callee", "kind", "t", "lat", "is_err"]],
        ],
        ignore_index=True,
    )
    if edges.empty:
        raise ValueError(f"{trace_csv}: no call or datastore edges found")

    edges["bucket"] = np.floor_divide(edges["t"] - inject_time, bucket_sec).astype(int)
    g = edges.groupby(["bucket", "caller", "callee", "kind"])
    out = g.agg(
        calls=("lat", "size"),
        lat_mean=("lat", "mean"),
        lat_p95=("lat", lambda s: float(np.percentile(s, 95))),
        errors=("is_err", "sum"),
    ).reset_index()
    return out[EDGE_COLUMNS].sort_values(
        ["bucket", "caller", "callee"], ignore_index=True
    )


def edge_table_path(
    cache_dir: Path, dataset: str, case: str, run: str, bucket_sec: int
) -> Path:
    return cache_dir / dataset / f"{case}_{run}_b{bucket_sec}.csv"


def load_or_build_edge_table(
    datapath: Path,
    cache_dir: Path,
    dataset: str,
    case: str,
    run: str,
    bucket_sec: int,
    known_nodes: set[str],
    rebuild: bool = True,
) -> pd.DataFrame:
    """Cached wrapper around build_run_edge_table."""
    path = edge_table_path(cache_dir, dataset, case, run, bucket_sec)
    if not rebuild:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required trace-edge cache is missing: {path}. "
                "Run scripts/precompute_trace_edges.py before launching experiments."
            )
        return pd.read_csv(path)
    case_dir = datapath / dataset / case / run
    table = build_run_edge_table(
        case_dir / "traces.csv", read_inject_time(case_dir), bucket_sec, known_nodes
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        table.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return table
