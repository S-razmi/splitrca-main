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

WINDOW_EDGE_COLUMNS = [
    "caller",
    "callee",
    "kind",
    "pre_calls",
    "post_calls",
    "pre_latency_mean",
    "post_latency_mean",
    "pre_latency_median",
    "pre_latency_p95",
    "post_latency_median",
    "latency_ratio",
    "calls_ratio",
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


def build_window_edge_summary(
    trace_csv: Path,
    inject_time: int,
    onset_offset_sec: int,
    window_sec: int,
    known_nodes: set[str],
) -> pd.DataFrame:
    """Summarize individual calls in exact windows around an RCA onset.

    The two equal-duration half-open windows are ``[onset-window, onset)`` and
    ``[onset, onset+window)`` in seconds relative to fault injection.  No time
    buckets or statistical tests are used. The output records the pre-window
    latency P95 plus direct post/pre ratios of median latency and call count.
    """
    return build_window_edge_summaries(
        trace_csv=trace_csv,
        inject_time=inject_time,
        onset_offsets_sec=[onset_offset_sec],
        window_sec=window_sec,
        known_nodes=known_nodes,
    )[onset_offset_sec]


def build_window_edge_summaries(
    trace_csv: Path,
    inject_time: int,
    onset_offsets_sec: list[int],
    window_sec: int,
    known_nodes: set[str],
) -> dict[int, pd.DataFrame]:
    """Build several exact-window summaries while reading a trace file once."""
    if window_sec < 1:
        raise ValueError(f"window_sec must be >= 1, got {window_sec}")
    if not onset_offsets_sec:
        raise ValueError("onset_offsets_sec must contain at least one onset")
    if len(onset_offsets_sec) != len(set(onset_offsets_sec)):
        raise ValueError("onset_offsets_sec contains duplicates")
    df = _load_spans(trace_csv)

    span_service = df.set_index("spanID")["serviceName"]
    span_duration = df.set_index("spanID")["duration"]
    span_start = df.set_index("spanID")["startTimeMillis"]
    df["caller"] = df["parentSpanID"].map(span_service)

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
    cross["t"] = cross["parentSpanID"].map(span_start) // 1000 - inject_time
    if cross[["lat", "t"]].isna().any().any():
        missing = int(cross[["lat", "t"]].isna().any(axis=1).sum())
        raise ValueError(
            f"{trace_csv}: {missing} cross-service spans have an unresolved parent span"
        )
    cross["callee"] = cross["serviceName"]
    cross["kind"] = "call"

    db = df[df["operationName"].str.match(DB_OP_RE, na=False)].copy()
    db["callee"] = db["serviceName"].map(lambda s: datastore_of(s, known_nodes))
    db = db[db["callee"].notna()]
    db["caller"] = db["serviceName"]
    db["lat"] = db["duration"]
    db["kind"] = "db"
    db["t"] = db["startTimeMillis"] // 1000 - inject_time

    edges = pd.concat(
        [
            cross[["caller", "callee", "kind", "t", "lat"]],
            db[["caller", "callee", "kind", "t", "lat"]],
        ],
        ignore_index=True,
    )
    edges = edges[
        edges["caller"].isin(known_nodes) & edges["callee"].isin(known_nodes)
    ]
    summaries = {}
    for onset_offset_sec in onset_offsets_sec:
        start = onset_offset_sec - window_sec
        stop = onset_offset_sec + window_sec
        window_edges = edges[(edges["t"] >= start) & (edges["t"] < stop)].copy()
        if window_edges.empty:
            raise ValueError(
                f"{trace_csv}: no known call edges in relative-time window [{start}, {stop})"
            )
        window_edges["period"] = np.where(
            window_edges["t"] < onset_offset_sec, "pre", "post"
        )

        rows = []
        for (caller, callee, kind), group in window_edges.groupby(
            ["caller", "callee", "kind"], sort=True
        ):
            pre = group.loc[group["period"] == "pre", "lat"].to_numpy(dtype=float)
            post = group.loc[group["period"] == "post", "lat"].to_numpy(dtype=float)
            pre_calls = int(pre.size)
            post_calls = int(post.size)
            pre_p95 = float(np.quantile(pre, 0.95)) if pre_calls else float("nan")
            if pre_calls and post_calls:
                pre_mean = float(pre.mean())
                post_mean = float(post.mean())
                pre_median = float(np.median(pre))
                post_median = float(np.median(post))
                if pre_median <= 0.0 or post_median <= 0.0:
                    raise ValueError(
                        f"{trace_csv}: non-positive median latency for {caller}->{callee}"
                    )
                latency_ratio = float(post_median / pre_median)
            else:
                pre_mean = float(pre.mean()) if pre_calls else float("nan")
                post_mean = float(post.mean()) if post_calls else float("nan")
                pre_median = float(np.median(pre)) if pre_calls else float("nan")
                post_median = float(np.median(post)) if post_calls else float("nan")
                latency_ratio = float("nan")

            calls_ratio = (
                float(post_calls / pre_calls) if pre_calls else float("inf")
            )
            rows.append(
                {
                    "caller": caller,
                    "callee": callee,
                    "kind": kind,
                    "pre_calls": pre_calls,
                    "post_calls": post_calls,
                    "pre_latency_mean": pre_mean,
                    "post_latency_mean": post_mean,
                    "pre_latency_median": pre_median,
                    "pre_latency_p95": pre_p95,
                    "post_latency_median": post_median,
                    "latency_ratio": latency_ratio,
                    "calls_ratio": calls_ratio,
                }
            )
        summaries[onset_offset_sec] = pd.DataFrame(rows)[WINDOW_EDGE_COLUMNS]
    return summaries


def edge_table_path(
    cache_dir: Path, dataset: str, case: str, run: str, bucket_sec: int
) -> Path:
    return cache_dir / dataset / f"{case}_{run}_b{bucket_sec}.csv"


def window_edge_summary_path(
    cache_dir: Path,
    dataset: str,
    case: str,
    run: str,
    onset_offset_sec: int,
    window_sec: int,
) -> Path:
    return (
        cache_dir
        / dataset
        / "exact_windows"
        / f"{case}_{run}_onset{onset_offset_sec:+d}_w{window_sec}.csv"
    )


def load_or_build_window_edge_summary(
    datapath: Path,
    cache_dir: Path,
    dataset: str,
    case: str,
    run: str,
    onset_offset_sec: int,
    window_sec: int,
    known_nodes: set[str],
    build_if_missing: bool,
) -> pd.DataFrame:
    """Load one exact-window edge summary, optionally building a missing cache."""
    path = window_edge_summary_path(
        cache_dir, dataset, case, run, onset_offset_sec, window_sec
    )
    if path.is_file():
        return pd.read_csv(path)
    if not build_if_missing:
        raise FileNotFoundError(
            f"Required exact-window edge cache is missing: {path}"
        )
    case_dir = datapath / dataset / case / run
    table = build_window_edge_summary(
        trace_csv=case_dir / "traces.csv",
        inject_time=read_inject_time(case_dir),
        onset_offset_sec=onset_offset_sec,
        window_sec=window_sec,
        known_nodes=known_nodes,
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
