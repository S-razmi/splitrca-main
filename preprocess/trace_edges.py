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
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pa_parquet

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
# Raw trace service names that differ from the model node name (RE2-OB traces call the frontend 'frontendservice').
TRACE_SERVICE_ALIASES = {"frontendservice": "frontend"}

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
    "post_latency_p95",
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
    """Read raw spans without Arrow threads or Arrow-to-pandas block wrapping.

    RE2-TT trace files are large enough that pandas' PyArrow adapter can fail in
    ``Table.to_pandas`` when many sensitivity jobs parse traces concurrently.
    Reading bounded record batches and materialising their Python columns avoids
    that conversion path.  This is a direct raw-file read; it does not create or
    consume a cache.
    """
    if not trace_csv.is_file():
        raise FileNotFoundError(f"trace CSV not found: {trace_csv}")

    column_types = {
        "traceID": pa.string(),
        "spanID": pa.string(),
        "serviceName": pa.string(),
        "operationName": pa.string(),
        "startTimeMillis": pa.int64(),
        "duration": pa.float64(),
        "statusCode": pa.float64(),
        "parentSpanID": pa.string(),
    }
    try:
        reader = pa_csv.open_csv(
            trace_csv,
            read_options=pa_csv.ReadOptions(use_threads=False, block_size=16 << 20),
            convert_options=pa_csv.ConvertOptions(
                include_columns=TRACE_COLS,
                column_types=column_types,
            ),
        )
        batches = [pd.DataFrame(batch.to_pydict()) for batch in reader]
    except pa.ArrowInvalid as exc:
        # A malformed row usually means a truncated or partially copied file.
        raise ValueError(f"{trace_csv}: {exc}") from exc
    if not batches:
        raise ValueError(f"{trace_csv}: trace CSV contains no data rows")
    df = pd.concat(batches, ignore_index=True)
    df = df.dropna(subset=["spanID", "serviceName"])
    df["serviceName"] = df["serviceName"].replace(TRACE_SERVICE_ALIASES)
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
    cross["err"] = cross["parentSpanID"].map(span_err)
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
    latency mean and P95 for both windows, plus direct post/pre ratios of
    median latency and call count.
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
    return _summarize_edge_windows(
        extract_call_edges(trace_csv, inject_time, known_nodes),
        source_label=str(trace_csv),
        onset_offsets_sec=onset_offsets_sec,
        window_sec=window_sec,
    )


def extract_call_edges(
    trace_csv: Path, inject_time: int, known_nodes: set[str]
) -> pd.DataFrame:
    """One row per call between known nodes: ``t`` (seconds relative to injection),
    caller, callee, kind, caller-side ``lat`` and ``err`` — the trace_edges.parquet schema.
    err is 1 when the caller-side span has statusCode > 0, 0 when it is 0, NaN when not recorded."""
    df = _load_spans(trace_csv)
    df["err"] = (df["statusCode"] > 0).astype(float).where(df["statusCode"].notna())

    span_service = df.set_index("spanID")["serviceName"]
    span_err = df.set_index("spanID")["err"]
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
    cross["err"] = cross["parentSpanID"].map(span_err)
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
            cross[["caller", "callee", "kind", "t", "lat", "err"]],
            db[["caller", "callee", "kind", "t", "lat", "err"]],
        ],
        ignore_index=True,
    )
    edges = edges[edges["caller"].isin(known_nodes) & edges["callee"].isin(known_nodes)]
    return edges[["t", "caller", "callee", "kind", "lat", "err"]].sort_values(
        ["t", "caller", "callee"], ignore_index=True
    )


def build_window_edge_summaries_from_parquet(
    edge_parquet: Path,
    onset_offsets_sec: list[int],
    window_sec: int,
    known_nodes: set[str],
) -> dict[int, pd.DataFrame]:
    """Summarize a precomputed per-call edge artifact.

    The parquet table must use seconds relative to injection in ``t`` and
    contain ``caller``, ``callee``, ``kind``, and ``lat`` columns.
    """
    edge_parquet = Path(edge_parquet)
    if not edge_parquet.is_file():
        raise FileNotFoundError(f"trace edge parquet not found: {edge_parquet}")
    if window_sec < 1:
        raise ValueError(f"window_sec must be >= 1, got {window_sec}")
    if not onset_offsets_sec:
        raise ValueError("onset_offsets_sec must contain at least one onset")
    if len(onset_offsets_sec) != len(set(onset_offsets_sec)):
        raise ValueError("onset_offsets_sec contains duplicates")
    columns = ["t", "caller", "callee", "kind", "lat"]
    required = set(columns)
    try:
        parquet = pa_parquet.ParquetFile(edge_parquet)
    except (OSError, pa.ArrowException) as exc:
        raise ValueError(f"{edge_parquet}: cannot open trace edge parquet: {exc}") from exc
    missing = required - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(
            f"{edge_parquet}: edge table is missing columns {sorted(missing)}"
        )
    try:
        batches = [
            pd.DataFrame(batch.to_pydict())
            for batch in parquet.iter_batches(
                batch_size=64 << 10,
                columns=columns,
                use_threads=False,
            )
        ]
    except (OSError, pa.ArrowException) as exc:
        raise ValueError(f"{edge_parquet}: cannot read trace edge parquet: {exc}") from exc
    if not batches:
        raise ValueError(f"{edge_parquet}: trace edge parquet contains no rows")
    edges = pd.concat(batches, ignore_index=True)
    edges = edges[edges["caller"].isin(known_nodes) & edges["callee"].isin(known_nodes)]
    return _summarize_edge_windows(
        edges,
        source_label=str(edge_parquet),
        onset_offsets_sec=onset_offsets_sec,
        window_sec=window_sec,
    )


def _summarize_edge_windows(
    edges: pd.DataFrame,
    source_label: str,
    onset_offsets_sec: list[int],
    window_sec: int,
) -> dict[int, pd.DataFrame]:
    summaries = {}
    empty_windows = []
    for onset_offset_sec in onset_offsets_sec:
        start = onset_offset_sec - window_sec
        stop = onset_offset_sec + window_sec
        window_edges = edges[(edges["t"] >= start) & (edges["t"] < stop)].copy()
        if window_edges.empty:
            # No traffic in this window (e.g. tracing stopped during the fault):
            # an empty edge table. Callers decide what an empty graph means.
            empty_windows.append((start, stop))
            summaries[onset_offset_sec] = pd.DataFrame(columns=WINDOW_EDGE_COLUMNS)
            continue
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
            post_p95 = float(np.quantile(post, 0.95)) if post_calls else float("nan")
            if pre_calls and post_calls:
                pre_mean = float(pre.mean())
                post_mean = float(post.mean())
                pre_median = float(np.median(pre))
                post_median = float(np.median(post))
                if pre_median <= 0.0 or post_median <= 0.0:
                    # raise ValueError(
                    #     f"{source_label}: non-positive median latency for {caller}->{callee}"
                    # )
                    latency_ratio = 1
                else:
                    latency_ratio = float(post_median / pre_median)
            else:
                pre_mean = float(pre.mean()) if pre_calls else float("nan")
                post_mean = float(post.mean()) if post_calls else float("nan")
                pre_median = float(np.median(pre)) if pre_calls else float("nan")
                post_median = float(np.median(post)) if post_calls else float("nan")
                latency_ratio = float("nan")

            calls_ratio = float(post_calls / pre_calls) if pre_calls else float("inf")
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
                    "post_latency_p95": post_p95,
                    "latency_ratio": latency_ratio,
                    "calls_ratio": calls_ratio,
                }
            )
        summaries[onset_offset_sec] = pd.DataFrame(rows)[WINDOW_EDGE_COLUMNS]
    if len(empty_windows) == len(onset_offsets_sec):
        # Every requested window empty points to misaligned times or units.
        raise ValueError(
            f"{source_label}: no known call edges in any requested relative-time "
            f"window {empty_windows}"
        )
    return summaries
