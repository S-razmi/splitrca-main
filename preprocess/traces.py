import pandas as pd
from preprocess.metrics import report_nan


def _quantiles(grouped, quantiles, names):
    """Vectorized replacement for per-group quantile lambdas in .agg()."""
    q = grouped.quantile(quantiles).unstack(-1)
    q.columns = names
    return q


def _smoothed_rate(successes, totals, prior=0.5, strength=2.0):
    """Laplace/Beta-smoothed rate: shrinks toward `prior` when `totals` is
    small, preventing counts like errrate from snapping between 0 and 1
    on low-volume minutes."""
    return (successes + prior * strength) / (totals + strength)


def smooth_over_time(df, span=5):
    """EWMA smoothing across the minute index to damp single-bucket noise
    caused by low per-minute sample counts. `span` is in units of rows
    (minutes at input_freq='1min')."""
    return df.ewm(span=span, adjust=False, min_periods=1).mean()


def _span_to_service_map(trace_df):
    """spanID -> serviceName, deduplicated to avoid InvalidIndexError on map()."""
    return (
        trace_df.drop_duplicates(subset="spanID", keep="first")
        .set_index("spanID")["serviceName"]
    )


def prep_trace2(trace_df: pd.DataFrame, input_freq="1min", smooth_span=5):
    trace_df["minute"] = trace_df["datetime"].dt.floor(input_freq)
    trace_df["_is_err"] = trace_df["statusCode"] > 0

    g = trace_df.groupby(["minute", "serviceName"])
    agg = g.agg(
        reqcount=("traceID", "count"),
        errcount=("_is_err", "sum"),
        latmean=("duration", "mean"),
    )
    p95 = _quantiles(g["duration"], [0.95], ["latp95"])
    agg = agg.join(p95).reset_index()
    agg["errrate"] = _smoothed_rate(agg["errcount"], agg["reqcount"])
    agg = agg.drop(columns="errcount")

    trace_stats = agg.pivot(index="minute", columns="serviceName")
    trace_stats.columns = [f"{svc}_trace-{feat}" for feat, svc in trace_stats.columns]
    trace_stats = smooth_over_time(trace_stats.fillna(0.0), span=smooth_span)

    return trace_stats


def extract_trace_edges(trace_df: pd.DataFrame, input_freq="1min"):
    """
    Build true inter-service edges from RCAEval trace file.
    Uses spanID ↔ parentSpanID matching to connect caller (client)
    and callee (server) spans, removing self-loops and duplicates.

    Returns:
        edges_df : DataFrame with columns [caller, callee, traceID, startTime, minute]
        edges_by_minute : Series mapping minute -> list of (caller, callee)
    """
    if trace_df["datetime"].dtype.tz is None:
        trace_df["datetime"] = pd.to_datetime(trace_df["datetime"], utc=True)
    else:
        trace_df["datetime"] = trace_df["datetime"].dt.tz_convert("UTC")

    # Ensure datetime format and minute column
    trace_df["minute"] = trace_df["datetime"].dt.floor(input_freq)

    # Map parentSpanID -> parent service
    trace_df = trace_df.dropna(subset=["serviceName", "spanID", "parentSpanID"]).copy()
    span_to_service = _span_to_service_map(trace_df)

    trace_df["caller"] = trace_df["parentSpanID"].map(span_to_service)

    # Keep only edges where parent exists and is different from child
    edges_df = trace_df[
        trace_df["caller"].notna() & (trace_df["caller"] != trace_df["serviceName"])
    ]

    # Rename and keep relevant columns
    edges_df = edges_df.rename(columns={"serviceName": "callee"})[
        ["caller", "callee", "traceID", "datetime", "minute"]
    ].rename(columns={"datetime": "startTime"})

    # Drop duplicates
    edges_df = edges_df.drop_duplicates(subset=["caller", "callee", "traceID"])

    # Group by minute to create Service Behavior Graph (SBG)
    edges_by_minute = (
        edges_df.groupby("minute")[["caller", "callee"]]
        .apply(lambda x: list(zip(x["caller"], x["callee"])))
        .sort_index()
    )

    return edges_df, edges_by_minute


def compute_local_trace_features(trace_df):
    g = trace_df.groupby(["minute", "serviceName"])["duration"]

    agg = g.agg(
        trace_reqcount="count",
        trace_lat_mean="mean",
        trace_lat_std="std",
    )
    q = _quantiles(g, [0.95, 0.99], ["trace_lat_p95", "trace_lat_p99"])
    agg = agg.join(q).reset_index()

    agg["trace_lat_cv"] = (
        agg["trace_lat_std"] / agg["trace_lat_mean"]
    ).fillna(0)

    return agg.drop(columns=["trace_lat_std"])


def build_edge_table(trace_df):
    span_to_service = _span_to_service_map(trace_df)

    df = trace_df.dropna(subset=["parentSpanID", "spanID"]).copy()
    df["caller"] = df["parentSpanID"].map(span_to_service)
    df["callee"] = df["serviceName"]

    edges = df[
        df["caller"].notna() &
        (df["caller"] != df["callee"])
    ]

    g = edges.groupby(["minute", "caller", "callee"])
    agg = g.agg(
        edge_reqcount=("spanID", "count"),
        edge_lat_mean=("duration", "mean"),
        edge_lat_std=("duration", "std"),
    )
    q = _quantiles(g["duration"], [0.95, 0.99], ["edge_lat_p95", "edge_lat_p99"])
    edges = agg.join(q).reset_index()

    edges["edge_lat_cv"] = (
        edges["edge_lat_std"] / edges["edge_lat_mean"]
    ).fillna(0)

    return edges.drop(columns=["edge_lat_std"])


def compute_in_edge_features(edges):
    in_edges = (
        edges
        .groupby(["minute", "callee"])
        .agg(
            trace_in_edge_reqcount=("edge_reqcount", "sum"),
            trace_in_edge_p95=("edge_lat_p95", "max"),
            trace_in_edge_cv=("edge_lat_cv", "max"),
        )
        .reset_index()
        .rename(columns={"callee": "serviceName"})
    )

    return in_edges


def compute_out_edge_features(edges):
    out_edges = (
        edges
        .groupby(["minute", "caller"])
        .agg(
            trace_out_edge_reqcount=("edge_reqcount", "sum"),
            trace_out_edge_p95=("edge_lat_p95", "max"),
            trace_out_edge_cv=("edge_lat_cv", "max"),
        )
        .reset_index()
        .rename(columns={"caller": "serviceName"})
    )

    return out_edges


def compute_cp_features(cp_spans):
    cp = (
        cp_spans
        .groupby(["minute", "serviceName"])["duration"]
        .sum()
        .reset_index(name="trace_cp_contribution")
    )

    cp["trace_cp_ratio"] = (
        cp["trace_cp_contribution"] /
        cp.groupby("minute")["trace_cp_contribution"].transform("sum")
    ).fillna(0)

    return cp


def _longest_paths(dur, parent):
    """
    Iterative (stack-based) longest-path-ending-at-each-span computation.
    Equivalent to a memoized recursive DFS but avoids Python's recursion
    limit on deep call chains and avoids redefining the closure per trace.
    """
    best_len = {}
    best_prev = {}

    for start in dur:
        if start in best_len:
            continue

        stack = [start]
        on_stack = {start}
        while stack:
            s = stack[-1]
            if s in best_len:
                stack.pop()
                on_stack.discard(s)
                continue

            p = parent.get(s)
            if p not in dur:
                best_len[s] = dur[s]
                best_prev[s] = None
                stack.pop()
                on_stack.discard(s)
            elif p in best_len:
                best_len[s] = dur[s] + best_len[p]
                best_prev[s] = p
                stack.pop()
                on_stack.discard(s)
            elif p in on_stack:
                # Without this check a parent cycle grows the stack forever.
                raise ValueError(f"span parent chain contains a cycle through span {p!r}")
            else:
                stack.append(p)
                on_stack.add(p)

    return best_len, best_prev


def mark_cp_spans(trace_df):
    trace_df = trace_df.copy()

    cp_span_ids = []

    for _, df in trace_df.groupby("traceID"):
        dur = dict(zip(df["spanID"], df["duration"]))
        parent = dict(zip(df["spanID"], df["parentSpanID"]))

        best_len, best_prev = _longest_paths(dur, parent)

        # Find CP endpoint and backtrack
        end = max(best_len, key=best_len.get)
        while end is not None:
            cp_span_ids.append(end)
            end = best_prev[end]

    # Single vectorized assignment instead of one .loc scan per trace
    trace_df["is_cp"] = trace_df["spanID"].isin(set(cp_span_ids))

    return trace_df


def prep_trace_tt_ob(trace_df, input_freq="1min", smooth_span=5):
    trace_df['minute'] = trace_df['datetime'].dt.floor(input_freq)
    trace_df = mark_cp_spans(trace_df)
    local = compute_local_trace_features(trace_df)
    edges = build_edge_table(trace_df)
    in_edge = compute_in_edge_features(edges)
    out_edge = compute_out_edge_features(edges)
    cp_spans = trace_df[trace_df["is_cp"]].copy()

    cp = compute_cp_features(cp_spans)  # if available

    features = (
        local
        .merge(in_edge, on=["minute", "serviceName"], how="left")
        .merge(out_edge, on=["minute", "serviceName"], how="left")
        .merge(cp, on=["minute", "serviceName"], how="left")
    )
    # Capture NaN stats BEFORE fillna
    nan_stats = report_nan(features, "traces (before fillna)")

    features = features.fillna(0)
    features["minute"] = pd.to_datetime(features["minute"], utc=True)
    features = features.sort_values("minute")
    features.columns = features.columns.str.replace("_", "-")
    # set index for pivot
    value_cols = [c for c in features.columns if c not in ["minute", "serviceName"]]

    wide = (
        features
        .pivot(index="minute", columns="serviceName", values=value_cols)
    )

    # flatten MultiIndex columns -> servicename_featurename
    wide.columns = [
        f"{service}_{feature}"
        for feature, service in wide.columns
    ]

    wide = smooth_over_time(wide.fillna(0.0), span=smooth_span)

    return wide, nan_stats



def prep_trace_ss(df, input_freq="1min", smooth_span=5):

    df = df.copy()

    # ensure datetime
    df["minute"] = df["datetime"].dt.floor(input_freq)

    # ------------------------------------------------
    # identify HTTP request logs
    # ------------------------------------------------
    request_pattern = r"^(GET|POST|PUT|DELETE|PATCH)\s"
    req_mask = df["message"].str.match(request_pattern, na=False)

    req_df = df.loc[req_mask].copy()

    # ------------------------------------------------
    # extract latency (ms)
    # ------------------------------------------------
    req_df["latency_ms"] = (
        req_df["message"]
        .str.extract(r"(\d+\.\d+)\s*ms", expand=False)
        .astype(float)
    )

    # ------------------------------------------------
    # groupby minute + container
    # ------------------------------------------------
    g = req_df.groupby(["minute", "container_name"])["latency_ms"]

    features = g.agg(
        trace_reqcount="count",
        trace_lat_mean="mean",
        trace_lat_std="std",
    )
    q = _quantiles(g, [0.95, 0.99], ["trace_lat_p95", "trace_lat_p99"])
    features = features.join(q)

    # coefficient of variation
    features["trace_lat_cv"] = features["trace_lat_std"] / features["trace_lat_mean"]

    features = features.drop(columns="trace_lat_std")

    # ------------------------------------------------
    # pivot → container_feature columns
    # ------------------------------------------------
    features = features.unstack("container_name")

    features.columns = [
        f"{container}_{feature}"
        for feature, container in features.columns
    ]

    # ensure index name
    features.index.name = "minute"
    nan_stats = report_nan(features, "traces (before fillna)")

    features = smooth_over_time(features.fillna(0.0), span=smooth_span)

    return features, nan_stats
