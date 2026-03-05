import pandas as pd
from preprocess.metrics import _nan_report

def prep_trace2(trace_df: pd.DataFrame, input_freq="1min"):
    trace_df["minute"] = trace_df["datetime"].dt.floor(input_freq)

    agg = (
        trace_df.groupby(["minute", "serviceName"])
        .agg(
            reqcount=("traceID", "count"),
            latmean=("duration", "mean"),
            latp95=("duration", lambda x: x.quantile(0.95)),
            errrate=("statusCode", lambda x: (x > 0).mean()),
        )
        .reset_index()
    )
    trace_stats = agg.pivot(index="minute", columns="serviceName")
    trace_stats.columns = [f"{svc}_trace-{feat}" for feat, svc in trace_stats.columns]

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

    # Keep only valid spans

    # Map parentSpanID -> parent service
    trace_df = trace_df.dropna(subset=["serviceName", "spanID", "parentSpanID"]).copy()
    
    # Ensure spanID index is unique before mapping to avoid InvalidIndexError
    span_to_service = trace_df.set_index("spanID")["serviceName"]
    span_to_service = span_to_service[~span_to_service.index.duplicated(keep="first")]
    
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
    agg = (
        trace_df
        .groupby(["minute", "serviceName"])["duration"]
        .agg(
            trace_reqcount="count",
            trace_lat_mean="mean",
            trace_lat_p95=lambda x: x.quantile(0.95),
            trace_lat_p99=lambda x: x.quantile(0.99),
            trace_lat_std="std",
        )
        .reset_index()
    )

    agg["trace_lat_cv"] = (
        agg["trace_lat_std"] / agg["trace_lat_mean"]
    ).fillna(0)

    return agg.drop(columns=["trace_lat_std"])
def build_edge_table(trace_df):
    span_to_service = (
        trace_df
        .set_index("spanID")["serviceName"]
        .to_dict()
    )

    df = trace_df.dropna(subset=["parentSpanID", "spanID"]).copy()
    df["caller"] = df["parentSpanID"].map(span_to_service)
    df["callee"] = df["serviceName"]

    edges = df[
        df["caller"].notna() &
        (df["caller"] != df["callee"])
    ]

    edges = (
        edges
        .groupby(["minute", "caller", "callee"])
        .agg(
            edge_reqcount=("spanID", "count"),
            edge_lat_mean=("duration", "mean"),
            edge_lat_p95=("duration", lambda x: x.quantile(0.95)),
            edge_lat_p99=("duration", lambda x: x.quantile(0.99)),
            edge_lat_std=("duration", "std"),
        )
        .reset_index()
    )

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

def mark_cp_spans(trace_df):
    trace_df = trace_df.copy()
    trace_df["is_cp"] = False

    for trace_id, df in trace_df.groupby("traceID"):
        dur = dict(zip(df["spanID"], df["duration"]))
        parent = dict(zip(df["spanID"], df["parentSpanID"]))

        best_len = {}
        best_prev = {}

        def longest_to(s):
            if s in best_len:
                return best_len[s]

            p = parent.get(s)
            if p not in dur:   # orphan or outside trace
                best_len[s] = dur[s]
                best_prev[s] = None
            else:
                best_len[s] = dur[s] + longest_to(p)
                best_prev[s] = p

            return best_len[s]

        # Compute longest path ending at every span
        for s in dur:
            longest_to(s)

        # Find CP endpoint
        end = max(best_len, key=best_len.get)

        # Backtrack CP
        cp = []
        while end is not None:
            cp.append(end)
            end = best_prev[end]

        trace_df.loc[
            (trace_df["traceID"] == trace_id) &
            (trace_df["spanID"].isin(cp)),
            "is_cp"
        ] = True

    return trace_df

def prep_trace_tt_ob(trace_df, input_freq="1min"):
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
    nan_stats = _nan_report(features, "traces (before fillna)")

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

    return wide.fillna(0.0), nan_stats



def prep_trace_ss(df, input_freq="1min"):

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
    grouped = req_df.groupby(["minute", "container_name"])

    features = grouped["latency_ms"].agg(
        trace_reqcount="count",
        trace_lat_mean="mean",
        trace_lat_std="std",
        trace_lat_p95=lambda x: x.quantile(0.95),
        trace_lat_p99=lambda x: x.quantile(0.99),
    )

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
    nan_stats = _nan_report(features, "traces (before fillna)")

    return features, nan_stats