import pandas as pd
from tqdm import tqdm


def prep_trace(trace_df: pd.DataFrame):
    trace_df["minute"] = trace_df["datetime"].dt.floor("min")

    agg = (
        trace_df.groupby(["minute", "serviceName"])
        .agg(
            req_count=("traceID", "count"),
            lat_mean=("duration", "mean"),
            lat_p95=("duration", lambda x: x.quantile(0.95)),
            err_rate=("statusCode", lambda x: (x > 0).mean()),
        )
        .reset_index()
    )
    trace_stats = agg.pivot(index="minute", columns="serviceName")
    trace_stats.columns = [f"{svc}__trace_{feat}" for feat, svc in trace_stats.columns]

    return trace_stats


def extract_trace_edges(trace_df: pd.DataFrame):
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
    trace_df["minute"] = trace_df["datetime"].dt.floor("min")

    # Keep only valid spans

    # Map parentSpanID -> parent service
    trace_df = trace_df.dropna(subset=["serviceName", "spanID", "parentSpanID"]).copy()
    trace_df["caller"] = trace_df["parentSpanID"].map(
        trace_df.set_index("spanID")["serviceName"]
    )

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
