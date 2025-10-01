import pandas as pd

def prep_trace(trace_df: pd.DataFrame):    
    agg = trace_df.groupby(["minute", "serviceName"]).agg(
        req_count = ("traceID", "count"),
        lat_mean  = ("duration", "mean"),
        lat_p95   = ("duration", lambda x: x.quantile(0.95)),
        err_rate  = ("statusCode", lambda x: (x > 0).mean())
    ).reset_index()
    trace_stats = agg.pivot(index="minute", columns="serviceName")
    trace_stats.columns = [f"{svc}__trace_{feat}" for feat, svc in trace_stats.columns]

    return trace_stats

