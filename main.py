import pandas as pd
from functools import reduce

from utils.data_loader import load_trace, load_logs, load_metrics
from preprocess.metrics import prep_metrics
from preprocess.traces import prep_trace, extract_trace_edges
from preprocess.logs import prep_logs


trace_df = load_trace("RE2-TT/ts-order-service_disk/1")

logs_df = load_logs("RE2-TT/ts-order-service_disk/1")
metrics_df = load_metrics("RE2-TT/ts-order-service_disk/1")


metrics_df["datetime"] = pd.to_datetime(metrics_df["time"], unit="s", utc=True)
logs_df["datetime"] = pd.to_datetime(logs_df["timestamp"], unit="ns", utc=True)
trace_df["datetime"] = pd.to_datetime(trace_df["startTimeMillis"], unit="ms", utc=True)


edges_df, edges_by_minute = extract_trace_edges(trace_df)

minute_logs = prep_logs(logs_df)
minute_metrics = prep_metrics(metrics_df)
minute_trace = prep_trace(trace_df)


# Align on minute index
dfs = [minute_metrics, minute_logs, minute_trace]
fused = reduce(lambda left, right: left.join(right, how="outer"), dfs)

# Fill missing values (e.g. logs missing some minutes)
fused = fused.fillna(0.0)
