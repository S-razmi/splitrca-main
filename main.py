import pandas as pd
from functools import reduce

from utils.data_loader import load_trace,load_logs,load_metrics
from preprocess.metrics import prep_metrics
from preprocess.traces import prep_trace
from preprocess.logs import prep_logs




trace_df = load_trace("RE2-TT/ts-order-service_disk/1") 

logs_df = load_logs("RE2-TT/ts-order-service_disk/1") 
metrics_df = load_metrics("RE2-TT/ts-order-service_disk/1") 





trace_df["minute"] = pd.to_datetime(trace_df["startTime"],unit='us').dt.floor("min")
metrics_df["datetime"] = pd.to_datetime(metrics_df['time'],unit='s')
metrics_df.set_index("datetime",inplace=True)
logs_df["minute"] = pd.to_datetime(logs_df["timestamp"]).dt.floor("min")



# Convert timestamps
trace_df["start_ts"] = pd.to_datetime(trace_df["startTime"], unit="us", utc=True)
trace_df["minute"] = trace_df["start_ts"].dt.floor("min")



minute_logs = prep_logs(logs_df)

minute_metrics = prep_metrics(metrics_df)
minute_trace = prep_trace(trace_df)




# Align on minute index
dfs = [minute_metrics, minute_logs, minute_trace]
fused = reduce(lambda left, right: left.join(right, how="outer"), dfs)

# Fill missing values (e.g. logs missing some minutes)
fused = fused.fillna(0.0)



# logs_df: MultiIndex (minute, service) × tpl_id
logs_flat = logs_df.copy()
logs_flat.columns = [f"{tpl}" for tpl in logs_flat.columns]  # template IDs
logs_flat = logs_flat.reset_index()  # bring minute + service into columns

# Pivot so we get service__tpl_id columns
logs_flat = logs_flat.pivot_table(
    index="minute",
    columns="container_name",
    values=logs_flat.columns[2:],  # all tpl_id columns
    aggfunc="first"  # counts are already per (minute, service)
)

# Flatten MultiIndex columns
logs_flat.columns = [f"{svc}__tpl{tpl}" for tpl, svc in logs_flat.columns]


from functools import reduce
def ensure_utc(df):
    if isinstance(df.index, pd.DatetimeIndex):
        # if tz-naive → localize to UTC
        if df.index.tz is None:
            df = df.tz_localize("UTC")
        # if tz-aware but not UTC → convert
        else:
            df = df.tz_convert("UTC")
    return df

minute_metrics = ensure_utc(minute_metrics)
minute_trace   = ensure_utc(minute_trace)

dfs = [minute_metrics, logs_flat, minute_trace]
fused = reduce(lambda left, right: left.join(right, how="outer"), dfs)
fused = fused.fillna(0.0)
