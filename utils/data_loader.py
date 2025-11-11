import pandas as pd
from pathlib import Path

from configs import DATA_DIR
from utils.misc import convert_timestamp_column


def load_trace(dataset_name: str, file_name: str = "traces.csv"):
    dataset_path = DATA_DIR / Path(dataset_name) / Path(file_name)
    dtypes = {
        "traceID": "string",
        "spanID": "string",
        "serviceName": "string",
        "methodName": "string",
        "operationName": "string",
        "startTimeMillis": "Int64",
        "startTime": "Int64",
        "duration": "Int64",
        "statusCode": "Float64",
        "parentSpanID": "string",
    }
    trace_df = pd.read_csv(dataset_path, dtype=dtypes)
    trace_df = convert_timestamp_column(trace_df, column="startTimeMillis")
    return trace_df


def load_metrics(dataset_name: str, file_name: str = "metrics.csv"):
    dataset_path = DATA_DIR / Path(dataset_name) / Path(file_name)
    metrics_df = pd.read_csv(dataset_path)
    metrics_df = convert_timestamp_column(metrics_df, column="time")
    return metrics_df


def load_logs(dataset_name: str, system_id: str, file_name: str = "logs.csv"):
    dataset_path = DATA_DIR / Path(dataset_name) / Path(file_name)
    logs_df = pd.read_csv(dataset_path)
    logs_df = convert_timestamp_column(logs_df, column="timestamp")
    return logs_df
