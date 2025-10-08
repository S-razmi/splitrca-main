import pandas as pd
from pathlib import Path

from configs import DATA_PATH


def load_trace(dataset_name: str, file_name: str = "traces.csv"):
    dataset_path = DATA_PATH / Path(dataset_name) / Path(file_name)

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

    return pd.read_csv(dataset_path, dtype=dtypes)


def load_metrics(dataset_name: str, file_name: str = "metrics.csv"):
    dataset_path = DATA_PATH / Path(dataset_name) / Path(file_name)

    return pd.read_csv(dataset_path)


def load_logs(dataset_name: str, file_name: str = "logs.csv"):
    dataset_path = DATA_PATH / Path(dataset_name) / Path(file_name)

    return pd.read_csv(dataset_path)
