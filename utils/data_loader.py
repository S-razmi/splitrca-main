import pandas as pd
from pathlib import Path
from typing import Optional

def load_trace(dataset_name: str,file_name:str="traces.csv"):
    data_path = Path(dataset_name) / Path(file_name)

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

    return pd.read_csv(data_path, dtype=dtypes)




def load_metrics(dataset_name: str,file_name:str="metrics.csv"):
    data_path = Path(dataset_name) / Path(file_name)

    return pd.read_csv(data_path)

def load_logs(dataset_name: str,file_name:str="logs.csv"):
    data_path = Path(dataset_name) / Path(file_name)

    return pd.read_csv(data_path)
