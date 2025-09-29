import pandas as pd
from utils.data_loader import load_trace,load_logs,load_metrics
from preprocess.logs import feature_extractor
trace_df = load_trace("RE2-TT/ts-order-service_disk/1") 

logs_df = load_logs("RE2-TT/ts-order-service_disk/1") 
metrics_df = load_metrics("RE2-TT/ts-order-service_disk/1") 


logs_df["minute"] = pd.to_datetime(logs_df["timestamp"]).dt.floor("T")


feature_extractor(logs_df)