import pandas as pd


def prep_metrics(metrics_df: pd.DataFrame):
    metrics_1min = metrics_df.set_index("datetime").resample("1min").nearest()
    metrics_1min.drop(["time"], axis=1, inplace=True)

    metrics_1min = metrics_1min.interpolate(method="nearest", limit_direction="both")
    return metrics_1min
