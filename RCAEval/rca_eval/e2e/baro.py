import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from functools import partial
from sklearn.preprocessing import RobustScaler, StandardScaler

from rca_eval.io.time_series import (
    convert_mem_mb,
    drop_constant,
    drop_extra,
    drop_near_constant,
    drop_time,
    preprocess,
    select_useful_cols,
)


def _find_cps(maxes):
    """Find change point indices from the BOCPD maxes array.

    Returns a list of (index, magnitude) tuples where the run-length
    distribution makes a sudden jump (indicating a changepoint).
    """
    cps = []
    for i in range(1, len(maxes)):
        if abs(maxes[i] - maxes[i - 1]) > 1:
            cps.append((i, abs(maxes[i] - maxes[i - 1])))
    return cps


def bocpd(data):
    """Perform Multivariate Bayesian Online Change Point Detection (BOCPD).

    Automatically detects the anomaly start index from the time series
    without needing a known inject_time.

    Parameters:
        data -- pandas DataFrame containing microservice metrics
                (must include a 'time' column)

    Returns:
        anomalies -- list of row indices where changepoints were detected.
                     Empty list if no changepoints found.
    """
    from rca_eval.e2e._bocpd import (
        MultivariateT,
        constant_hazard,
        online_changepoint_detection,
    )

    data = data.copy()

    # Prefer latency and error metrics; fall back to all non-time columns
    selected_cols = [
        c
        for c in data.columns
        if c != "time"
        and "queue-master" not in c
        and "rabbitmq_" not in c
        and ("latency" in c or "latency-50" in c or "_error" in c)
    ]

    if selected_cols:
        data = data[selected_cols]
    else:
        warnings.warn(
            "bocpd: no latency/error columns found. Running on all non-time columns."
        )
        non_time_cols = [c for c in data.columns if c != "time"]
        if not non_time_cols:
            warnings.warn("bocpd: no usable columns. Returning empty anomaly list.")
            return []
        data = data[non_time_cols]

    # Preprocessing: drop constant columns, forward-fill NaNs
    data = drop_constant(data)
    data = data.ffill()
    data = data.fillna(0)

    # Min-max normalisation column-wise (handle constant series gracefully)
    for c in data.columns:
        col_min = data[c].min()
        col_max = data[c].max()
        col_range = col_max - col_min
        if col_range == 0 or np.isnan(col_range):
            data[c] = 0.0
        else:
            data[c] = (data[c] - col_min) / col_range

    data = data.ffill().fillna(0)

    if data.empty or data.shape[0] == 0:
        warnings.warn(
            "bocpd: no data after preprocessing. Returning empty anomaly list."
        )
        return []

    arr = data.to_numpy()

    _, maxes = online_changepoint_detection(
        arr,
        partial(constant_hazard, 250),
        MultivariateT(dims=arr.shape[1]),
    )

    cps = _find_cps(maxes)
    return [p[0] for p in cps]


def baro(
    data,
    inject_time=None,
    dataset=None,
    num_loop=None,
    sli=None,
    anomalies=None,
    **kwargs,
):
    # Auto-detect anomaly start via BOCPD when neither inject_time nor
    # anomalies is provided (mirrors original BARO behaviour).
    # if anomalies is None and inject_time is None:
    detected = bocpd(data)
    bocpd_detected = bool(detected)
    if detected:
        anomalies = detected
    else:
        warnings.warn(
            "baro: BOCPD found no changepoints and inject_time is unknown. "
            "Falling back to treating the last half of the data as anomalous."
        )
        anomalies = [len(data) // 2]

    # Capture the detected anomaly time (Unix seconds) for reporting
    ad_detected_time = None
    if "time" in data.columns and anomalies:
        idx = min(anomalies[0], len(data) - 1)
        ad_detected_time = float(data["time"].iloc[idx])

    normal_df = data.head(anomalies[0])
    anomal_df = data.tail(len(data) - anomalies[0])

    normal_df = preprocess(
        data=normal_df,
        dataset=dataset,
        dk_select_useful=kwargs.get("dk_select_useful", False),
    )

    anomal_df = preprocess(
        data=anomal_df,
        dataset=dataset,
        dk_select_useful=kwargs.get("dk_select_useful", False),
    )

    # intersect
    intersects = [x for x in normal_df.columns if x in anomal_df.columns]
    normal_df = normal_df[intersects]
    anomal_df = anomal_df[intersects]

    ranks = []

    for col in normal_df.columns:
        a = normal_df[col].to_numpy()
        b = anomal_df[col].to_numpy()

        scaler = RobustScaler().fit(a.reshape(-1, 1))
        zscores = scaler.transform(b.reshape(-1, 1))[:, 0]
        score = max(zscores)
        ranks.append((col, score))

    ranks = sorted(ranks, key=lambda x: x[1], reverse=True)
    ranks = [x[0] for x in ranks]

    return {
        "node_names": normal_df.columns.to_list(),
        "ranks": ranks,
        "ad_detected": bocpd_detected,
        "ad_detected_time": ad_detected_time,
    }


# Datasets that carry trace modalities (tracets_err, tracets_lat).
_MM_TRACE_DATASETS = frozenset({"mm-ob", "mm-tt", "re2-ob", "re2-tt"})


def mmnsigma(
    data,
    inject_time=None,
    dataset=None,
    num_loop=None,
    sli=None,
    anomalies=None,
    **kwargs,
):
    scaler_function = kwargs.get("scaler_function", StandardScaler)

    metric = data["metric"]
    logs = data["logs"]
    logts = data["logts"]
    traces = data["traces"]
    traces_err = data["tracets_err"]
    traces_lat = data["tracets_lat"]
    cluster_info = data["cluster_info"]

    # ==== PREPARE DATA ====
    # the metric is currently sampled for 1 seconds, resample for 15s by just take 1 point every 15 points
    metric = metric.iloc[::15, :]

    # == metric ==
    normal_metric = metric[metric["time"] < inject_time]
    anomal_metric = metric[metric["time"] >= inject_time]
    normal_metric = preprocess(
        data=normal_metric,
        dataset=dataset,
        dk_select_useful=kwargs.get("dk_select_useful", False),
    )
    anomal_metric = preprocess(
        data=anomal_metric,
        dataset=dataset,
        dk_select_useful=kwargs.get("dk_select_useful", False),
    )
    intersect = [x for x in normal_metric.columns if x in anomal_metric.columns]
    normal_metric = normal_metric[intersect]
    anomal_metric = anomal_metric[intersect]

    # == logts ==
    logts = drop_constant(logts)
    normal_logts = logts[logts["time"] < inject_time].drop(columns=["time"])
    anomal_logts = logts[logts["time"] >= inject_time].drop(columns=["time"])

    # == traces_err ==
    if dataset in _MM_TRACE_DATASETS:
        traces_err = traces_err.fillna(method="ffill")
        traces_err = traces_err.fillna(0)
        traces_err = drop_constant(traces_err)

        normal_traces_err = traces_err[traces_err["time"] < inject_time].drop(
            columns=["time"]
        )
        anomal_traces_err = traces_err[traces_err["time"] >= inject_time].drop(
            columns=["time"]
        )

    # == traces_lat ==
    if dataset in _MM_TRACE_DATASETS:
        traces_lat = traces_lat.fillna(method="ffill")
        traces_lat = traces_lat.fillna(0)
        traces_lat = drop_constant(traces_lat)
        normal_traces_lat = traces_lat[traces_lat["time"] < inject_time].drop(
            columns=["time"]
        )
        anomal_traces_lat = traces_lat[traces_lat["time"] >= inject_time].drop(
            columns=["time"]
        )

    # ==== PROCESS ====
    ranks = []

    # == metric ==
    for col in normal_metric.columns:
        if col == "time":
            continue
        a = normal_metric[col].to_numpy()
        b = anomal_metric[col].to_numpy()

        scaler = scaler_function().fit(a.reshape(-1, 1))
        zscores = scaler.transform(b.reshape(-1, 1))[:, 0]
        score = max(zscores)
        ranks.append((col, score))

    # == logs ==
    for col in normal_logts.columns:
        a = normal_logts[col].to_numpy()
        b = anomal_logts[col].to_numpy()

        scaler = scaler_function().fit(a.reshape(-1, 1))
        zscores = scaler.transform(b.reshape(-1, 1))[:, 0]
        score = max(zscores)
        ranks.append((col, score))

    # == traces_err ==
    if dataset in _MM_TRACE_DATASETS:
        for col in normal_traces_err.columns:
            a = normal_traces_err[col].to_numpy()[:-2]
            b = anomal_traces_err[col].to_numpy()

            scaler = scaler_function().fit(a.reshape(-1, 1))
            zscores = scaler.transform(b.reshape(-1, 1))[:, 0]
            score = max(zscores)
            ranks.append((col, score))

    # == traces_lat ==
    if dataset in _MM_TRACE_DATASETS:
        for col in normal_traces_lat.columns:
            a = normal_traces_lat[col].to_numpy()
            b = anomal_traces_lat[col].to_numpy()

            scaler = scaler_function().fit(a.reshape(-1, 1))
            zscores = scaler.transform(b.reshape(-1, 1))[:, 0]
            score = max(zscores)
            ranks.append((col, score))

    ranks = sorted(ranks, key=lambda x: x[1], reverse=True)
    if kwargs.get("verbose") is True:
        for r, score in ranks[:20]:
            print(f"{r}: {score:.2f}")

    ranks = [x[0] for x in ranks]

    return {
        "ranks": ranks,
    }


def mmbaro(
    data,
    inject_time=None,
    dataset=None,
    num_loop=None,
    sli=None,
    anomalies=None,
    **kwargs,
):
    # Anomaly detection via BOCPD on the metric modality (same as baro)
    metric_df = data["metric"]
    bocpd_result = bocpd(metric_df)
    bocpd_detected = bool(bocpd_result)
    ad_detected_time = None
    if bocpd_result and "time" in metric_df.columns:
        idx = min(bocpd_result[0], len(metric_df) - 1)
        ad_detected_time = float(metric_df["time"].iloc[idx])

    result = mmnsigma(
        data=data,
        inject_time=inject_time,
        dataset=dataset,
        sli=sli,
        scaler_function=RobustScaler,
        **kwargs,
    )
    result["ad_detected"] = bocpd_detected
    result["ad_detected_time"] = ad_detected_time
    return result
