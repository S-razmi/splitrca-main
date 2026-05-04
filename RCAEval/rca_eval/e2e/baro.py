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
    # ── Tunable hyper-parameters ──────────────────────────────────────────────
    failure_time_offset=0,
    pre_window=None,
    post_window=None,
    score_threshold=0.0,
    service_aggregation="max",
    topk_metrics=3,
    smoothing=0,
    **kwargs,
):
    """BARO: BOCPD-based anomaly detection + robust z-score root-cause ranking.

    Tunable hyper-parameters
    ------------------------
    failure_time_offset : int
        Number of time steps to shift the detected split point (positive →
        later, negative → earlier).  Compensates for BOCPD detection lag.
    pre_window : int or None
        Number of time steps from the normal window used to fit the scaler.
        None uses all available normal data.
    post_window : int or None
        Number of time steps from the anomalous window used for scoring.
        None uses all available anomalous data.
    score_threshold : float
        Minimum max-z-score a metric must reach to be included in ranking.
        Metrics below this are discarded before service aggregation.
    service_aggregation : str
        How to aggregate per-metric scores into a per-service score.
        "max"       – take the highest metric score for each service.
        "mean"      – average all metric scores for each service.
        "top3_mean" – average the top-``topk_metrics`` scores per service.
    topk_metrics : int
        Number of top metrics to average when service_aggregation="top3_mean".
    smoothing : int
        Width of the rolling-mean window applied to each metric before
        computing statistics (0 = no smoothing).
    """
    # Downsample from original 1s frequency to 15s by taking every 15th row
    data = data.iloc[::15, :].reset_index(drop=True)

    # ── Cast hyper-parameters ─────────────────────────────────────────────────
    failure_time_offset = int(failure_time_offset)
    pre_window = int(pre_window) if pre_window is not None else None
    post_window = int(post_window) if post_window is not None else None
    score_threshold = float(score_threshold)
    topk_metrics = int(topk_metrics)
    smoothing = int(smoothing)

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

    # ── Apply failure_time_offset to the split index ──────────────────────────
    split_idx = max(0, min(anomalies[0] + failure_time_offset, len(data) - 1))

    # Capture the detected anomaly time (Unix seconds) for reporting
    ad_detected_time = None
    ad_detected_steps = None
    if "time" in data.columns:
        idx = min(split_idx, len(data) - 1)
        ad_detected_time = float(data["time"].iloc[idx])
        if inject_time is not None:
            inject_row = int((data["time"] < float(inject_time)).sum())
            ad_detected_steps = max(0, split_idx - inject_row)

    normal_df = data.head(split_idx)
    anomal_df = data.tail(len(data) - split_idx)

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

    # ── Apply pre/post window trimming ────────────────────────────────────────
    if pre_window is not None and len(normal_df) > pre_window:
        normal_df = normal_df.tail(pre_window)
    if post_window is not None and len(anomal_df) > post_window:
        anomal_df = anomal_df.head(post_window)

    # ── Optional smoothing (rolling mean) ─────────────────────────────────────
    if smoothing > 1:
        normal_df = normal_df.rolling(window=smoothing, min_periods=1).mean()
        anomal_df = anomal_df.rolling(window=smoothing, min_periods=1).mean()

    # ── Per-metric robust z-score scoring ────────────────────────────────────
    metric_scores: list[tuple[str, float]] = []

    for col in normal_df.columns:
        a = normal_df[col].to_numpy()
        b = anomal_df[col].to_numpy()

        scaler = RobustScaler().fit(a.reshape(-1, 1))
        zscores = scaler.transform(b.reshape(-1, 1))[:, 0]
        score = float(np.max(zscores))
        if score >= score_threshold:
            metric_scores.append((col, score))

    # ── Service aggregation ───────────────────────────────────────────────────
    svc_score_lists: dict = {}
    for col, score in metric_scores:
        svc = col.split("_")[0]
        svc_score_lists.setdefault(svc, []).append(score)

    svc_scores: dict = {}
    for svc, scores in svc_score_lists.items():
        scores_arr = sorted(scores, reverse=True)
        if service_aggregation == "mean":
            svc_scores[svc] = float(np.mean(scores_arr))
        elif service_aggregation == "top3_mean":
            svc_scores[svc] = float(np.mean(scores_arr[:topk_metrics]))
        else:  # "max" (default)
            svc_scores[svc] = scores_arr[0]

    ranks = sorted(svc_scores.keys(), key=lambda s: svc_scores[s], reverse=True)

    # Fall back to metric-level ranking when no service scores were computed
    if not ranks:
        ranks = [col for col, _ in sorted(metric_scores, key=lambda x: x[1], reverse=True)]

    return {
        "node_names": normal_df.columns.to_list(),
        "ranks": ranks,
        "ad_detected": bocpd_detected,
        "ad_detected_time": ad_detected_time,
        "ad_detected_steps": ad_detected_steps,
    }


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
    if dataset == "mm-tt" or dataset == "mm-ob":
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
    if dataset == "mm-tt" or dataset == "mm-ob":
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
    if dataset == "mm-tt" or dataset == "mm-ob":
        for col in normal_traces_err.columns:
            a = normal_traces_err[col].to_numpy()[:-2]
            b = anomal_traces_err[col].to_numpy()

            scaler = scaler_function().fit(a.reshape(-1, 1))
            zscores = scaler.transform(b.reshape(-1, 1))[:, 0]
            score = max(zscores)
            ranks.append((col, score))

    # == traces_lat ==
    if dataset == "mm-tt" or dataset == "mm-ob":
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
    return mmnsigma(
        data=data,
        inject_time=inject_time,
        dataset=dataset,
        sli=sli,
        scaler_function=RobustScaler,
        **kwargs,
    )
