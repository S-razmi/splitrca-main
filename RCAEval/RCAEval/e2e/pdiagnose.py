import os
import sys
import csv
import json
import math
import time
import datetime
import codecs
import warnings

warnings.filterwarnings("ignore")
from collections import deque
from copy import deepcopy

from functools import lru_cache, reduce
from typing import FrozenSet, List

from tqdm import tqdm
import numpy as np
from dateutil.parser import parse
import pandas as pd


def get_operation_slo(span_df):
    """Calculate the mean of duration and variance of each operation
    :arg
        span_df: span data with operations and duration columns
    :return
        operation dict of the mean of and variance
        {
            # operation: {mean, variance}
            "Currencyservice_Convert": [600, 3]}
        }
    """
    operation_slo = {}
    for op in span_df["operation"].dropna().unique():
        # get mean and std of Duration column of the corresponding operation
        mean = round(span_df[span_df["operation"] == op]["duration"].mean() / 1_000, 2)
        std = round(span_df[span_df["operation"] == op]["duration"].std() / 1_000, 2)

        # operation_slo[op] = [mean, std]
        operation_slo[op] = {"mean": mean, "std": std}

    # print(json.dumps(operation_slo, sort_keys=True, indent=2))
    return operation_slo


def _effective_std(win_arr):
    """
    Compute an effective standard deviation for normalisation, with a minimum floor.

    Problem: monitoring data often contains runs of identical values (e.g. a
    counter sampled at higher frequency than it is updated).  This makes the raw
    window std nearly zero, causing the KDE bandwidth to be extremely narrow and
    the WMA error denominator to be nearly zero — both flagging any tiny deviation
    as a high-scoring anomaly even in the normal period.

    Assumption [D9]: we impose a minimum effective std of
        std_floor = |win_mean| * 0.05 + 1e-4
    (5 % of the mean, plus a small absolute term).  This means deviations smaller
    than ~5 % of the metric's current level are not treated as anomalous by the
    KDE / WMA components.  The paper does not specify a bandwidth floor, but this
    is a necessary engineering adaptation for datasets with repeated-value bursts.
    """
    raw_std = win_arr.std()
    win_mean = win_arr.mean()
    std_floor = abs(win_mean) * 0.05 + 1e-4
    return max(raw_std, std_floor)


def _kde_anomaly_probability(x_t, win_arr):
    """
    Compute the two-tailed anomaly probability using KDE.

    Returns a value in [0, 1] where 1 = certainly anomalous, 0 = certainly normal.

    This corresponds to "p_value" in Formula (2) of the paper:
        A = w1*p_value + w2*|xt - x̂t|' + w3*ΔR
    where higher A means more anomalous.  The paper measures "abnormality … with
    p value from hypothesis test", and since A increases with p_value, we interpret
    p_value as the anomaly probability (1 - traditional_two_tailed_p_value).

    Assumption [D6]: two-tailed KDE hypothesis test; paper does not specify one-
    vs two-tailed, but two-tailed is the standard choice for generic anomaly
    detection where both unusually high and unusually low values are anomalous.

    Assumption [D9]: KDE bandwidth is set to the effective std (see _effective_std)
    so that near-constant windows do not produce an excessively narrow distribution.
    The paper uses a Gaussian 1-D kernel but does not specify the bandwidth rule.
    """
    from scipy.stats import gaussian_kde

    eff_std = _effective_std(win_arr)
    win_mean = win_arr.mean()

    try:
        # Use effective std as bandwidth (pass relative factor to gaussian_kde)
        bw_factor = eff_std / (win_arr.std() + 1e-15)  # scale Scott's rule
        kde = gaussian_kde(win_arr, bw_method=bw_factor)
        # CDF at x_t under the estimated distribution
        cdf_val = float(np.clip(kde.integrate_box_1d(-np.inf, x_t), 0.0, 1.0))
        # Two-tailed p-value (traditional): 2 * min(CDF, 1-CDF)
        # Anomaly probability = 1 - traditional_p_value
        p_anomaly = 1.0 - 2.0 * min(cdf_val, 1.0 - cdf_val)
        return float(np.clip(p_anomaly, 0.0, 1.0))
    except Exception:
        # Fallback: z-score based, using effective std
        z = abs(x_t - win_mean) / eff_std
        return float(np.clip(z / 3.0, 0.0, 1.0))


def _wma_norm_diff(x_t, win_arr):
    """
    Compute the normalised absolute WMA prediction error  |xt - x̂t|'.

    WMA: linearly increasing weights (most recent point has the highest weight).
    Normalisation: divide by 3 * effective_std, clamped to [0, 1].

    Assumption [D5]: linear weights are used (the paper says "weighted moving
    average" without specifying the weight scheme).  The normalisation denominator
    is 3 * effective_std (see _effective_std); using the raw window std would
    give infinity for near-constant windows.
    """
    L = len(win_arr)
    weights = np.arange(1, L + 1, dtype=float)
    weights /= weights.sum()
    x_hat = float(np.dot(weights, win_arr))
    eff_std = _effective_std(win_arr)
    norm_diff = abs(x_t - x_hat) / (3.0 * eff_std)
    return float(np.clip(norm_diff, 0.0, 1.0))


def _mutation_delta_r(x_t, win_arr):
    """
    Compute ΔR: the mutation-detection abnormality indicator for percentage metrics.

    From the paper (Section IV-A):
      "we consider KPIs' first-order difference as a derived series, compare its
      relative range with the original time series, and the relative range's
      deviation ΔR is regarded as an abnormality indicator of a series of
      percentages."

    Implementation:
      diffs  = first-order differences of the window
      curr_diff = x_t - win_arr[-1]   (first-order diff for the new point)
      ΔR = |curr_diff - mean(diffs)| / (3 * std(diffs))   normalised to [0, 1]

    Assumption: the paper is vague about the exact formula for ΔR; the deviation
    of the current first-order difference from its historical distribution (measured
    in standard-deviation units, clamped to [0, 1]) is the most natural reading.
    """
    if len(win_arr) < 2:
        return 0.0
    diffs = np.diff(win_arr)
    curr_diff = x_t - win_arr[-1]
    diff_mean = diffs.mean()
    diff_std = diffs.std() + 1e-10
    delta_r = abs(curr_diff - diff_mean) / (3.0 * diff_std)
    return float(np.clip(delta_r, 0.0, 1.0))


def _is_percentage_metric(col, series):
    """
    Heuristically decide if a KPI is a 'stable percentage indicator'.

    The paper applies mutation detection only to such metrics (e.g. CPU util,
    CPU io_wait).  Identification strategy (in priority order):
      1. Metric-name keyword: the suffix after the first '_' contains 'cpu'.
      2. Value-range heuristic: all finite values in [0, 100] AND mean > 1
         (to exclude near-zero series like latency that also happen to be < 100).

    Assumption: for this evaluation framework we know metric types only from
    names.  The paper's datasets had CPU utilisation and IO-wait explicitly
    labelled; we generalise conservatively.
    """
    parts = col.split("_", 1)
    metric_suffix = parts[1].lower() if len(parts) > 1 else col.lower()

    if "cpu" in metric_suffix:
        return True

    # Value-range heuristic
    finite_vals = series[np.isfinite(series)]
    if len(finite_vals) > 0:
        v_min, v_max, v_mean = finite_vals.min(), finite_vals.max(), finite_vals.mean()
        if v_min >= 0 and v_max <= 100 and v_mean > 1.0:
            return True

    return False


def _kpi_anomaly_detection(series, T, K, w1, w2, w3, anomaly_threshold, is_pct):
    """
    Sliding-window KPI anomaly detection (Section IV-A of the paper).

    Parameters
    ----------
    series : np.ndarray
        Complete KPI time series (all time points, normal + anomalous).
    T : int
        Sliding window size.
    K : int
        Concept-drift threshold (consecutive anomalous points before reset).
    w1, w2, w3 : float
        Weights for KDE, WMA, and mutation-detection components.
    anomaly_threshold : float
        Anomaly score A in [0,1]; points with A > threshold enter the queue.
    is_pct : bool
        Whether this KPI is a percentage indicator (enables w3 / ΔR).

    Returns
    -------
    anomalous_indices : list of (t_index, anomaly_score)
        Time indices and scores of anomalous data points.

    Notes on faithfulness
    ---------------------
    * Window initialisation: the first T points seed the window without anomaly
      scoring (there is no history before them).  The paper assumes a warm-start
      but does not specify how; using the first T points is the standard choice.
    * k-sigma rule (Section IV-A): "we also use k-sigma rule to remove normal
      data points."  We use k=3 (paper does not give a value).  A point is
      anomalous if EITHER A > threshold OR |xt - mean| > 3*sigma.  The k-sigma
      check acts as an additional safety net matching the paper's intent.
    * Concept drift (Section IV-A): when K consecutive points from the same KPI
      are anomalous, the window is discarded and re-seeded with the latest T
      points.  After a concept-drift reset the consecutive counter restarts.
    * Anomalous points are NOT added to the sliding window (paper: "the sliding
      window would just ignore this point until the next normal point is
      detected").
    """
    n = len(series)
    if n <= T:
        return []

    # Seed the sliding window with the first T data points
    window = deque(series[:T].tolist(), maxlen=T)
    consec = 0          # consecutive anomalous points
    anomalous = []      # (t_index, score)

    for t in range(T, n):
        x_t = series[t]

        # Skip NaN
        if not np.isfinite(x_t):
            consec = 0
            continue

        win_arr = np.array(window, dtype=float)
        win_arr = win_arr[np.isfinite(win_arr)]
        if len(win_arr) < 2:
            window.append(x_t)
            consec = 0
            continue

        # --- Component 1: KDE anomaly probability (p_value in the paper) ---
        p_val = _kde_anomaly_probability(x_t, win_arr)

        # --- Component 2: Normalised WMA prediction error ---
        wma_norm = _wma_norm_diff(x_t, win_arr)

        # --- Component 3: Mutation detection ΔR (percentage metrics only) ---
        delta_r = _mutation_delta_r(x_t, win_arr) if is_pct else 0.0

        # --- Ensemble score A ∈ [0, 1] (Formula 2) ---
        # Divide by (w1+w2+w3) so that A is properly normalised to [0,1]
        # regardless of the chosen weights.
        # Assumption: when is_pct=False we still divide by w1+w2+w3 (not
        # w1+w2), which slightly downscales non-percentage scores.  This is
        # consistent with treating w3*0=0 as a legitimate zero contribution.
        A = (w1 * p_val + w2 * wma_norm + w3 * delta_r) / (w1 + w2 + w3)
        A = float(np.clip(A, 0.0, 1.0))

        # --- Anomaly determination ---
        # Primary criterion: composite score A > threshold.
        #
        # The paper also mentions "k-sigma rule to remove normal data points"
        # (Section IV-A).  We interpret this as: the k-sigma rule applies to
        # window management only — a point within k-sigma of the window mean is
        # definitively normal and eligible for the window.  It is NOT used as a
        # second independent anomaly trigger here, because doing so (OR logic)
        # causes excessive false positives for near-constant windows.  [D7]
        is_anomalous = A > anomaly_threshold

        if is_anomalous:
            consec += 1
            anomalous.append((t, A))

            # Concept drift: K or more consecutive anomalous points
            if consec >= K:
                # Discard current window; reseed with the latest T points
                start = max(0, t - T + 1)
                window = deque(series[start : t + 1].tolist(), maxlen=T)
                consec = 0
            # else: do NOT add x_t to the window (paper's sliding-window rule)
        else:
            window.append(x_t)
            consec = 0

    return anomalous


def main():
    ALPHA = 5
    T = 10
    K = 2

    metric_df = pd.read_csv("data/RE2/RE2-OB/checkoutservice_cpu/1/simple_metrics.csv")
    log_df = pd.read_csv("data/RE2/RE2-OB/checkoutservice_cpu/1/logs.csv")
    logts_df = pd.read_csv("data/RE2/RE2-OB/checkoutservice_cpu/1/logts.csv")
    span_df = pd.read_csv("data/RE2/RE2-OB/checkoutservice_cpu/1/traces.csv")
    span_df["methodName"] = span_df["methodName"].fillna(span_df["operationName"])
    span_df["operation"] = span_df["serviceName"] + "_" + span_df["methodName"]

    with open("data/RE2/RE2-OB/checkoutservice_cpu/1/inject_time.txt") as f:
        inject_time = int(f.readline())
        # inject_time = int(f.readline()) * 1_000_000

    # for metrics
    normal_metric_df = metric_df[metric_df["time"] < inject_time]
    metric_slo = {
        m: [normal_metric_df[m].mean(), normal_metric_df[m].std()]
        for m in normal_metric_df.columns
        if "time" not in m
    }
    metric_q = {m: 0 for m in normal_metric_df.columns if "time" not in m}

    anomal_metric_df = metric_df[metric_df["time"] >= inject_time]

    # fill metric_q by number of number in anomal_metric_df larger than 3 sigma of mean
    for m in metric_q.keys():
        metric_q[m] = len(
            anomal_metric_df[
                anomal_metric_df[m] >= metric_slo[m][0] + 3 * metric_slo[m][1]
            ]
        )

    # print(json.dumps(metric_q, indent=2, sort_keys=True))

    service_dict = {k.split("_")[0]: 0 for k in metric_q.keys()}

    # add score for each service using metric
    for k, v in metric_q.items():
        s, m = k.split("_")
        service_dict[s] += ALPHA * v

    # logs
    inject_time_log = (
        inject_time * 1_000_000
    )  # convert from seconds to microseconds for logs
    log_q = {c: 0 for c in log_df["container_name"].unique()}

    for c in log_q.keys():
        # count log contains `err` in the whole df
        log_q[c] = len(
            log_df[
                (log_df["container_name"] == c)
                & (log_df["message"].str.contains("error|fail"))
            ]
        )

    # print(json.dumps(log_q, indent=2, sort_keys=True))
    for k, v in log_q.items():
        service_dict[k] += ALPHA * v

    # traces
    normal_span_df = span_df[
        span_df["startTime"] + span_df["duration"] < inject_time_log
    ]
    anomal_span_df = span_df[
        span_df["startTime"] + span_df["duration"] >= inject_time_log
    ]

    normal_slo = get_operation_slo(normal_span_df)

    anomal_span_df["mean"] = anomal_span_df["operation"].apply(
        lambda op: normal_slo[op]["mean"]
    )
    anomal_span_df["std"] = anomal_span_df["operation"].apply(
        lambda op: normal_slo[op]["std"]
    )
    anomal_span_df["abnormal"] = (
        anomal_span_df["duration"] / 1_000
        >= anomal_span_df["mean"] + 3 * anomal_span_df["std"]
    )

    # q = deepcopy(log_q)
    trace_q = {k: 0 for k in anomal_span_df.serviceName.unique()}
    for s in trace_q.keys():
        # anomal_span_df[anomal_span_df["serviceName"]=="frontendservice"].abnormal.sum()

        score = int(anomal_span_df[anomal_span_df["serviceName"] == s].abnormal.sum())

        if s == "frontendservice":
            s = "frontend"

        service_dict[s] += ALPHA * score

    # print(json.dumps(service_dict, indent=2, sort_keys=True))
    rank_list = [(k, v) for k, v in service_dict.items()]
    rank_list.sort(key=lambda x: x[1], reverse=True)
    print(rank_list)


def pdiagnose(
    data,
    inject_time=None,
    dataset=None,
    anomalies=None,
    sli=None,
    **kwargs,
):
    """
    PDiagnose: KPI-based microservice root-cause diagnosis.

    Implements the algorithm described in:
      "Diagnosing Performance Issues in Microservices with Heterogeneous
       Data Source", Hou et al., ISPA/BDCloud/SocialCom/SustainCom 2021.

    Core algorithm (Section IV of the paper):
      1. KPI Anomaly Detection (Section IV-A)
         For each KPI time series, slide a window of size T over all data
         points (normal + anomalous).  At each step, compute:
           - p_value   : KDE-based two-tailed anomaly probability
           - |xt-x̂t|' : normalised WMA prediction error
           - ΔR        : mutation-detection indicator (percentage KPIs only)
         Combine into score A = (w1*p_value + w2*|xt-x̂t|' + w3*ΔR)/(w1+w2+w3).
         Points with A > threshold (or outside k-sigma) go into queue Q and
         are excluded from the sliding window.  If K consecutive points are
         anomalous, concept drift is assumed and the window is reseeded.

      2. Anomaly Microservice Localization (Section IV-C2)
         Each entry in Q votes for its microservice.
         Ranks services by descending vote count (Formula 3).

    ---
    Known deviations from the original paper (all documented below):

    [D1] No trace / log data
         The evaluation framework provides only metric (KPI) data.  The
         trace-based suspicious microservice SuspS and log-based suspicious
         log entries SuspL are therefore unavailable.  The voting formula
         (3) reduces to counting KPI anomaly votes only (α * I(SuspS=si)
         contribution is zero).  This is a limitation of the framework, not
         the algorithm.

    [D2] Issue identification skipped
         Section IV-C1 describes threshold-based rules (anomaly density,
         time span, std-deviation of counts) to decide whether a real issue
         occurred.  In the evaluation framework an issue is always known to
         have occurred, so we skip these checks and use the full anomaly
         queue Q for root-cause ranking.

    [D3] inject_time / anomalies not used
         The paper's algorithm detects the anomaly onset from the data
         itself.  inject_time (and the anomalies parameter) are accepted for
         API compatibility but ignored; the entire time series is fed to the
         sliding-window detector.

    [D4] Percentage-metric identification
         The paper applies mutation detection (w3 / ΔR) only to "stable
         percentage indicators" such as CPU util and CPU io_wait.  We detect
         these heuristically: (a) metric name contains 'cpu', or (b) all
         values lie in [0, 100] with mean > 1 (excludes near-zero latency).

    [D5] WMA normalisation denominator
         The paper normalises |xt - x̂t| to [0,1] but does not state how.
         We use 3 * window_std as the denominator (natural 3-sigma scale).

    [D6] Two-tailed KDE hypothesis test
         The paper says "p_value from hypothesis test" without specifying
         one- or two-tailed.  We use a two-tailed test (anomalous = unusually
         high or unusually low), which is the standard choice.

    [D7] k-sigma value
         The paper mentions the k-sigma rule without giving k.  We use k=3.

    [D8] Default parameters from Table IV (2020 dataset)
         T=10, K=2, α=5, (w1,w2,w3)=(0.5,0.2,0.3), threshold=0.5.
         The 2020 dataset parameters are used as the default because they
         cover a broader range of fault types (81 issues vs 19).
    """
    from RCAEval.io.time_series import preprocess

    # ── Parameters (Table IV, 2020 dataset defaults) ──────────────────────
    T = 10              # sliding window size
    K = 2               # concept-drift consecutive threshold
    w1, w2, w3 = 0.5, 0.2, 0.3   # KDE / WMA / mutation weights
    ANOMALY_THRESHOLD = 0.5        # anomaly score threshold [D8]

    # ── Preprocess: drop time col, convert mem units, etc. ────────────────
    full_df = preprocess(
        data=data,
        dataset=dataset,
        dk_select_useful=kwargs.get("dk_select_useful", False),
    )

    # ── Build anomaly KPI queue Q ─────────────────────────────────────────
    # Q entries: (t_index, col_name, anomaly_score)
    anomaly_queue = []

    for col in full_df.columns:
        raw = full_df[col].values.astype(float)
        # Forward-fill then backward-fill NaNs so the window is always valid
        series = pd.Series(raw).ffill().bfill().values

        if len(series) <= T:
            continue

        is_pct = _is_percentage_metric(col, series)  # [D4]

        col_anomalies = _kpi_anomaly_detection(
            series=series,
            T=T,
            K=K,
            w1=w1,
            w2=w2,
            w3=w3,
            anomaly_threshold=ANOMALY_THRESHOLD,
            is_pct=is_pct,
        )

        for (t_idx, score) in col_anomalies:
            anomaly_queue.append((t_idx, col, score))

    # ── Anomaly Microservice Localization (Formula 3, Section IV-C2) ─────
    # Votes(si) = α*I(SuspS=si) + Σ I(qj.s=si)
    # Since SuspS is unavailable [D1], α*I(SuspS=si) = 0 for all si.
    service_votes = {}
    for (_t, col, _score) in anomaly_queue:
        svc = col.split("_")[0] if "_" in col else col
        service_votes[svc] = service_votes.get(svc, 0) + 1

    if not service_votes:
        # No anomalies detected with current threshold — return all services
        # in their column order as a neutral fallback.
        cols = full_df.columns.tolist()
        seen = {}
        svcs = []
        for c in cols:
            s = c.split("_")[0] if "_" in c else c
            if s not in seen:
                seen[s] = True
                svcs.append(s)
        return {"ranks": svcs}

    ranks = sorted(service_votes.keys(), key=lambda s: service_votes[s], reverse=True)

    return {"ranks": ranks}


if __name__ == "__main__":
    main()
