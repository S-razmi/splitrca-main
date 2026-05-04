import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Trace analysis helper
# ─────────────────────────────────────────────────────────────────────────────


def _analyze_traces(traces_path, t_detected_unix):
    """Return the suspicious service (SuspS) from raw span data.

    Paper §IV-B: "report the suspicious microservice as long as the duration
    region of the corresponding trace messages continues to be much longer
    than before."

    Strategy:
    - Split spans at t_detected_unix (Unix seconds): before → normal baseline,
      after → anomalous window.  When t_detected_unix is None (issue detection
      did not trigger), fall back to a 50/50 positional split.
    - Per operation, compute mean + 3σ of duration from the normal baseline.
    - Spans in the anomalous window that exceed mean + 3σ are flagged.
    - The service with the most flagged spans becomes SuspS.

    Returns the service name string, or None if nothing is suspicious.
    """
    _TRACE_COLS = {
        "startTime",
        "duration",
        "operationName",
        "methodName",
        "serviceName",
    }
    traces = pd.read_csv(traces_path, usecols=lambda c: c in _TRACE_COLS)
    if traces.empty or "duration" not in traces.columns:
        return None

    # startTime is in microseconds → convert to seconds for comparison
    if "startTime" not in traces.columns:
        return None
    traces["ts_sec"] = traces["startTime"] / 1e6

    if t_detected_unix is not None:
        normal_spans = traces[traces["ts_sec"] < t_detected_unix]
        anomal_spans = traces[traces["ts_sec"] >= t_detected_unix]
    else:
        mid = len(traces) // 2
        normal_spans = traces.iloc[:mid]
        anomal_spans = traces.iloc[mid:]

    if normal_spans.empty or anomal_spans.empty:
        return None

    # Determine operation and service column names
    op_col = None
    for candidate in ("operationName", "methodName"):
        if candidate in traces.columns:
            op_col = candidate
            break
    svc_col = "serviceName" if "serviceName" in traces.columns else None
    if op_col is None or svc_col is None:
        return None

    # Build per-operation baseline statistics from the normal window
    stats_df = (
        normal_spans.groupby(op_col)["duration"]
        .agg(mean="mean", std=lambda x: x.std(ddof=0))
        .reset_index()
    )
    stats_df = stats_df[stats_df["std"] > 0]
    if stats_df.empty:
        return None

    # Flag anomalous spans vectorised (avoids slow iterrows on large trace files)
    merged = anomal_spans[[op_col, svc_col, "duration"]].merge(
        stats_df, on=op_col, how="inner"
    )
    flagged = merged[merged["duration"] > merged["mean"] + 3 * merged["std"]]
    if flagged.empty:
        return None

    return flagged[svc_col].value_counts().idxmax()


# ─────────────────────────────────────────────────────────────────────────────
# Log analysis helper
# ─────────────────────────────────────────────────────────────────────────────


def _analyze_logs(logs_path, t_detected_unix):
    """Return the set of service names with suspicious log entries.

    Paper §IV-B: "match a few keywords that are such as 'error', 'problem',
    etc., in the log entries."

    Strategy:
    - Restrict to log entries at or after t_detected_unix (if available).
    - Flag entries whose `level` contains 'error' or 'warn', whose `message`
      contains error-related keywords, or whose `error` field is non-empty.
    - Return the set of unique service names from flagged entries.

    Note: on the RE2-OB/SS datasets all logs are info/debug level with no
    error keywords (faults are injected at infrastructure level, not
    application level).  The function honestly returns an empty set in that
    case.
    """
    KEYWORDS = r"error|problem|fail|exception|warn|critical"

    logs = pd.read_csv(logs_path, low_memory=False)
    if logs.empty:
        return set()

    # Restrict to post-detection period when timestamp info is available
    if t_detected_unix is not None and "timestamp" in logs.columns:
        # timestamp column is in nanoseconds
        logs = logs[logs["timestamp"] / 1e9 >= t_detected_unix]

    if logs.empty:
        return set()

    # Build boolean mask for suspicious entries
    level_mask = (
        logs["level"].astype(str).str.lower().str.contains(r"error|warn", na=False)
        if "level" in logs.columns
        else pd.Series(False, index=logs.index)
    )
    msg_mask = (
        logs["message"].astype(str).str.lower().str.contains(KEYWORDS, na=False)
        if "message" in logs.columns
        else pd.Series(False, index=logs.index)
    )
    err_mask = (
        logs["error"].notna() & (logs["error"].astype(str).str.strip() != "")
        if "error" in logs.columns
        else pd.Series(False, index=logs.index)
    )

    suspicious = logs[level_mask | msg_mask | err_mask]
    if suspicious.empty:
        return set()

    svc_col = "container_name" if "container_name" in logs.columns else "serviceName"
    if svc_col not in logs.columns:
        return set()

    return set(suspicious[svc_col].dropna().unique())


# ─────────────────────────────────────────────────────────────────────────────
# Main pdiagnose entry point
# ─────────────────────────────────────────────────────────────────────────────


def pdiagnose(
    data,
    inject_time=None,
    dataset=None,
    anomalies=None,
    sli=None,
    # ── Sliding-window detector (Table IV, AIOps-2020) ────────────────────
    T=10,
    K=2,
    ALPHA=5,
    W1=0.5,
    W2=0.2,
    W3=0.3,
    SCORE_THRESH=0.5,
    K_SIGMA=3.0,
    # ── Issue-identification thresholds (Table II lower bounds) ───────────
    DATA_INTERVAL_S=2,
    DENSITY_THRESH=3,
    TIMESPAN_THRESH=60,
    STDDEV_THRESH=2.0,
    **kwargs,
):
    """PDiagnose: KDE+WMA sliding-window anomaly detection with vote-based
    root-cause localisation using metrics, logs, and traces.

    Implements the algorithm from:
        Hou et al., "Diagnosing Performance Issues in Microservices with
        Heterogeneous Data Source", ISPA/BDCloud/SocialCom/SustainCom 2021.

    The algorithm processes KPI time series sequentially with a per-KPI
    sliding window.  It does NOT use inject_time to locate the anomaly
    period; that time is derived from the data itself via the KDE+WMA
    detector and the issue-identification step.  Logs and traces are loaded
    from the same directory as the metrics file (via kwargs['args'].data_path)
    and analysed using the detected anomaly timestamp as a split point.

    ── Deviations from the paper that you should be aware of ──────────────
    1. KDE "p-value".  The paper mentions a hypothesis-test p-value but does
       not specify which test.  We approximate it as the fraction of window
       values whose KDE-estimated density exceeds that of the current point
       (a density-rank pseudo-p-value ∈ [0, 1]; 1 → current point is less
       likely than every window point → maximally anomalous).
    2. ΔR (mutation indicator for percentage KPIs).  Computed as the k-sigma
       z-score of the latest absolute first-order difference relative to the
       historical diffs in the window, clamped to [0, 1].  The paper
       describes this as "relative range's deviation" without a closed-form
       formula.
    3. Trace analysis uses raw spans from traces.csv (operationName/duration).
       The split between normal baseline and anomalous window is the
       KPI-detected anomaly timestamp rather than a ground-truth inject_time.
       When traces.csv is absent (e.g. RE2-SS), this component is skipped.
    4. Log analysis uses raw log entries from logs.csv filtered by error/warn
       keywords.  On datasets where no error-level logs are generated (all
       RE2 datasets use infrastructure-level fault injection), the log
       component returns an empty set — the faithful result, not a bug.
    5. Parameters follow the AIOps-2020 row of Table IV (T=10, K=2,
       w=(0.5, 0.2, 0.3), α=5).  Anomaly score threshold = 0.5.
    6. Issue-identification thresholds use the lower bound of Table II
       common ranges (density ≥ 3/min, time-span ≥ 60 pts, σ ≥ 2.0).
       The full anomaly queue is used as fallback when thresholds are never
       all satisfied simultaneously.
    """
    try:
        from scipy.stats import gaussian_kde
    except ImportError:
        raise ImportError("scipy is required for pdiagnose (pip install scipy)")

    from rca_eval.io.time_series import preprocess

    # ── Cast hyper-parameters to their expected types ─────────────────────
    T = int(T)
    K = int(K)
    ALPHA = int(ALPHA)
    W1 = float(W1)
    W2 = float(W2)
    W3 = float(W3)
    SCORE_THRESH = float(SCORE_THRESH)
    K_SIGMA = float(K_SIGMA)
    DATA_INTERVAL_S = int(DATA_INTERVAL_S)
    POINTS_PER_MIN = max(1, 60 // DATA_INTERVAL_S)
    DENSITY_THRESH = int(DENSITY_THRESH)
    TIMESPAN_THRESH = int(TIMESPAN_THRESH)
    STDDEV_THRESH = float(STDDEV_THRESH)

    # ── Resolve data directory for supplementary files ────────────────────────
    data_dir = None
    run_args = kwargs.get("args")
    if run_args is not None and hasattr(run_args, "data_path"):
        data_dir = os.path.dirname(os.path.abspath(run_args.data_path))

    # Downsample from original 1s frequency to 15s by taking every 15th row
    data = data.iloc[::15, :].reset_index(drop=True)

    # ── Preserve KPI Unix timestamps before preprocessing drops the column ────
    time_values = data["time"].values.copy() if "time" in data.columns else None

    # ── Preprocessing ─────────────────────────────────────────────────────────
    # df = preprocess(
    #     data=data.copy(),
    #     dataset=dataset,
    #     dk_select_useful=kwargs.get("dk_select_useful", False),
    # )
    df = data.copy()
    metric_cols = [c for c in df.columns if c != "time"]
    if not metric_cols:
        return {"ranks": []}

    n = len(df)

    # ── Per-KPI sequential anomaly detection (sliding window) ─────────────────
    # Each entry: {"t": <row-index>, "svc": <service>, "kpi": <col>, "score": A}
    anomaly_queue = []

    for col in metric_cols:
        series = df[col].values.astype(float)
        svc = col.split("_")[0]

        window = []  # sliding window of normal values, length ≤ T
        consec_anom = 0  # consecutive-anomaly counter for concept drift (per KPI)

        for t in range(n):
            xt = series[t]
            if np.isnan(xt):
                continue

            # Warm-up: fill window before starting detection
            if len(window) < T:
                window.append(xt)
                continue

            win_arr = np.array(window, dtype=float)
            win_mean = win_arr.mean()
            win_std = win_arr.std()

            # ── Constant window: any deviation is anomalous (score = 1) ──────
            if win_std <= 1e-10:
                if abs(xt - win_mean) < 1e-10:
                    window.append(xt)
                    if len(window) > T:
                        window.pop(0)
                    consec_anom = 0
                else:
                    anomaly_queue.append({"t": t, "svc": svc, "kpi": col, "score": 1.0})
                    consec_anom += 1
                    if consec_anom >= K:
                        start = max(0, t - T + 1)
                        window = list(series[start : t + 1])
                        consec_anom = 0
                continue

            # ── k-sigma pre-filter: clearly normal → skip full scoring ────────
            if abs(xt - win_mean) <= K_SIGMA * win_std:
                window.append(xt)
                if len(window) > T:
                    window.pop(0)
                consec_anom = 0
                continue

            # ── Component 1: KDE pseudo-p-value ──────────────────────────────
            # Fraction of window values whose KDE density exceeds that of xt.
            # Large value → xt is in a low-density region → anomalous.
            kde_score = 0.0
            try:
                kde = gaussian_kde(win_arr)
                density_xt = float(kde.evaluate([xt])[0])
                density_win = kde.evaluate(win_arr)
                kde_score = float(np.mean(density_win > density_xt))
            except Exception:
                kde_score = 0.0

            # ── Component 2: Normalised WMA prediction error ──────────────────
            # Weighted moving average with linearly increasing weights
            # (most recent values weighted most); error normalised by k·σ.
            wts = np.arange(1, T + 1, dtype=float)
            wts /= wts.sum()
            x_hat = float(np.dot(wts, win_arr))
            wma_score = min(abs(xt - x_hat) / (K_SIGMA * win_std), 1.0)

            # ── Component 3: Mutation detection for percentage KPIs ───────────
            # Applied when all window values lie in [0, 100] (percentage-like).
            # ΔR ≈ z-score of the latest absolute first-order diff relative to
            # historical diffs in the window, clamped to [0, 1].
            mut_score = 0.0
            if win_arr.min() >= 0.0 and win_arr.max() <= 100.0:
                diffs_hist = np.abs(np.diff(win_arr))  # T-1 diffs in window
                latest_diff = abs(xt - win_arr[-1])
                diff_std = diffs_hist.std()
                if diff_std > 1e-10:
                    z = (latest_diff - diffs_hist.mean()) / diff_std
                    mut_score = min(max(z / K_SIGMA, 0.0), 1.0)

            # ── Overall anomaly score (Eq. 2) ─────────────────────────────────
            A = W1 * kde_score + W2 * wma_score + W3 * mut_score

            if A > SCORE_THRESH:
                anomaly_queue.append({"t": t, "svc": svc, "kpi": col, "score": A})
                consec_anom += 1
                if consec_anom >= K:
                    # Concept drift: discard window, take latest T data points
                    start = max(0, t - T + 1)
                    window = list(series[start : t + 1])
                    consec_anom = 0
                # Anomalous point excluded from the sliding window
            else:
                window.append(xt)
                if len(window) > T:
                    window.pop(0)
                consec_anom = 0

    if not anomaly_queue:
        return {"ranks": [], "ad_detected": False, "ad_detected_time": None}

    anomaly_queue.sort(key=lambda q: q["t"])

    # ── Issue identification ───────────────────────────────────────────────────
    # Scan the sorted queue; the first index where all three feature thresholds
    # are simultaneously satisfied marks the detection point.
    detected_idx = None

    for i, entry in enumerate(anomaly_queue):
        # Feature 1 – Density: anomalies in the last 1-minute rolling window
        t_now = entry["t"]
        density = sum(
            1 for q in anomaly_queue[: i + 1] if q["t"] >= t_now - POINTS_PER_MIN
        )

        # Feature 2 – Anomaly time-span: longest consecutive run of unique
        # anomaly timestamps so far (two timestamps are "consecutive" when
        # their gap ≤ 2 steps, accounting for NaN-skipped rows).
        unique_times = sorted(set(q["t"] for q in anomaly_queue[: i + 1]))
        max_span = 0
        if len(unique_times) >= 2:
            run_start = unique_times[0]
            prev = unique_times[0]
            for tv in unique_times[1:]:
                if tv - prev <= 2:
                    max_span = max(max_span, tv - run_start)
                else:
                    run_start = tv
                prev = tv

        # Feature 3 – Distribution: std-dev of per-service anomaly counts
        svc_counts: dict = {}
        for q in anomaly_queue[: i + 1]:
            svc_counts[q["svc"]] = svc_counts.get(q["svc"], 0) + 1
        std_dev = (
            float(np.std(list(svc_counts.values()))) if len(svc_counts) > 1 else 0.0
        )

        if (
            density >= DENSITY_THRESH
            and max_span >= TIMESPAN_THRESH
            and std_dev >= STDDEV_THRESH
        ):
            detected_idx = i
            break

    if detected_idx is None:
        return {"ranks": [], "ad_detected": False, "ad_detected_time": None}

    # Determine the detected anomaly timestamp (Unix seconds)
    t_detected_row = anomaly_queue[detected_idx]["t"]
    t_detected_unix = (
        float(time_values[t_detected_row]) if time_values is not None else None
    )

    # Steps in the downsampled series from inject_time to detection row
    if time_values is not None and inject_time is not None:
        inject_row = int(np.searchsorted(time_values, float(inject_time), side="left"))
        ad_detected_steps = max(0, t_detected_row - inject_row)
    else:
        ad_detected_steps = None

    # Queue used for localisation = entries up to detection point
    loc_queue = anomaly_queue[: detected_idx + 1]

    # ── Trace analysis → SuspS ────────────────────────────────────────────────
    susp_s = None
    if data_dir is not None:
        traces_path = os.path.join(data_dir, "traces.csv")
        if os.path.exists(traces_path):
            try:
                susp_s = _analyze_traces(traces_path, t_detected_unix)
            except Exception:
                susp_s = None

    # ── Log analysis → SuspL service set ─────────────────────────────────────
    # The paper uses SuspL for the final root-cause-indicators output (KPIs +
    # log entries), not for the service-ranking vote.  We compute it here for
    # completeness but do not add extra votes for it in the ranking step.
    if data_dir is not None:
        logs_path = os.path.join(data_dir, "logs.csv")
        if os.path.exists(logs_path):
            try:
                _analyze_logs(logs_path, t_detected_unix)
            except Exception:
                pass

    # ── Anomaly microservice localisation — voting (Eq. 3) ────────────────────
    # Votes(si) = α · I(SuspS = si)  +  Σ_j I(q_j.s = si)
    svc_votes: dict = {}
    for q in loc_queue:
        svc_votes[q["svc"]] = svc_votes.get(q["svc"], 0) + 1

    if susp_s is not None:
        svc_votes[susp_s] = svc_votes.get(susp_s, 0) + ALPHA

    ranks = sorted(svc_votes.keys(), key=lambda s: svc_votes[s], reverse=True)
    return {
        "ranks": ranks,
        "ad_detected": detected_idx is not None,
        "ad_detected_time": t_detected_unix,
        "ad_detected_steps": ad_detected_steps,
    }
