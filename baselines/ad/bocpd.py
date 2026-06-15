"""
Multivariate Bayesian Online Changepoint Detection (BOCPD) baseline.

Source: https://github.com/phamquiluan/baro/blob/main/baro/anomaly_detection.py
Paper:  BARO — FSE 2024.
        Adams, R.P. & MacKay, D.J. (2007). "Bayesian Online Changepoint Detection."

The BARO paper names this "BOCPD" (also written "BOCP" in comparison tables).

The method:
1. Selects latency and error metric columns (most informative for fault detection).
2. Min-max normalises each column.
3. Runs multivariate online BOCPD (Adams & MacKay 2007) on the joint series.
4. Changepoints are detected when the MAP run length drops sharply.
5. The first detected changepoint index is returned as the anomaly time.
"""

import warnings

warnings.filterwarnings("ignore")

from functools import partial

import numpy as np
import pandas as pd

from baselines.ad._bocpd_core import (
    MultivariateT,
    constant_hazard,
    online_changepoint_detection,
)


def _find_cps(maxes: np.ndarray) -> list[tuple[int, float]]:
    """
    Find changepoint indices from the BOCPD run-length maxes array.

    A changepoint is declared when the MAP run length makes a sudden jump
    (the run length resets, indicating a new segment started).

    Returns list of (index, magnitude) tuples.
    """
    cps = []
    for i in range(1, len(maxes)):
        if abs(maxes[i] - maxes[i - 1]) > 1:
            cps.append((i, abs(maxes[i] - maxes[i - 1])))
    return cps


def detect(
    data: pd.DataFrame,
    inject_time: float = None,  # not used for detection; kept for API consistency
    # ── Hyperparameters ──────────────────────────────────────────────────────
    # hazard_lambda: expected run length between changepoints (timesteps).
    #   Larger → assumes fewer changepoints; threshold is more conservative.
    #   BARO paper default for AD: 50.
    #   RCAEval / our default: 250 (fewer false positives on longer windows).
    hazard_lambda: int = 250,
    # col_filter: if True, restrict to latency/error columns (BARO default).
    #   Set False to run on all metric columns.
    col_filter: bool = True,
    # ─────────────────────────────────────────────────────────────────────────
    **kwargs,
) -> dict:
    """
    Apply multivariate BOCPD to the time series.

    Parameters
    ----------
    data : pd.DataFrame
        Full windowed time series with 'time' column and metric columns.
    inject_time : float, optional
        Not used for detection; present for API consistency.
    hazard_lambda : int
        Expected run length (number of steps between changepoints) for the
        constant hazard function.  Controls detection sensitivity.
    col_filter : bool
        If True (default), restrict to latency and error columns as in BARO.

    Returns
    -------
    dict with keys:
        ad_detected, ad_detected_time, ad_detected_steps
    """
    df = data.copy()
    time_col = df["time"].values if "time" in df.columns else np.arange(len(df))

    # Column selection — prefer latency / error metrics
    if col_filter:
        selected = [
            c for c in df.columns
            if c != "time"
            and "queue-master" not in c
            and "rabbitmq_" not in c
            and ("latency" in c or "latency-50" in c or "_error" in c)
        ]
        if not selected:
            warnings.warn("bocpd: no latency/error columns found — using all metric columns.")
            selected = [c for c in df.columns if c != "time"]
    else:
        selected = [c for c in df.columns if c != "time"]

    if not selected:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    df = df[selected].copy()

    # Drop constant columns (cause singular covariance in MultivariateT)
    df = df.loc[:, (df != df.iloc[0]).any()]
    df = df.ffill().fillna(0)

    # Min-max normalise column-wise
    for c in df.columns:
        col_min = df[c].min()
        col_max = df[c].max()
        col_range = col_max - col_min
        df[c] = 0.0 if col_range == 0 or np.isnan(col_range) else (df[c] - col_min) / col_range

    df = df.ffill().fillna(0)

    if df.empty or df.shape[1] == 0:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    arr = df.to_numpy()

    try:
        _, maxes = online_changepoint_detection(
            arr,
            partial(constant_hazard, hazard_lambda),
            MultivariateT(dims=arr.shape[1]),
        )
    except Exception as exc:
        warnings.warn(f"bocpd: online_changepoint_detection failed: {exc}")
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    cps = _find_cps(maxes)
    if not cps:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    # First changepoint index
    first_cp = cps[0][0]
    first_cp = min(first_cp, len(time_col) - 1)

    return {
        "ad_detected": True,
        "ad_detected_time": float(time_col[first_cp]),
        "ad_detected_steps": int(first_cp),
    }
