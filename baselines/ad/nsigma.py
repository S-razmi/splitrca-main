"""
N-Sigma anomaly detection baseline.

Source: https://github.com/phamquiluan/baro/blob/main/baro/anomaly_detection.py
Paper:  BARO — FSE 2024

For each metric column the method maintains an expanding window of past values,
computing the mean and standard deviation up to each timestep.  A point is
flagged as anomalous when it deviates more than k standard deviations from the
running mean.  The earliest such flag across all columns is returned as the
detected anomaly time.
"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd


def detect(
    data: pd.DataFrame,
    # ── Hyperparameters ──────────────────────────────────────────────────────
    # k: number of standard deviations that define the anomaly band.
    #    Higher → fewer false positives, lower → earlier detection.
    #    Paper default: 3.
    k: int = 3,
    # startsfrom: burn-in length (index) before detection begins.
    #    Needs enough points for a reliable mean/std estimate.
    #    Paper default: 100.
    startsfrom: int = 100,
    # ─────────────────────────────────────────────────────────────────────────
    **kwargs,
) -> dict:
    """
    Apply the N-Sigma rule independently to every metric column.

    Parameters
    ----------
    data : pd.DataFrame
        Full (windowed) time series with a 'time' column and metric columns.
    k : int
        Sigma multiplier for the anomaly threshold.
    startsfrom : int
        Index from which to start checking (burn-in period).

    Returns
    -------
    dict with keys:
        ad_detected       : bool
        ad_detected_time  : float | None  (unix timestamp of first flag)
        ad_detected_steps : int  | None   (row index of first flag)
    """
    time_col = data["time"].values if "time" in data.columns else np.arange(len(data))
    metric_cols = [c for c in data.columns if c != "time"]

    # Clamp burn-in to at most half the series so there's always a detection window.
    # (startsfrom=100 was designed for 600-row windows; short sequences need less.)
    effective_start = min(startsfrom, max(1, len(data) // 2))

    first_flag_step = None

    for col in metric_cols:
        series = data[col].values
        for i in range(effective_start, len(series)):
            past = series[:i]
            mean = past.mean()
            std = past.std()
            if std == 0:
                continue
            if abs(series[i] - mean) > k * std:
                if first_flag_step is None or i < first_flag_step:
                    first_flag_step = i
                break  # earliest flag in this column; move to next

    if first_flag_step is None:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    return {
        "ad_detected": True,
        "ad_detected_time": float(time_col[first_flag_step]),
        "ad_detected_steps": int(first_flag_step),
    }
