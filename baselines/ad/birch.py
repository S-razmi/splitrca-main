"""
BIRCH anomaly detection baseline.

Backend: sklearn.cluster.Birch
Paper label: "BIRCH"

BIRCH (Balanced Iterative Reducing and Clustering using Hierarchies) is a
hierarchical clustering algorithm.  As an anomaly detector, the model is fitted
on normal-period data and each subsequent point is scored by its distance to the
nearest sub-cluster centroid.  Points whose distance exceeds a percentile-based
threshold (computed on training scores) are flagged as anomalous.

The method is applied jointly across all metric columns (multivariate input).
"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.cluster import Birch
from sklearn.preprocessing import StandardScaler


def fit_calibration(normal_dfs: list) -> dict:
    """Fit per-column mean/std on the combined normal-period data from all training cases.

    Call this once on training data (where inject_time is known and legitimate).
    Pass the returned dict as `calibration=` to detect() for val/test cases so
    normalization stats are never re-computed using inject_time at inference time.

    Stores per-column statistics so val/test cases with a subset of columns still
    work correctly — only columns present in the current case are used.

    Parameters
    ----------
    normal_dfs : list of pd.DataFrame
        Each DataFrame is the normal-period slice of one training case
        (rows before inject_time), without the "time" column.

    Returns
    -------
    dict with keys "col_stats" and "metric_cols", or {} if no data.
    """
    if not normal_dfs:
        return {}

    all_cols = sorted(set().union(*(set(df.columns) for df in normal_dfs)))

    col_stats = {}
    for col in all_cols:
        vals = np.concatenate([df[col].values.astype(float) for df in normal_dfs if col in df.columns])
        mean = float(vals.mean())
        std  = float(vals.std())
        col_stats[col] = {"mean": mean, "std": std if std > 0 else 1.0}

    return {"col_stats": col_stats, "metric_cols": all_cols}


def detect(
    data: pd.DataFrame,
    inject_time: float = None,
    # ── Hyperparameters ──────────────────────────────────────────────────────
    # threshold: radius of each sub-cluster's bounding hypersphere (CF threshold).
    #   Smaller → more fine-grained clusters; larger → fewer, coarser clusters.
    #   sklearn default: 0.5.
    threshold: float = 0.5,
    # branching_factor: max number of CF sub-clusters per node.
    #   Controls tree fan-out.  sklearn default: 50.
    branching_factor: int = 50,
    # n_clusters: number of global clusters after the BIRCH tree is built.
    #   None → use raw sub-cluster centroids directly (no second-pass k-means).
    n_clusters: int = None,
    # score_percentile: percentile of per-point training distances used as
    #   the anomaly score threshold.  E.g. 95 → flag test points whose
    #   centroid distance is in the top 5% of training distances.
    score_percentile: float = 95.0,
    # n_init: fallback calibration size (rows) when inject_time is not given.
    n_init: int = 200,
    # ─────────────────────────────────────────────────────────────────────────
    calibration: dict = None,
    **kwargs,
) -> dict:
    """
    Fit BIRCH on normal-period data; flag test points by centroid distance.

    Parameters
    ----------
    data : pd.DataFrame
        Full windowed time series with 'time' column and metric columns.
    inject_time : float, optional
        Unix timestamp of the fault injection.  If given, rows before this
        timestamp are used as the calibration (normal) window.

    Returns
    -------
    dict with keys:
        ad_detected, ad_detected_time, ad_detected_steps
    """
    time_col = data["time"].values if "time" in data.columns else np.arange(len(data))
    metric_cols = [c for c in data.columns if c != "time"]

    if not metric_cols:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    # Supervised global calibration: per-column mean/std from training data.
    if calibration:
        col_stats = calibration.get("col_stats", {})
        cal_cols = [c for c in metric_cols if c in col_stats]
        if not cal_cols:
            return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}
        X = data[cal_cols].values.astype(float)
        means = np.array([col_stats[c]["mean"] for c in cal_cols])
        stds  = np.array([col_stats[c]["std"]  for c in cal_cols])
        cal_end = max(5, len(X) // 2)
        X_train_s = (X[:cal_end] - means) / stds
        X_test_s  = (X[cal_end:] - means) / stds
    else:
        # Build feature matrix
        X = data[metric_cols].values.astype(float)

        # Split calibration / detection window
        if inject_time is not None:
            cal_mask = data["time"].values < inject_time
            cal_end = int(np.sum(cal_mask))
        else:
            cal_end = min(n_init, len(X) // 2)

        if cal_end < 5:
            cal_end = len(X) // 2

        _scaler = StandardScaler().fit(X[:cal_end])
        X_train_s = _scaler.transform(X[:cal_end])
        X_test_s  = _scaler.transform(X[cal_end:])

    X_train = X[:cal_end]
    X_test  = X[cal_end:]

    if len(X_train) < 5 or len(X_test) == 0:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    # Fit BIRCH
    model = Birch(threshold=threshold, branching_factor=branching_factor, n_clusters=n_clusters)
    model.fit(X_train_s)

    # Centroids of the final sub-clusters
    centroids = model.subcluster_centers_  # (n_clusters, n_features)

    def _min_centroid_dist(pts: np.ndarray) -> np.ndarray:
        """Min distance from each point to the nearest centroid."""
        # pts: (N, D)
        dists = np.sqrt(((pts[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
        return dists.min(axis=1)

    train_scores = _min_centroid_dist(X_train_s)
    test_scores = _min_centroid_dist(X_test_s)

    # Anomaly threshold: percentile of training distances
    score_threshold = float(np.percentile(train_scores, score_percentile))

    first_flag_step = None
    for offset, score in enumerate(test_scores):
        if score > score_threshold:
            first_flag_step = cal_end + offset
            break

    if first_flag_step is None:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    return {
        "ad_detected": True,
        "ad_detected_time": float(time_col[first_flag_step]),
        "ad_detected_steps": int(first_flag_step),
    }
