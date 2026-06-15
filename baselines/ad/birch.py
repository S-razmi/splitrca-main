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

    X_train = X[:cal_end]
    X_test = X[cal_end:]

    if len(X_train) < 5 or len(X_test) == 0:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    # Standardise (BIRCH distance is Euclidean; scale matters)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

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
