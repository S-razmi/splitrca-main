"""Recover per-step detector signals from the AD baseline implementations.

The baseline APIs return only the first alarm.  These adapters use the same
scoring rules and check their first alarm against the baseline API before a
result is saved.  UniBCP describes a changed regime after its single offline
changepoint, so its prediction is a step function.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import Birch
from sklearn.preprocessing import StandardScaler


def _first_alarm(alarm: np.ndarray) -> int | None:
    found = np.flatnonzero(alarm)
    return int(found[0]) if found.size else None


def detector_series(method: str, rows, config: dict, calibration: dict | None,
                    detect_from: int, baseline_modules: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (prediction, raw score, threshold) on the detector's input rows."""
    if "time" not in rows.columns:
        raise ValueError("detector input has no time column")
    n = len(rows)
    if not 0 < detect_from < n:
        raise ValueError(f"invalid detect_from={detect_from} for {n} rows")
    metric_cols = [col for col in rows if col != "time"]
    if not metric_cols:
        raise ValueError("detector input has no metric columns")

    score = np.full(n, np.nan, dtype=float)
    threshold = np.full(n, np.nan, dtype=float)
    alarm = np.zeros(n, dtype=bool)

    if method == "nsigma":
        k = float(config["k"])
        for col in metric_cols:
            values = rows[col].to_numpy(dtype=float)
            # Match the baseline's expanding mean/std (population std).
            for step in range(detect_from, n):
                past = values[:step]
                sigma = past.std()
                if sigma == 0:
                    continue
                z = abs(values[step] - past.mean()) / sigma
                if np.isnan(score[step]) or z > score[step]:
                    score[step] = z
        threshold[detect_from:] = k
        alarm[detect_from:] = score[detect_from:] > k

    elif method == "birch":
        cal_cols = ([col for col in metric_cols if col in calibration["col_stats"]]
                    if calibration is not None else metric_cols)
        if not cal_cols:
            raise ValueError("BIRCH has no metric columns with calibration statistics")
        x = rows[cal_cols].to_numpy(dtype=float)
        if calibration is not None:
            means = np.asarray([calibration["col_stats"][col]["mean"] for col in cal_cols])
            stds = np.asarray([calibration["col_stats"][col]["std"] for col in cal_cols])
            scaled = (x - means) / stds
        else:
            scaled = StandardScaler().fit(x[:detect_from]).transform(x)
        model = Birch(threshold=config["threshold"], branching_factor=50, n_clusters=None)
        model.fit(scaled[:detect_from])
        centers = model.subcluster_centers_

        def distances(values):
            return np.sqrt(((values[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)).min(axis=1)

        train_scores = distances(scaled[:detect_from])
        test_scores = distances(scaled[detect_from:])
        limit = float(np.percentile(train_scores, config["score_percentile"]))
        score[detect_from:] = test_scores
        threshold[detect_from:] = limit
        alarm[detect_from:] = test_scores > limit

    elif method == "ccm_tad":
        module = baseline_modules["ccm_tad"]
        if calibration is None:
            raise ValueError("CCM-TAD requires fold calibration")
        if (config["seq_len"], config["smooth"]) != (calibration["seq_len"], calibration["smooth"]):
            raise ValueError("CCM-TAD config does not match its calibration")
        import torch

        model = module._model(len(calibration["columns"]), calibration["clusterid"],
                              config["seq_len"], calibration["hp"])
        weights = {key: torch.tensor(value["values"]).reshape(value["shape"])
                   for key, value in calibration["state_dict"].items()}
        model.load_state_dict(weights)
        x = module._prepare(rows, calibration["columns"],
                            np.asarray(calibration["data_min"], dtype=np.float32),
                            np.asarray(calibration["data_range"], dtype=np.float32), config["smooth"])
        windows, targets = module._windows(x, config["seq_len"])
        errors = module._errors(model, windows, targets, calibration["hp"]["batch_size"])
        nominal = np.asarray(calibration["nominal_score"])
        if nominal.size == 0:
            raise ValueError("CCM-TAD calibration has no nominal scores")
        p = (len(nominal) - np.searchsorted(nominal, errors, side="right")) / len(nominal) + 1e-8
        running = module.cumsum_fast(np.log(config["alpha"] / p), 5)
        offset = config["seq_len"] - 1
        score[offset:] = running
        threshold[detect_from:] = config["h"]
        alarm[detect_from:] = score[detect_from:] >= config["h"]

    elif method == "unibcp":
        # An offline single changepoint is a regime estimate: all following
        # points belong to the changed segment. The baseline first alarm is
        # checked in the caller against this transition.
        module = baseline_modules["unibcp"]
        change = None
        for col in metric_cols:
            values = rows[col].to_numpy(dtype=float)
            sigma = values.std()
            if sigma == 0:
                continue
            normalized = (values - values.mean()) / sigma
            candidate = module._find_changepoint(
                normalized, 0.0, 0.001, 1.0, 1.0, config["min_segment"],
                detect_from, config["min_log_bf"])
            if candidate is not None and (change is None or candidate < change):
                change = candidate
        if change is not None:
            alarm[change:] = True
        # No scalar per-step score exists for the one-change model.

    else:
        raise ValueError(f"unsupported method {method!r}")

    return alarm.astype(np.int8), score, threshold


def assert_first_alarm_matches(prediction: np.ndarray, baseline_result: dict) -> None:
    actual = _first_alarm(prediction)
    reported = baseline_result["ad_detected_steps"]
    if actual != reported:
        raise RuntimeError(f"per-step first alarm {actual} differs from baseline {reported}")
