import warnings

warnings.filterwarnings("ignore")


def pdiagnose(
    data,
    inject_time=None,
    dataset=None,
    anomalies=None,
    sli=None,
    **kwargs,
):
    """Metric-based anomaly scoring used by the original RCAEval adapter.

    Score each service by counting metric readings in the anomalous window
    that exceed the normal-window mean plus three standard deviations.
    """
    from rca_eval.io.time_series import preprocess

    ALPHA = 5

    if anomalies is None:
        normal_df = data[data["time"] < inject_time]
        anomal_df = data[data["time"] >= inject_time]
    else:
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

    intersects = [c for c in normal_df.columns if c in anomal_df.columns]
    normal_df = normal_df[intersects]
    anomal_df = anomal_df[intersects]

    metric_slo = {
        col: (normal_df[col].mean(), normal_df[col].std())
        for col in normal_df.columns
    }

    metric_q = {}
    for col, (mean, std) in metric_slo.items():
        threshold = mean + 3 * std
        metric_q[col] = int((anomal_df[col] >= threshold).sum())

    service_scores = {}
    for col, count in metric_q.items():
        parts = col.split("_")
        svc = parts[0] if len(parts) >= 2 else col
        service_scores[svc] = service_scores.get(svc, 0) + ALPHA * count

    ranks = sorted(
        service_scores.keys(), key=lambda s: service_scores[s], reverse=True
    )
    return {"ranks": ranks}
