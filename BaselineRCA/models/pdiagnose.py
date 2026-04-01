import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import pandas as pd


# ─── Core PDiagnose algorithm ────────────────────────────────────────────────

def get_operation_slo(span_df):
    """Calculate mean and std of duration for each operation.

    Args:
        span_df: DataFrame with 'operation' and 'duration' columns.

    Returns:
        dict: {operation: {"mean": ..., "std": ...}}
    """
    operation_slo = {}
    for op in span_df["operation"].dropna().unique():
        mean = round(span_df[span_df["operation"] == op]["duration"].mean() / 1_000, 2)
        std  = round(span_df[span_df["operation"] == op]["duration"].std()  / 1_000, 2)
        operation_slo[op] = {"mean": mean, "std": std}
    return operation_slo


def pdiagnose(
    metric_df,
    log_df,
    inject_time,
    span_df=None,
    dataset=None,
    ALPHA=5,
    **kwargs,
):
    """PDiagnose root-cause analysis.

    Scores services by counting:
      1. Metric violations (> 3σ from normal mean) — weighted by ALPHA
      2. Log error mentions                         — weighted by ALPHA
      3. Trace duration violations (> 3σ from normal) — weighted by ALPHA
         (only when span_df is provided; skipped for SS datasets)

    Args:
        metric_df (pd.DataFrame): Wide-format per-second metrics with a 'time'
            column. Column names follow the pattern ``{service}_{metric}``.
        log_df (pd.DataFrame): Raw log rows with columns
            ``timestamp``, ``container_name``, ``message``.
        inject_time (int): Unix timestamp (seconds) of fault injection.
        span_df (pd.DataFrame | None): Raw span rows with columns
            ``startTime``, ``duration``, ``serviceName``, ``methodName``.
            Pass ``None`` for datasets without trace files (SS).
        dataset (str | None): Dataset tag – currently unused but kept for
            forward compatibility.
        ALPHA (int): Score multiplier applied to each signal.

    Returns:
        dict: ``{"ranks": [(service, score), ...]}`` sorted descending by score.
    """
    # ── 1. Metric scoring ──────────────────────────────────────────────────
    normal_metric = metric_df[metric_df["time"] < inject_time]
    anomal_metric = metric_df[metric_df["time"] >= inject_time]

    metric_cols = [c for c in metric_df.columns if c != "time"]

    # Build per-metric SLO from normal period
    metric_slo = {
        m: [normal_metric[m].mean(), normal_metric[m].std()]
        for m in metric_cols
    }

    # Count anomal rows exceeding 3σ
    metric_q = {}
    for m in metric_cols:
        mean, std = metric_slo[m]
        if std == 0 or np.isnan(std):
            metric_q[m] = 0
        else:
            metric_q[m] = int(
                (anomal_metric[m] >= mean + 3 * std).sum()
            )

    # ── 2. Build service dict ──────────────────────────────────────────────
    # Derive service names from metric column names: "{service}_{metric}"
    service_set = set()
    for col in metric_cols:
        parts = col.split("_")
        if len(parts) >= 2:
            # Everything before the last underscore is the service name
            service_set.add("_".join(parts[:-1]))

    service_dict = {s: 0 for s in service_set}

    # Add metric scores
    for col, count in metric_q.items():
        parts = col.split("_")
        if len(parts) >= 2:
            svc = "_".join(parts[:-1])
            if svc in service_dict:
                service_dict[svc] += ALPHA * count

    # ── 3. Log error scoring ───────────────────────────────────────────────
    if log_df is not None and len(log_df) > 0:
        # Logs may use microsecond timestamps; normalise to seconds for clarity
        # but the scoring is count-based so we don't need time filtering here
        log_q = {c: 0 for c in log_df["container_name"].dropna().unique()}
        for c in log_q:
            mask = (
                (log_df["container_name"] == c)
                & log_df["message"].str.contains("error|fail", case=False, na=False)
            )
            log_q[c] = int(mask.sum())

        for container, count in log_q.items():
            # container_name may exactly match a service, or be a prefix
            svc = container
            if svc in service_dict:
                service_dict[svc] += ALPHA * count
            else:
                # Try stripping trailing digits / version suffixes
                for s in service_dict:
                    if svc.startswith(s) or s.startswith(svc):
                        service_dict[s] += ALPHA * count
                        break

    # ── 4. Trace scoring (OB / TT only) ───────────────────────────────────
    if span_df is not None and len(span_df) > 0:
        inject_time_us = inject_time * 1_000_000      # seconds → microseconds

        # Ensure operation column exists
        if "operation" not in span_df.columns:
            span_df = span_df.copy()
            method = span_df.get("methodName", span_df.get("operationName", ""))
            span_df["operation"] = span_df["serviceName"].astype(str) + "_" + method.astype(str)

        # Fill any missing methodName from operationName
        if "methodName" in span_df.columns and "operationName" in span_df.columns:
            span_df = span_df.copy()
            span_df["methodName"] = span_df["methodName"].fillna(span_df["operationName"])
            span_df["operation"]  = span_df["serviceName"] + "_" + span_df["methodName"]

        normal_spans = span_df[
            span_df["startTime"] + span_df["duration"] < inject_time_us
        ]
        anomal_spans = span_df[
            span_df["startTime"] + span_df["duration"] >= inject_time_us
        ]

        if len(normal_spans) > 0 and len(anomal_spans) > 0:
            normal_slo = get_operation_slo(normal_spans)

            def _is_abnormal(row):
                op = row["operation"]
                if op not in normal_slo:
                    return False
                mean = normal_slo[op]["mean"]
                std  = normal_slo[op]["std"]
                if std == 0 or np.isnan(std):
                    return False
                return (row["duration"] / 1_000) >= mean + 3 * std

            anomal_spans = anomal_spans.copy()
            anomal_spans["abnormal"] = anomal_spans.apply(_is_abnormal, axis=1)

            trace_q = {s: 0 for s in anomal_spans["serviceName"].dropna().unique()}
            for svc in trace_q:
                trace_q[svc] = int(
                    anomal_spans[anomal_spans["serviceName"] == svc]["abnormal"].sum()
                )

            for svc, count in trace_q.items():
                # PDiagnose quirk: frontendservice → frontend
                key = svc
                if svc == "frontendservice":
                    key = "frontend"
                if key in service_dict:
                    service_dict[key] += ALPHA * count

    # ── 5. Rank and return ─────────────────────────────────────────────────
    rank_list = sorted(service_dict.items(), key=lambda x: x[1], reverse=True)
    ranks = [svc for svc, _ in rank_list]

    return {"ranks": ranks}


# ─── Legacy CLI entry point (kept for backward compat) ────────────────────────

def main():
    """Original hard-coded demo – reads files from ./data/mm-ob/..."""
    ALPHA = 5

    metric_df = pd.read_csv("./data/mm-ob/checkoutservice_cpu/1/simple_metrics.csv")
    log_df    = pd.read_csv("./data/mm-ob/checkoutservice_cpu/1/logs.csv")
    span_df   = pd.read_csv("./data/mm-ob/checkoutservice_cpu/1/traces.csv")
    span_df["methodName"] = span_df["methodName"].fillna(span_df["operationName"])
    span_df["operation"]  = span_df["serviceName"] + "_" + span_df["methodName"]

    with open("./data/mm-ob/checkoutservice_cpu/1/inject_time.txt") as f:
        inject_time = int(f.readline())

    result = pdiagnose(
        metric_df  = metric_df,
        log_df     = log_df,
        span_df    = span_df,
        inject_time = inject_time,
        ALPHA      = ALPHA,
    )
    print(result["ranks"][:10])


if __name__ == "__main__":
    main()