"""RCABench (absolute_anomaly) adapter.

Converts the per-case OpenTelemetry exports of the RCABench TrainTicket
benchmark into the SplitRCA case contract:

    <processed_dir>/RCABENCH/RCABENCH-AA/<fault_type>/<case>/sequence.h5
    <processed_dir>/RCABENCH/RCABENCH-AA/<fault_type>/<case>/trace_edges.parquet
    <processed_dir>/RCABENCH/RCABENCH-AA/dataset_manifest.json
    <processed_dir>/RCABENCH/RCABENCH-AA/topology_edges.csv

Source layout (one directory per injection):
    env.json, injection.json, {normal,abnormal}_{metrics,metrics_sum,
    metrics_histogram,traces,logs}.parquet, .finished, optional .invalid

Every case has 240 s of normal data followed by the fault window. Several
TrainTicket deployments (namespaces ts0..ts9) share one cluster and export
into the same files, so every metric row is kept only when its
k8s namespace equals the case's NAMESPACE.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from preprocess.aiops2020 import TRACE_FEATURES
from preprocess.traces import prep_trace_tt_ob
from utils.h5_io import save_sequence_h5

DATASET_NAME = "RCABENCH-AA"
PHASE_NAME = "RCABENCH"
SOURCE_DIRNAME = "rcabench-absolute_anomaly"
INPUT_FREQ = "5s"
STEP_SECONDS = 5
NORMAL_SECONDS = 240
# The shortest abnormal window among the valid cases is 228 s; every case is
# cut to the same 225 s so all sequences have one shape.
FAULT_SECONDS = 225
NORMAL_STEPS = NORMAL_SECONDS // STEP_SECONDS
FAULT_STEPS = FAULT_SECONDS // STEP_SECONDS
SEQUENCE_STEPS = NORMAL_STEPS + FAULT_STEPS
# Causal forward fill across export gaps (series report every 5-60 s).
FFILL_LIMIT_STEPS = 12
MIN_TRACE_BINS_PER_CLASS = 10
SPLIT_FRACTIONS = (0.4, 0.3)  # train, validation; test gets the remainder

# 46 TrainTicket services plus their two stateful dependencies. Rows of the
# load generator and of cluster-level exporters are not nodes.
NODES = (
    "mysql",
    "rabbitmq",
    "ts-admin-basic-info-service",
    "ts-admin-order-service",
    "ts-admin-route-service",
    "ts-admin-travel-service",
    "ts-admin-user-service",
    "ts-assurance-service",
    "ts-auth-service",
    "ts-avatar-service",
    "ts-basic-service",
    "ts-cancel-service",
    "ts-config-service",
    "ts-consign-price-service",
    "ts-consign-service",
    "ts-contacts-service",
    "ts-delivery-service",
    "ts-execute-service",
    "ts-food-delivery-service",
    "ts-food-service",
    "ts-gateway-service",
    "ts-inside-payment-service",
    "ts-news-service",
    "ts-notification-service",
    "ts-order-other-service",
    "ts-order-service",
    "ts-payment-service",
    "ts-preserve-other-service",
    "ts-preserve-service",
    "ts-price-service",
    "ts-rebook-service",
    "ts-route-plan-service",
    "ts-route-service",
    "ts-seat-service",
    "ts-security-service",
    "ts-station-food-service",
    "ts-station-service",
    "ts-ticket-office-service",
    "ts-train-food-service",
    "ts-train-service",
    "ts-travel-plan-service",
    "ts-travel-service",
    "ts-travel2-service",
    "ts-ui-dashboard",
    "ts-user-service",
    "ts-verification-code-service",
    "ts-voucher-service",
    "ts-wait-order-service",
)

# injection.json "fault_type" -> slug (names follow the chaos engine's fault kinds).
FAULT_TYPES = {
    0: "pod-kill",
    1: "pod-failure",
    2: "container-kill",
    5: "http-request-abort",
    6: "http-response-abort",
    7: "http-request-delay",
    8: "http-response-delay",
    9: "http-response-replace-body",
    10: "http-response-patch-body",
    11: "http-request-replace-path",
    12: "http-request-replace-method",
    13: "http-response-replace-code",
    15: "dns-error",
    16: "time-skew",
    17: "network-delay",
    18: "network-loss",
    20: "network-corrupt",
    21: "network-bandwidth",
    22: "network-partition",
    23: "jvm-latency",
    24: "jvm-return",
    25: "jvm-exception",
    27: "jvm-cpu-stress",
    28: "jvm-memory-stress",
    29: "jvm-mysql-latency",
}

# --- Metric feature axis -----------------------------------------------------
# Gauges (normal_metrics): mean per 5 s bin.
GAUGE_METRICS = (
    "container.cpu.usage",
    "container.filesystem.usage",
    "container.memory.available",
    "container.memory.major_page_faults",
    "container.memory.page_faults",
    "container.memory.rss",
    "container.memory.usage",
    "container.memory.working_set",
    "jvm.cpu.recent_utilization",
    "jvm.system.cpu.load_1m",
    "jvm.system.cpu.utilization",
    "k8s.container.ready",
    "k8s.container.restarts",
    "k8s.deployment.available",
    "k8s.pod.cpu.node.utilization",
    "k8s.pod.cpu.usage",
    "k8s.pod.cpu_limit_utilization",
    "k8s.pod.filesystem.usage",
    "k8s.pod.memory.available",
    "k8s.pod.memory.major_page_faults",
    "k8s.pod.memory.node.utilization",
    "k8s.pod.memory.page_faults",
    "k8s.pod.memory.rss",
    "k8s.pod.memory.usage",
    "k8s.pod.memory.working_set",
    "k8s.pod.memory_limit_utilization",
    "k8s.pod.phase",
    "k8s.replicaset.available",
    "k8s.statefulset.current_pods",
    "k8s.statefulset.ready_pods",
    "queueSize",
)
# Static configuration or values derivable from another kept metric.
EXCLUDED_GAUGE_METRICS = frozenset(
    {
        "container.filesystem.available",
        "container.filesystem.capacity",
        "k8s.container.cpu_limit",
        "k8s.container.cpu_request",
        "k8s.container.memory_limit",
        "k8s.container.memory_request",
        "k8s.deployment.desired",
        "k8s.namespace.phase",
        "k8s.pod.filesystem.available",
        "k8s.pod.filesystem.capacity",
        "k8s.replicaset.desired",
        "k8s.statefulset.desired_pods",
        "k8s.statefulset.updated_pods",
        "hubble_http_request_duration_p50_seconds",
        "hubble_http_request_duration_p90_seconds",
        "hubble_http_request_duration_p95_seconds",
        "hubble_http_request_duration_p99_seconds",
    }
)
# Monotonic counters (normal_metrics_sum): per-second increase rate. The export
# drops some attributes (e.g. network direction), so rows sharing a pod and a
# timestamp are summed first; that sum is monotonic per pod.
COUNTER_METRICS = (
    "container.cpu.time",
    "db.client.connections.timeouts",
    "k8s.pod.cpu.time",
    "k8s.pod.network.errors",
    "k8s.pod.network.io",
)
# Up-down sums (normal_metrics_sum) that behave as gauges.
SUM_GAUGE_METRICS = (
    "db.client.connections.pending_requests",
    "db.client.connections.usage",
    "jvm.class.count",
    "jvm.memory.committed",
    "jvm.memory.used",
    "jvm.memory.used_after_last_gc",
    "jvm.thread.count",
)
# Static, inconsistent after attribute loss (jvm.cpu.time, jvm.class.loaded),
# or telemetry-pipeline internals.
EXCLUDED_SUM_METRICS = frozenset(
    {
        "db.client.connections.idle.min",
        "db.client.connections.max",
        "jvm.buffer.count",
        "jvm.buffer.memory.limit",
        "jvm.buffer.memory.used",
        "jvm.class.loaded",
        "jvm.class.unloaded",
        "jvm.cpu.count",
        "jvm.cpu.time",
        "jvm.memory.init",
        "jvm.memory.limit",
        "otlp.exporter.exported",
        "otlp.exporter.seen",
        "processedLogs",
        "processedSpans",
        "hubble_drop_total",
        "hubble_flows_processed_total",
        "hubble_http_requests_total",
        "hubble_icmp_total",
        "hubble_port_distribution_total",
        "hubble_tcp_flags_total",
    }
)
# Delta-temporality histograms: every export carries the count and sum of the
# interval since the previous export. Features: requests/s and mean duration.
HISTOGRAM_METRICS = (
    "db.client.connections.create_time",
    "db.client.connections.use_time",
    "db.client.connections.wait_time",
    "http.client.request.duration",
    "http.server.request.duration",
    "jvm.gc.duration",
)
EXCLUDED_HISTOGRAM_METRICS = frozenset({"hubble_http_request_duration_seconds"})
ERROR_LOG_LEVELS = frozenset({"ERROR", "SEVERE"})
LOG_FEATURES = ("log_volume", "log_volume_error")

METRIC_FEATURES = (
    list(GAUGE_METRICS)
    + [f"{m}.rate" for m in COUNTER_METRICS]
    + list(SUM_GAUGE_METRICS)
    + [f"{m}.{s}" for m in HISTOGRAM_METRICS for s in ("rate", "mean")]
)
FEATURE_NAMES = list(TRACE_FEATURES) + METRIC_FEATURES + list(LOG_FEATURES)


@dataclass(frozen=True)
class RCABenchCase:
    case_id: str
    source_dir: Path
    namespace: str
    fault_type_id: int
    fault_type: str
    ground_truth: tuple[str, ...]
    normal_start: int  # epoch seconds
    inject_time: int  # epoch seconds (ABNORMAL_START)

    @property
    def root_cause(self) -> str:
        # The injected service; a second entry is the network/HTTP peer.
        return self.ground_truth[0]


def load_case(source_dir: Path) -> RCABenchCase:
    """Parse and validate one case's metadata; raises on any inconsistency."""
    env = json.loads((source_dir / "env.json").read_text())
    injection = json.loads((source_dir / "injection.json").read_text())
    fault_type_id = int(injection["fault_type"])
    if fault_type_id not in FAULT_TYPES:
        raise ValueError(f"{source_dir.name}: unknown fault_type {fault_type_id}")
    ground_truth = tuple(injection["ground_truth"]["service"] or ())
    if not ground_truth:
        raise ValueError(f"{source_dir.name}: empty ground-truth service list")
    unknown = [s for s in ground_truth if s not in NODES]
    if unknown:
        raise ValueError(f"{source_dir.name}: ground truth outside node set: {unknown}")
    normal_start = int(env["NORMAL_START"])
    normal_end = int(env["NORMAL_END"])
    abnormal_start = int(env["ABNORMAL_START"])
    abnormal_end = int(env["ABNORMAL_END"])
    if normal_end - normal_start != NORMAL_SECONDS:
        raise ValueError(f"{source_dir.name}: normal window is {normal_end - normal_start}s")
    if normal_end != abnormal_start:
        raise ValueError(f"{source_dir.name}: gap between normal and abnormal windows")
    if abnormal_end - abnormal_start < FAULT_SECONDS:
        raise ValueError(
            f"{source_dir.name}: abnormal window {abnormal_end - abnormal_start}s "
            f"< {FAULT_SECONDS}s"
        )
    return RCABenchCase(
        case_id=source_dir.name,
        source_dir=source_dir,
        namespace=str(env["NAMESPACE"]),
        fault_type_id=fault_type_id,
        fault_type=FAULT_TYPES[fault_type_id],
        ground_truth=ground_truth,
        normal_start=normal_start,
        inject_time=abnormal_start,
    )


def _read_both(case: RCABenchCase, kind: str, columns=None) -> pd.DataFrame:
    parts = [
        pd.read_parquet(case.source_dir / f"{part}_{kind}.parquet", columns=columns)
        for part in ("normal", "abnormal")
    ]
    return pd.concat(parts, ignore_index=True)


def _owner_from_name(name, strip_counts) -> str | None:
    """Workload of a pod/replicaset name: drop 1-2 trailing hash tokens."""
    if not isinstance(name, str) or not name:
        return None
    parts = name.split("-")
    for k in strip_counts:
        if len(parts) > k and "-".join(parts[:-k]) in NODES:
            return "-".join(parts[:-k])
    return None


def _resolve_service(frame: pd.DataFrame) -> pd.Series:
    """Node of each metric row.

    Pod-state metrics (k8s.pod.phase, k8s.container.ready/restarts,
    k8s.replicaset.available) arrive with an empty service_name; their owner
    is recovered from the container name, or from the pod name
    (<deployment>-<rs-hash>-<pod-hash> or <statefulset>-<ordinal>), or from the
    replicaset name (<deployment>-<rs-hash>).
    """
    service = frame["service_name"].where(frame["service_name"].isin(NODES))
    missing = service.isna()
    if not missing.any():
        return service
    sub = frame.loc[missing]
    by_container = sub["attr.k8s.container.name"].where(
        sub["attr.k8s.container.name"].isin(NODES)
    )
    by_pod = sub["attr.k8s.pod.name"].map(lambda n: _owner_from_name(n, (2, 1)))
    by_replicaset = sub["attr.k8s.replicaset.name"].map(lambda n: _owner_from_name(n, (1,)))
    resolved = by_container.fillna(by_pod).fillna(by_replicaset)
    service.loc[missing] = resolved
    return service


def _own_rows(
    frame: pd.DataFrame, case: RCABenchCase, declared, excluded, label, resolve_owner: bool
):
    frame = frame[frame["attr.k8s.namespace.name"] == case.namespace]
    if resolve_owner:
        frame = frame.assign(service_name=_resolve_service(frame))
    unknown = set(frame["metric"].unique()) - set(declared) - set(excluded)
    if unknown:
        raise ValueError(f"{case.case_id}: undeclared {label} metrics {sorted(unknown)}")
    frame = frame[frame["metric"].isin(declared) & frame["service_name"].isin(NODES)]
    rel = (frame["time"].astype("int64") / 1e9) - case.normal_start
    frame = frame.assign(rel=rel, bin=np.floor(rel / STEP_SECONDS).astype(int))
    return frame[(frame["bin"] >= 0) & (frame["bin"] < SEQUENCE_STEPS)]


def _pod_key(frame: pd.DataFrame) -> pd.Series:
    return frame["attr.k8s.pod.name"].fillna("")


def _gauge_bins(frame: pd.DataFrame, value: str = "value") -> pd.DataFrame:
    """[service, metric, bin] -> mean over pods of the per-pod bin mean."""
    frame = frame.assign(pod=_pod_key(frame))
    # Rows collapsed by attribute loss share (pod, time): sum them.
    per_time = frame.groupby(["service_name", "metric", "pod", "rel", "bin"], sort=False)[
        value
    ].sum()
    per_pod = per_time.groupby(level=["service_name", "metric", "pod", "bin"]).mean()
    return per_pod.groupby(level=["service_name", "metric", "bin"]).mean().rename("v").reset_index()


def _counter_bins(frame: pd.DataFrame) -> pd.DataFrame:
    """[service, metric, bin] -> summed per-second increase over the pods."""
    frame = frame.assign(pod=_pod_key(frame))
    per_time = (
        frame.groupby(["service_name", "metric", "pod", "rel", "bin"], sort=False)["value"]
        .sum()
        .reset_index()
        .sort_values("rel")
    )
    g = per_time.groupby(["service_name", "metric", "pod"], sort=False)
    dv = g["value"].diff()
    dt = g["rel"].diff()
    rate = dv / dt
    # A decrease is a counter reset (e.g. a restarted container): no rate.
    per_time["v"] = rate.where((dv >= 0) & (dt > 0))
    per_time = per_time.dropna(subset=["v"])
    per_pod = per_time.groupby(["service_name", "metric", "pod", "bin"])["v"].mean()
    out = per_pod.groupby(level=["service_name", "metric", "bin"]).sum().reset_index()
    out["metric"] = out["metric"] + ".rate"
    return out


def _histogram_bins(frame: pd.DataFrame) -> pd.DataFrame:
    """Delta histograms -> requests/s and mean duration per [service, metric, bin]."""
    per_time = (
        frame.groupby(["service_name", "metric", "rel", "bin"], sort=False)[["count", "sum"]]
        .sum()
        .reset_index()
        .sort_values("rel")
    )
    dt = per_time.groupby(["service_name", "metric"], sort=False)["rel"].diff()
    per_time["rate"] = (per_time["count"] / dt).where(dt > 0)
    per_time["mean"] = (per_time["sum"] / per_time["count"]).where(per_time["count"] > 0)
    rows = []
    for stat in ("rate", "mean"):
        part = per_time.dropna(subset=[stat])
        agg = part.groupby(["service_name", "metric", "bin"])[stat].mean().rename("v").reset_index()
        agg["metric"] = agg["metric"] + f".{stat}"
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def _fill_axis(values: pd.DataFrame, features: list[str]):
    """Long [service, metric, bin, v] -> x [T, N, F] and mask [N, F].

    A node/feature is available when it was observed during the normal window.
    Gaps are forward-filled causally up to FFILL_LIMIT_STEPS; a leading gap is
    filled with the first observation; anything still missing (e.g. a killed
    pod that stopped reporting) is 0.
    """
    x = np.zeros((SEQUENCE_STEPS, len(NODES), len(features)), dtype=np.float32)
    mask = np.zeros((len(NODES), len(features)), dtype=bool)
    node_idx = {n: i for i, n in enumerate(NODES)}
    feat_idx = {f: i for i, f in enumerate(features)}
    for (service, metric), grp in values.groupby(["service_name", "metric"], sort=False):
        series = pd.Series(np.nan, index=range(SEQUENCE_STEPS))
        series.loc[grp["bin"].to_numpy()] = grp["v"].to_numpy()
        first_valid = series.first_valid_index()
        if first_valid is None or first_valid >= NORMAL_STEPS:
            continue
        series = series.ffill(limit=FFILL_LIMIT_STEPS)
        series.iloc[:first_valid] = series.iloc[first_valid]
        x[:, node_idx[service], feat_idx[metric]] = series.fillna(0.0).to_numpy(dtype=np.float32)
        mask[node_idx[service], feat_idx[metric]] = True
    return x, mask


def _metric_tensor(case: RCABenchCase):
    cols = ["time", "metric", "value", "service_name", "attr.k8s.namespace.name", "attr.k8s.pod.name"]
    owner_cols = ["attr.k8s.container.name", "attr.k8s.replicaset.name"]
    gauges = _own_rows(
        _read_both(case, "metrics", cols + owner_cols),
        case,
        GAUGE_METRICS,
        EXCLUDED_GAUGE_METRICS,
        "gauge",
        resolve_owner=True,
    )
    sums = _own_rows(
        _read_both(case, "metrics_sum", cols + owner_cols),
        case,
        COUNTER_METRICS + SUM_GAUGE_METRICS,
        EXCLUDED_SUM_METRICS,
        "sum",
        resolve_owner=True,
    )
    hist_cols = ["time", "metric", "count", "sum", "service_name", "attr.k8s.namespace.name"]
    hists = _own_rows(
        _read_both(case, "metrics_histogram", hist_cols),
        case,
        HISTOGRAM_METRICS,
        EXCLUDED_HISTOGRAM_METRICS,
        "histogram",
        resolve_owner=False,
    )
    values = pd.concat(
        [
            _gauge_bins(gauges),
            _counter_bins(sums[sums["metric"].isin(COUNTER_METRICS)]),
            _gauge_bins(sums[sums["metric"].isin(SUM_GAUGE_METRICS)]),
            _histogram_bins(hists),
        ],
        ignore_index=True,
    )
    return _fill_axis(values, METRIC_FEATURES)


def _log_tensor(case: RCABenchCase):
    logs = _read_both(case, "logs", ["time", "level", "service_name"])
    logs = logs[logs["service_name"].isin(NODES)]
    rel = (logs["time"].astype("int64") / 1e9) - case.normal_start
    logs = logs.assign(bin=np.floor(rel / STEP_SECONDS).astype(int))
    logs = logs[(logs["bin"] >= 0) & (logs["bin"] < SEQUENCE_STEPS)]
    x = np.zeros((SEQUENCE_STEPS, len(NODES), len(LOG_FEATURES)), dtype=np.float32)
    mask = np.zeros((len(NODES), len(LOG_FEATURES)), dtype=bool)
    node_idx = {n: i for i, n in enumerate(NODES)}
    is_err = logs["level"].isin(ERROR_LOG_LEVELS)
    for feat, frame in ((0, logs), (1, logs[is_err])):
        counts = frame.groupby(["service_name", "bin"]).size()
        for (service, b), n in counts.items():
            x[b, node_idx[service], feat] = n
    # A service that logs during the normal window has both log features; a
    # silent step is a genuine zero count.
    normal_services = logs.loc[logs["bin"] < NORMAL_STEPS, "service_name"].unique()
    for service in normal_services:
        mask[node_idx[service], :] = True
    return x, mask


def _trace_tensor(case: RCABenchCase):
    cols = ["time", "trace_id", "span_id", "parent_span_id", "service_name", "duration",
            "attr.status_code"]
    frame = _read_both(case, "traces", cols)
    frame = frame[frame["service_name"].isin(NODES)].rename(
        columns={
            "trace_id": "traceID",
            "span_id": "spanID",
            "parent_span_id": "parentSpanID",
            "service_name": "serviceName",
            "attr.status_code": "statusCode",
        }
    )
    frame["parentSpanID"] = frame["parentSpanID"].replace("", np.nan)
    # A few exported spans name themselves as parent; such a link is not a
    # call and would make every parent-chain walk loop forever.
    self_parent = frame["parentSpanID"] == frame["spanID"]
    if self_parent.any():
        warnings.warn(
            f"{case.case_id}: removing {int(self_parent.sum())} self-parent span link(s)",
            RuntimeWarning,
        )
        frame.loc[self_parent, "parentSpanID"] = np.nan
    frame["duration"] = frame["duration"].astype(float) / 1e6  # ns -> ms
    rel = (frame["time"].astype("int64") / 1e9) - case.normal_start
    buckets = np.floor(rel / STEP_SECONDS).astype(int)
    keep = (buckets >= 0) & (buckets < SEQUENCE_STEPS)
    frame, rel, buckets = frame[keep].copy(), rel[keep], buckets[keep]
    observed = set(buckets.tolist())
    normal_bins = sum(b < NORMAL_STEPS for b in observed)
    fault_bins = sum(b >= NORMAL_STEPS for b in observed)
    if normal_bins < MIN_TRACE_BINS_PER_CLASS or fault_bins < MIN_TRACE_BINS_PER_CLASS:
        raise ValueError(
            f"{case.case_id}: insufficient trace coverage; normal_bins={normal_bins}, "
            f"fault_bins={fault_bins}"
        )
    origin = pd.Timestamp("2000-01-01", tz="UTC")
    frame["datetime"] = origin + pd.to_timedelta(buckets * STEP_SECONDS, unit="s")
    wide, _ = prep_trace_tt_ob(frame.copy(), input_freq=INPUT_FREQ, smooth_span=5)
    index = pd.date_range(origin, periods=SEQUENCE_STEPS, freq=INPUT_FREQ)
    wide = wide.reindex(index).fillna(0.0)
    x = np.zeros((SEQUENCE_STEPS, len(NODES), len(TRACE_FEATURES)), dtype=np.float32)
    mask = np.zeros((len(NODES), len(TRACE_FEATURES)), dtype=bool)
    for n_idx, node in enumerate(NODES):
        for f_idx, feature in enumerate(TRACE_FEATURES):
            column = f"{node}_{feature}"
            if column in wide.columns:
                x[:, n_idx, f_idx] = wide[column].to_numpy(dtype=np.float32)
                mask[n_idx, f_idx] = True

    # Per-call edges: a span whose parent belongs to another service is a call
    # parent-service -> span-service; its latency is the parent (client) span's.
    spans = frame.drop_duplicates("spanID").set_index("spanID")
    children = frame.assign(
        caller=frame["parentSpanID"].map(spans["serviceName"]),
        lat=frame["parentSpanID"].map(spans["duration"]),
        t=(frame["time"].astype("int64") / 1e9) - case.inject_time,
    )
    children = children[
        children["caller"].notna() & (children["caller"] != children["serviceName"])
    ]
    fan_out = children.groupby("parentSpanID")["spanID"].transform("size")
    if (fan_out > 1).any():
        warnings.warn(
            f"{case.case_id}: dropping {int((fan_out > 1).sum())} cross-service "
            "children sharing one parent span (ambiguous latency)",
            RuntimeWarning,
        )
        children = children[fan_out == 1]
    edges = children.assign(callee=children["serviceName"], kind="call")[
        ["t", "caller", "callee", "kind", "lat"]
    ].dropna()
    if edges.empty:
        raise ValueError(f"{case.case_id}: no resolved cross-service trace edges")
    return x, mask, edges.sort_values(["t", "caller", "callee"], ignore_index=True)


def build_case(case: RCABenchCase):
    """Return (x [T, N, F], mask [N, F], edges) for one case."""
    trace_x, trace_mask, edges = _trace_tensor(case)
    metric_x, metric_mask = _metric_tensor(case)
    log_x, log_mask = _log_tensor(case)
    x = np.concatenate([trace_x, metric_x, log_x], axis=2)
    mask = np.concatenate([trace_mask, metric_mask, log_mask], axis=1)
    expected = (SEQUENCE_STEPS, len(NODES), len(FEATURE_NAMES))
    if x.shape != expected:
        raise ValueError(f"{case.case_id}: x shape {x.shape} != {expected}")
    if not np.isfinite(x).all():
        raise ValueError(f"{case.case_id}: non-finite features")
    root = NODES.index(case.root_cause)
    if not mask[root].any():
        raise ValueError(f"{case.case_id}: root cause {case.root_cause} has no features")
    return x, mask, edges


def _write_case(output_root: Path, case: RCABenchCase, overwrite: bool):
    case_dir = output_root / case.fault_type / case.case_id
    if case_dir.exists() and not overwrite:
        raise FileExistsError(f"RCABench output exists for {case.case_id}; pass --overwrite")
    x, mask, edges = build_case(case)
    timestamps = case.normal_start + np.arange(SEQUENCE_STEPS) * STEP_SECONDS
    labels = np.concatenate(
        [np.zeros(NORMAL_STEPS, dtype=np.int8), np.ones(FAULT_STEPS, dtype=np.int8)]
    )
    node_info = {node: [idx, 1.0] for idx, node in enumerate(NODES)}
    x_tensor = torch.from_numpy(x)
    mask_tensor = torch.from_numpy(mask)
    samples = [
        {
            "x": x_tensor[i],
            "label": int(labels[i]),
            "timestamp": float(timestamps[i]),
            "root_cause": case.root_cause,
            "fault_type": case.fault_type,
            "experiment": case.fault_type,
            "run": case.case_id,
            "node_info": node_info,
            "feature_names": FEATURE_NAMES,
            "node_feature_mask": mask_tensor,
        }
        for i in range(SEQUENCE_STEPS)
    ]
    case_dir.mkdir(parents=True, exist_ok=True)
    seq_tmp = case_dir / "sequence.h5.tmp"
    edge_tmp = case_dir / "trace_edges.parquet.tmp"
    save_sequence_h5(samples, seq_tmp)
    edges.to_parquet(edge_tmp, index=False)
    seq_tmp.replace(case_dir / "sequence.h5")
    edge_tmp.replace(case_dir / "trace_edges.parquet")
    return set(edges[["caller", "callee", "kind"]].itertuples(index=False, name=None))


def _process(job):
    output_root, case, overwrite = job
    try:
        return case.case_id, _write_case(output_root, case, overwrite), None
    except ValueError as exc:
        return case.case_id, None, str(exc)


def assign_splits(cases: list[RCABenchCase], start_times: dict[str, str]) -> dict[str, str]:
    """Chronological split within each fault type (40/30/30 by injection time).

    A fault type with fewer than 3 cases cannot populate three splits and is
    placed entirely in train.
    """
    splits = {}
    by_type: dict[str, list[RCABenchCase]] = {}
    for case in cases:
        by_type.setdefault(case.fault_type, []).append(case)
    for fault_type, group in sorted(by_type.items()):
        group = sorted(group, key=lambda c: (start_times[c.case_id], c.case_id))
        n = len(group)
        if n < 3:
            n_train, n_val = n, 0
        else:
            n_train = max(1, round(SPLIT_FRACTIONS[0] * n))
            n_val = max(1, round(SPLIT_FRACTIONS[1] * n))
            if n_train + n_val >= n:
                n_val = n - n_train - 1
        for i, case in enumerate(group):
            splits[case.case_id] = (
                "train" if i < n_train else "validation" if i < n_train + n_val else "test"
            )
    return splits


def preprocess_rcabench(
    datapath: Path,
    processed_dir: Path,
    case_ids: list[str] | None,
    overwrite: bool,
    num_workers: int,
) -> Path:
    source_root = Path(datapath) / SOURCE_DIRNAME
    if not source_root.is_dir():
        raise NotADirectoryError(f"RCABench source directory not found: {source_root}")
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")
    case_dirs = sorted(p for p in source_root.iterdir() if p.is_dir())
    if case_ids is not None:
        known = {p.name for p in case_dirs}
        unknown = sorted(set(case_ids) - known)
        if unknown:
            raise ValueError(f"Unknown RCABench case IDs: {unknown}")
        case_dirs = [p for p in case_dirs if p.name in set(case_ids)]

    rejected = []
    cases = []
    start_times = {}
    for path in case_dirs:
        if (path / ".invalid").exists():
            rejected.append({"case": path.name, "stage": "source", "reason": "marked .invalid"})
            continue
        if not (path / ".finished").exists():
            rejected.append({"case": path.name, "stage": "source", "reason": "no .finished marker"})
            continue
        try:
            case = load_case(path)
        except ValueError as exc:
            rejected.append({"case": path.name, "stage": "metadata", "reason": str(exc)})
            continue
        cases.append(case)
        start_times[case.case_id] = json.loads((path / "injection.json").read_text())["start_time"]
    if not cases:
        raise ValueError("RCABench selection produced no valid cases")

    output_root = Path(processed_dir) / PHASE_NAME / DATASET_NAME
    output_root.mkdir(parents=True, exist_ok=True)
    jobs = [(output_root, case, overwrite) for case in cases]
    topology: set[tuple[str, str, str]] = set()
    written = set()
    with Pool(num_workers) as pool:
        for i, (case_id, edges, error) in enumerate(pool.imap_unordered(_process, jobs), 1):
            if error is not None:
                rejected.append({"case": case_id, "stage": "features", "reason": error})
            else:
                topology |= edges
                written.add(case_id)
            if i % 50 == 0 or i == len(jobs):
                print(f"RCABench: {i}/{len(jobs)} cases processed ({len(written)} written)")
    if not written:
        raise ValueError("RCABench preprocessing wrote no cases")
    written_cases = [c for c in cases if c.case_id in written]
    splits = assign_splits(written_cases, start_times)

    pd.DataFrame(rejected, columns=["case", "stage", "reason"]).to_csv(
        output_root / "rejected_cases.csv", index=False
    )
    pd.DataFrame(sorted(topology), columns=["caller", "callee", "kind"]).to_csv(
        output_root / "topology_edges.csv", index=False
    )
    manifest = {
        "format_version": 1,
        "dataset": DATASET_NAME,
        "source": SOURCE_DIRNAME,
        "input_freq": INPUT_FREQ,
        "window": {
            "normal_seconds": NORMAL_SECONDS,
            "fault_seconds": FAULT_SECONDS,
            "interval": f"[injection-{NORMAL_SECONDS}s,injection+{FAULT_SECONDS}s)",
        },
        "nodes": list(NODES),
        "feature_names": FEATURE_NAMES,
        "signals": {"metrics": True, "traces": True, "logs": True},
        "metric_rules": {
            "namespace_filter": "rows kept only when attr.k8s.namespace.name == case NAMESPACE",
            "gauges": list(GAUGE_METRICS) + list(SUM_GAUGE_METRICS),
            "counters_as_rate": list(COUNTER_METRICS),
            "delta_histograms_as_rate_and_mean": list(HISTOGRAM_METRICS),
            "excluded": sorted(
                EXCLUDED_GAUGE_METRICS | EXCLUDED_SUM_METRICS | EXCLUDED_HISTOGRAM_METRICS
            ),
            "fill": f"causal ffill limit {FFILL_LIMIT_STEPS} steps; leading gap = first "
            "observation; then 0; feature masked if unobserved in the normal window",
        },
        "fault_types": {str(k): v for k, v in FAULT_TYPES.items()},
        "split_rule": "chronological by injection start_time within each fault type, "
        "40/30/30; fault types with < 3 cases go to train",
        "root_cause_rule": "ground_truth.service[0] (the injected service)",
        "ground_truth": {c.case_id: list(c.ground_truth) for c in written_cases},
        "cases": [
            {
                "event_id": c.case_id,
                "root_cause": c.root_cause,
                "fault_type": c.fault_type,
                "inject_time": pd.Timestamp(c.inject_time, unit="s", tz="UTC").isoformat(),
                "split": splits[c.case_id],
            }
            for c in sorted(written_cases, key=lambda c: c.case_id)
        ],
        "topology": "topology_edges.csv",
        "trace_edges": "per-case trace_edges.parquet",
    }
    tmp = output_root / "dataset_manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(output_root / "dataset_manifest.json")
    print(f"RCABench: wrote {len(written)} cases, rejected {len(rejected)}")
    return output_root
