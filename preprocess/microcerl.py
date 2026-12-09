"""MicroCERL adapter (bookinfo / hipster / sock-shop chaos experiments).

Converts the MicroCERL cases into the SplitRCA case contract, one dataset per system:

    <processed_dir>/MICROCERL/<DATASET>/<service>_<fault>/<run>/sequence.h5
    <processed_dir>/MICROCERL/<DATASET>/<service>_<fault>/<run>/trace_edges.parquet
    <processed_dir>/MICROCERL/<DATASET>/<service>_<fault>/<run>/log_templates.parquet
    <processed_dir>/MICROCERL/<DATASET>/dataset_manifest.json
    <processed_dir>/MICROCERL/<DATASET>/log_template_map.parquet
    <processed_dir>/MICROCERL/<DATASET>/topology_edges.csv
    <processed_dir>/MICROCERL/<DATASET>/rejected_cases.csv

Source layout (data/microcerl):
    <system>_chaos/<service>/<service>_label[_total].txt   Chaos Mesh log, UTC+8
    <system>_chaos/<service>/<placement>_pod_..._<fault>_<N>/<namespace>/
        metrics/svc_metric.csv, trace/{normal,abnormal}.pkl, log/<pod>[_full].pkl

Every case records all namespaces of the cluster; only the namespace of the
faulted system is used. The window runs from the first metric sample to the
fault recovery, on a 5 s grid anchored at the injection second: steps before
the injection are labelled 0, steps of the active fault 1.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from preprocess.aiops2020 import TRACE_FEATURES
from preprocess.log_features import (
    LOG_FEATURES,
    TEMPLATE_MAP_FILE,
    fit_template_map,
    is_above_info,
    load_template_map,
    log_tensor as shared_log_tensor,
    message_heads,
    write_template_counts,
)
from preprocess.rcabench import MIN_TRACE_BINS_PER_CLASS
from preprocess.traces import prep_trace_tt_ob
from utils.h5_io import save_sequence_h5

PHASE_NAME = "MICROCERL"
SOURCE_DIRNAME = "microcerl"
INPUT_FREQ = "5s"
STEP_SECONDS = 5
LABEL_TZ = timezone(timedelta(hours=8))

# system folder -> (dataset name, namespace folder holding its telemetry)
SYSTEMS = {
    "bookinfo_chaos": ("MICROCERL-BOOKINFO", "bookinfo"),
    "hipster_chaos": ("MICROCERL-HIPSTER", "hipster"),
    "sock_shop_chaos": ("MICROCERL-SOCKSHOP", "cloud-sock-shop"),
}
# run-folder fault token -> (fault type slug, token used in the label file keys)
FAULT_TYPES = {
    "cpu": ("cpu-stress", "cpu_load"),
    "mem": ("memory-stress", "mem_load"),
    "net": ("network-delay", "net_latency"),
}
# bookinfo service folders that omit the version of their deployment name
FOLDER_TO_NODE = {
    "details": "details-v1",
    "productpage": "productpage-v1",
    "ratings": "ratings-v1",
}
# Static configuration (constant within every case).
EXCLUDED_METRICS = frozenset({"cpu_limit", "mem_limit"})
METRIC_FEATURES = (
    "cpu_usage",
    "fs_read",
    "fs_usage",
    "fs_write",
    "mem_usage",
    "mem_usage_rate",
    "net_receive",
    "net_trainsmit",  # spelled so in the source
)
FEATURE_NAMES = list(TRACE_FEATURES) + list(METRIC_FEATURES) + list(LOG_FEATURES)
# Trace endpoints that are not services of the system (load generator, ingress).
EXTERNAL_INSTANCE = "OTHER_NODE"
EXTERNAL_DEPLOYMENTS = frozenset({"istio-ingressgateway"})
SOCKSHOP_SUFFIX_RE = re.compile(r"(.+)-[a-z0-9]{5}")


@dataclass(frozen=True)
class MicroCERLCase:
    system: str
    service_folder: str
    run_dir: Path
    fault: str  # cpu | mem | net
    num: int
    inject_time: int  # epoch seconds
    recover_time: int  # epoch seconds

    @property
    def case_id(self) -> str:
        return f"{self.service_folder}_{self.fault}_{self.num}"

    @property
    def fault_type(self) -> str:
        return FAULT_TYPES[self.fault][0]

    @property
    def root_cause(self) -> str:
        return FOLDER_TO_NODE.get(self.service_folder, self.service_folder)

    @property
    def namespace(self) -> str:
        return SYSTEMS[self.system][1]


# --- Names -------------------------------------------------------------------


def metric_node(raw: str, system: str) -> str:
    """svc_metric.csv node name -> node; sock-shop deployments carry a random 5-char suffix."""
    if system != "sock_shop_chaos":
        return raw
    m = SOCKSHOP_SUFFIX_RE.fullmatch(raw)
    if m is None:
        raise ValueError(f"sock-shop deployment without suffix: {raw!r}")
    return m.group(1)


def pod_node(pod: str, system: str) -> str:
    """Pod name <deployment>-<rs-hash>-<pod-hash> -> node."""
    parts = pod.rsplit("-", 2)
    if len(parts) != 3:
        raise ValueError(f"unexpected pod name {pod!r}")
    if parts[0] in EXTERNAL_DEPLOYMENTS:
        return parts[0]
    return metric_node(parts[0], system)


def instance_node(instance: str, case: MicroCERLCase, nodes: set) -> str | None:
    """Trace instance '<pod>.<namespace>-<ip>' -> node, or None for an external caller."""
    if instance == EXTERNAL_INSTANCE:
        return None
    pod, rest = instance.split(".", 1)
    if rest.rsplit("-", 1)[0] != case.namespace:
        return None  # e.g. hipster2 frontend calling the hipster services
    node = pod_node(pod, case.system)
    if node in EXTERNAL_DEPLOYMENTS:
        return None
    if node not in nodes:
        raise ValueError(f"{case.case_id}: trace instance {instance!r} maps to unknown node {node!r}")
    return node


# --- All applications as candidates (MICROCERL-<SYSTEM>-ALL) -----------------
# The services of every namespace folder of a run (all folders but "node") are nodes, named "<namespace>/<service>";
# each namespace keeps its own naming rule (the 5-char suffix rule applies to cloud-sock-shop only).

ALL_SUFFIX = "-ALL"
SOCKSHOP_NAMESPACE = "cloud-sock-shop"


def run_namespaces(case: MicroCERLCase) -> list[str]:
    """Namespace folders of the run with a metrics/svc_metric.csv (one hipster2 folder has an empty metrics folder; it
    counts as not deployed in that run)."""
    return sorted(d.name for d in case.run_dir.iterdir()
                  if d.is_dir() and d.name != "node" and (d / "metrics" / "svc_metric.csv").is_file())


def ns_node(deployment: str, namespace: str) -> str:
    """Deployment of a namespace -> '<namespace>/<service>'."""
    if namespace == SOCKSHOP_NAMESPACE:
        m = SOCKSHOP_SUFFIX_RE.fullmatch(deployment)
        if m is None:
            raise ValueError(f"sock-shop deployment without suffix: {deployment!r}")
        deployment = m.group(1)
    return f"{namespace}/{deployment}"


def ns_pod_node(pod: str, namespace: str) -> str | None:
    """Pod <deployment>-<rs-hash>-<pod-hash> of a namespace -> node, or None for an external deployment."""
    parts = pod.rsplit("-", 2)
    if len(parts) != 3:
        raise ValueError(f"unexpected pod name {pod!r}")
    return None if parts[0] in EXTERNAL_DEPLOYMENTS else ns_node(parts[0], namespace)


def ns_instance_node(instance: str, namespaces: list[str], nodes: set, case_id: str) -> str | None:
    """Trace instance '<pod>.<namespace>-<ip>' -> node with the rule of its own namespace; None for an external caller
    or a namespace without a folder in the run (e.g. istio-system)."""
    if instance == EXTERNAL_INSTANCE:
        return None
    pod, rest = instance.split(".", 1)
    namespace = rest.rsplit("-", 1)[0]
    if namespace not in namespaces:
        return None
    node = ns_pod_node(pod, namespace)
    if node is not None and node not in nodes:
        raise ValueError(f"{case_id}: trace instance {instance!r} maps to unknown node {node!r}")
    return node


def find_nodes_all(cases: list[MicroCERLCase]) -> list[str]:
    """Union of the nodes of every namespace over all cases (svc_metric.csv headers only)."""
    nodes = set()
    for case in cases:
        for ns in run_namespaces(case):
            header = pd.read_csv(case.run_dir / ns / "metrics" / "svc_metric.csv", nrows=0)
            nodes |= {ns_node(c.split("&")[0], ns) for c in header.columns if "&" in c}
    return sorted(nodes)


def metric_tensor_all(case: MicroCERLCase, nodes: list[str]):
    """metric_tensor over every namespace, on the window of the faulty namespace. Another namespace with a missing step
    or a NaN value in the window has no metrics in this case (mask False); it is returned in `absent`."""
    steps = None
    x_parts, absent = {}, []
    for ns in run_namespaces(case):
        df = pd.read_csv(case.run_dir / ns / "metrics" / "svc_metric.csv", dtype=str)
        df = df[df["timestamp"] != "timestamp"]
        t = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S", utc=True).astype("int64") / 1e9
        if ns == case.namespace:
            start, steps = step_range(case, t.min())
        x_parts[ns] = (df, t)
    x = np.zeros((steps, len(nodes), len(METRIC_FEATURES)), dtype=np.float32)
    mask = np.zeros((len(nodes), len(METRIC_FEATURES)), dtype=bool)
    for ns, (df, t) in x_parts.items():
        bins = np.floor((t - case.inject_time) / STEP_SECONDS).astype(int) - start
        keep = (bins >= 0) & (bins < steps)
        d, b = df[keep], bins[keep]
        cols = {}
        for col in d.columns:
            if "&" not in col:
                continue
            raw, feat = col.split("&", 1)
            if feat in EXCLUDED_METRICS:
                continue
            if feat not in METRIC_FEATURES:
                raise ValueError(f"{case.case_id}: undeclared metric {feat!r} in {ns}")
            key = (ns_node(raw, ns), feat)
            if key in cols:
                raise ValueError(f"{case.case_id}: two deployments map to {key}")
            cols[key] = col
        values = d[list(cols.values())].apply(pd.to_numeric).groupby(b.to_numpy()).mean()
        bad = bool(set(range(steps)) - set(values.index)) or values.isna().any().any()
        if bad and ns == case.namespace:
            raise ValueError(f"{case.case_id}: incomplete metrics of the faulty namespace {ns}")
        if bad:
            absent.append(ns)
            continue
        for (node, feat), col in cols.items():
            n, f = nodes.index(node), METRIC_FEATURES.index(feat)
            x[:, n, f] = values[col].to_numpy()
            mask[n, f] = True
    mask[(x == 0).all(axis=(0, 2))] = False  # deployments without a running pod (all-zero columns)
    return x, mask, start, absent


def load_spans_all(case: MicroCERLCase, nodes: list[str]):
    """load_spans over the trace files of every namespace. A call seen in two namespaces' files (same trace id, caller
    and callee instance and timestamps) is kept once; calls between namespaces are kept."""
    node_set, namespaces = set(nodes), run_namespaces(case)
    spans, edges, seen = [], [], set()
    for ns in namespaces:
        for name in ("normal.pkl", "abnormal.pkl"):
            path = case.run_dir / ns / "trace" / name
            if not path.is_file():
                continue
            with open(path, "rb") as f:
                records = pickle.load(f) or []
            for r in records:
                tid, ts, lat, status = r["traceId"], r["timestamp"], r["latency"], r["http_status"]
                last_server = {}
                for i, (src_inst, dst_inst) in enumerate(r["call_instance"]):
                    key = (tid, src_inst, dst_inst, ts[2 * i], ts[2 * i + 1])
                    if key in seen:
                        continue
                    seen.add(key)
                    cid = "-".join(map(str, key))
                    caller = ns_instance_node(src_inst, namespaces, node_set, case.case_id)
                    callee = ns_instance_node(dst_inst, namespaces, node_set, case.case_id)
                    client_id = None
                    if caller is not None and ts[2 * i] > 0:
                        client_id = f"{cid}-c"
                        spans.append((tid, client_id, last_server.get(caller), caller, lat[2 * i] / 1e3, status[2 * i], ts[2 * i] / 1e6))
                        if callee is not None:
                            edges.append((ts[2 * i] / 1e6 - case.inject_time, caller, callee, "call", lat[2 * i] / 1e3,
                                          client_err(status[2 * i])))
                    if callee is not None and ts[2 * i + 1] > 0:
                        server_id = f"{cid}-s"
                        spans.append((tid, server_id, client_id, callee, lat[2 * i + 1] / 1e3, status[2 * i + 1], ts[2 * i + 1] / 1e6))
                        last_server[callee] = server_id
    spans = pd.DataFrame(spans, columns=["traceID", "spanID", "parentSpanID", "serviceName", "duration", "statusCode", "time"])
    edges = pd.DataFrame(edges, columns=["t", "caller", "callee", "kind", "lat", "err"])
    return spans, edges


def load_log_records_all(case: MicroCERLCase, nodes: list[str]) -> pd.DataFrame:
    """load_log_records over the log folders of every namespace (a namespace without a log folder has no logs)."""
    rows = []
    for ns in run_namespaces(case):
        for path in sorted((case.run_dir / ns / "log").glob("*.pkl")):
            node = ns_pod_node(re.sub(r"(_full)?\.pkl$", "", path.name), ns)
            if node is None:
                continue
            if node not in nodes:
                raise ValueError(f"{case.case_id}: log file {ns}/{path.name} maps to unknown node {node!r}")
            with open(path, "rb") as f:
                records = pickle.load(f)
            if records is None:
                continue
            rows += [(r["timestampUnix"] / 1e3, node, r["severity"], r["message"]) for r in records]
    return pd.DataFrame(rows, columns=["t", "node", "severity", "message"])


# --- Case discovery ----------------------------------------------------------


def parse_labels(service_dir: Path) -> dict:
    """{label_key: (inject_epoch, recover_epoch)} from all label files of a service folder."""
    to_epoch = lambda s: int(
        datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=LABEL_TZ).timestamp()
    )
    labels = {}
    for path in sorted(service_dir.glob("*_label*.txt")):
        for block in re.split(r"\n\s*\n", path.read_text().strip()):
            lines = [l.strip() for l in block.splitlines() if l.strip()]
            start = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) start create", block)
            end = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) start delete", block)
            if start is None or end is None:
                raise ValueError(f"{path}: label block without create/delete time: {lines[0]!r}")
            value = (to_epoch(start.group(1)), to_epoch(end.group(1)))
            if labels.get(lines[0], value) != value:
                raise ValueError(f"{path}: conflicting times for {lines[0]!r}")
            labels[lines[0]] = value
    return labels


def find_cases(system_dir: Path, rejected: list) -> list[MicroCERLCase]:
    cases = []
    for service_dir in sorted(p for p in system_dir.iterdir() if p.is_dir()):
        labels = parse_labels(service_dir)
        for run_dir in sorted(p for p in service_dir.iterdir() if p.is_dir()):
            fault, num = run_dir.name.rsplit("_", 2)[-2:]
            if fault not in FAULT_TYPES:
                raise ValueError(f"{run_dir}: unknown fault token {fault!r}")
            key = f"{service_dir.name}_{FAULT_TYPES[fault][1]}_{num}"
            if key not in labels:
                rejected.append({"case": f"{service_dir.name}_{fault}_{num}", "stage": "source", "reason": f"no label {key}"})
                continue
            inject, recover = labels[key]
            cases.append(MicroCERLCase(system_dir.name, service_dir.name, run_dir, fault, int(num), inject, recover))
    return cases


def find_nodes(cases: list[MicroCERLCase]) -> list[str]:
    """Union of the system's nodes over all its cases (svc_metric.csv headers only)."""
    nodes = set()
    for case in cases:
        header = pd.read_csv(case.run_dir / case.namespace / "metrics" / "svc_metric.csv", nrows=0)
        nodes |= {metric_node(c.split("&")[0], case.system) for c in header.columns if "&" in c}
    return sorted(nodes)


# --- Features ----------------------------------------------------------------


def step_range(case: MicroCERLCase, first_metric_time: float) -> tuple[int, int]:
    """(first step, number of steps); step k covers [inject + 5k, inject + 5k + 5)."""
    start = int(np.floor((first_metric_time - case.inject_time) / STEP_SECONDS))
    n_fault = (case.recover_time - case.inject_time) // STEP_SECONDS
    if start >= 0:
        raise ValueError(f"{case.case_id}: metrics start after the injection")
    return start, n_fault - start


def metric_tensor(case: MicroCERLCase, nodes: list[str]):
    """x [T, N, F_metric], mask [N, F_metric], first step; one 5 s sample per step."""
    df = pd.read_csv(case.run_dir / case.namespace / "metrics" / "svc_metric.csv", dtype=str)
    df = df[df["timestamp"] != "timestamp"]  # header rows repeated in concatenated files
    t = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S", utc=True).astype("int64") / 1e9
    start, steps = step_range(case, t.min())
    bins = np.floor((t - case.inject_time) / STEP_SECONDS).astype(int) - start
    keep = (bins >= 0) & (bins < steps)
    df, bins = df[keep], bins[keep]

    cols = {}
    for col in df.columns:
        if "&" not in col:
            continue
        raw, feat = col.split("&", 1)
        if feat in EXCLUDED_METRICS:
            continue
        if feat not in METRIC_FEATURES:
            raise ValueError(f"{case.case_id}: undeclared metric {feat!r}")
        key = (metric_node(raw, case.system), feat)
        if key in cols:
            raise ValueError(f"{case.case_id}: two deployments map to {key}")
        cols[key] = col
    values = df[list(cols.values())].apply(pd.to_numeric).groupby(bins.to_numpy()).mean()
    missing = sorted(set(range(steps)) - set(values.index))
    if missing:
        raise ValueError(f"{case.case_id}: no metric sample at {len(missing)} step(s), first {missing[0]}")
    if values.isna().any().any():
        raise ValueError(f"{case.case_id}: NaN metric values in the window")

    x = np.zeros((steps, len(nodes), len(METRIC_FEATURES)), dtype=np.float32)
    mask = np.zeros((len(nodes), len(METRIC_FEATURES)), dtype=bool)
    for (node, feat), col in cols.items():
        n, f = nodes.index(node), METRIC_FEATURES.index(feat)
        x[:, n, f] = values[col].to_numpy()
        mask[n, f] = True
    # A deployment with no running pod is exported as all-zero columns (0 CPU, 0 MB memory):
    # mark it as having no metrics in this case, the same as a deployment without columns.
    mask[(x == 0).all(axis=(0, 2))] = False
    return x, mask, start


def load_spans(case: MicroCERLCase, nodes: list[str]):
    """Spans and caller-side call edges from normal.pkl + abnormal.pkl.

    Each call (caller, callee) has a client side (index 2i) and a server side (2i+1);
    the client span belongs to the caller, the server span to the callee. A timestamp
    of -1 marks a side not observed (external caller).
    """
    node_set = set(nodes)
    records = []
    for name in ("normal.pkl", "abnormal.pkl"):
        with open(case.run_dir / case.namespace / "trace" / name, "rb") as f:
            records.extend(pickle.load(f))
    spans, edges = [], []
    for r in records:
        tid, ts, lat, status = r["traceId"], r["timestamp"], r["latency"], r["http_status"]
        last_server = {}  # node -> its latest server span in this trace
        for i, (src_inst, dst_inst) in enumerate(r["call_instance"]):
            caller = instance_node(src_inst, case, node_set)
            callee = instance_node(dst_inst, case, node_set)
            client_id = None
            if caller is not None and ts[2 * i] > 0:
                client_id = f"{tid}-{i}-c"
                spans.append((tid, client_id, last_server.get(caller), caller, lat[2 * i] / 1e3, status[2 * i], ts[2 * i] / 1e6))
                if callee is not None:
                    edges.append((ts[2 * i] / 1e6 - case.inject_time, caller, callee, "call", lat[2 * i] / 1e3,
                                  client_err(status[2 * i])))
            if callee is not None and ts[2 * i + 1] > 0:
                server_id = f"{tid}-{i}-s"
                spans.append((tid, server_id, client_id, callee, lat[2 * i + 1] / 1e3, status[2 * i + 1], ts[2 * i + 1] / 1e6))
                last_server[callee] = server_id
    spans = pd.DataFrame(spans, columns=["traceID", "spanID", "parentSpanID", "serviceName", "duration", "statusCode", "time"])
    edges = pd.DataFrame(edges, columns=["t", "caller", "callee", "kind", "lat", "err"])
    return spans, edges


def client_err(status) -> float:
    """Error flag of a call from its client-side HTTP status: >= 500 or 0 (no response) is an error, -1 is unknown."""
    if status == -1:
        return float("nan")
    return float(status >= 500 or status == 0)


def proxy_edges(case: MicroCERLCase, nodes: set, all_apps: bool = False):
    """Link table from the proxy (metrics/call.csv): one row per link and 5 s with its p50 latency, columns as the trace
    tables (kind 'proxy', err unknown). Empty or zero values are left out. Returns (table, names that map to no node)."""
    rows, unmatched = [], set()
    for ns in (run_namespaces(case) if all_apps else [case.namespace]):
        df = pd.read_csv(case.run_dir / ns / "metrics" / "call.csv", dtype=str)
        df = df[df["timestamp"] != "timestamp"]
        t = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S", utc=True).astype("int64") / 1e9 - case.inject_time
        for col in df.columns:
            if not col.endswith("&p50"):
                continue
            caller_raw, callee_raw = col[: -len("&p50")].split("_")
            if caller_raw == "unknown" or caller_raw in EXTERNAL_DEPLOYMENTS:
                continue  # a caller outside the cluster has no agent
            name = (lambda r: ns_node(r, ns)) if all_apps else (lambda r: metric_node(r, case.system))
            try:
                caller, callee = name(caller_raw), name(callee_raw)
            except ValueError:  # sock-shop rule on a name of another namespace
                caller = callee = None
            if caller not in nodes or callee not in nodes:
                unmatched.add(f"{ns}:{col}")
                continue
            lat = pd.to_numeric(df[col], errors="coerce").to_numpy()
            keep = np.isfinite(lat) & (lat > 0)
            rows.append(pd.DataFrame({"t": t.to_numpy()[keep], "caller": caller, "callee": callee, "kind": "proxy",
                                      "lat": lat[keep], "err": np.nan}))
    if not rows:
        raise ValueError(f"{case.case_id}: no proxy link maps to two nodes")
    return pd.concat(rows, ignore_index=True).sort_values(["t", "caller", "callee"], ignore_index=True), sorted(unmatched)


def clip_edges(edges: pd.DataFrame, case_id: str, start: int, steps: int) -> pd.DataFrame:
    """Edges inside the case's sequence window [start, start + steps) steps from injection."""
    edges = edges[(edges["t"] >= start * STEP_SECONDS) & (edges["t"] < (start + steps) * STEP_SECONDS)]
    if edges.empty:
        raise ValueError(f"{case_id}: no service-to-service trace edges")
    return edges.sort_values(["t", "caller", "callee"], ignore_index=True)


def trace_tensor(case: MicroCERLCase, nodes: list[str], start: int, steps: int, all_apps: bool = False):
    """all_apps: the trace features are computed one namespace at a time (prep_trace_tt_ob smooths over the steps of
    its whole table, so a service's features would otherwise depend on other applications' spans); the coverage check
    uses the spans of the faulty namespace, as the one-application dataset."""
    spans, edges = (load_spans_all if all_apps else load_spans)(case, nodes)
    bins = np.floor((spans["time"] - case.inject_time) / STEP_SECONDS).astype(int) - start
    keep = (bins >= 0) & (bins < steps)
    spans, bins = spans[keep].copy(), bins[keep]
    own = spans["serviceName"].str.startswith(case.namespace + "/") if all_apps else np.ones(len(spans), dtype=bool)
    normal_bins = len(set(bins[own & (bins < -start)]))
    fault_bins = len(set(bins[own & (bins >= -start)]))
    if normal_bins < MIN_TRACE_BINS_PER_CLASS or fault_bins < MIN_TRACE_BINS_PER_CLASS:
        raise ValueError(f"{case.case_id}: insufficient trace coverage; normal_bins={normal_bins}, fault_bins={fault_bins}")
    # A 5 s-aligned origin keeps prep_trace_tt_ob's floor(input_freq) on the case grid.
    origin = pd.Timestamp("2000-01-01", tz="UTC")
    spans["datetime"] = origin + pd.to_timedelta(bins * STEP_SECONDS, unit="s")
    index = pd.date_range(origin, periods=steps, freq=INPUT_FREQ)
    groups = spans["serviceName"].str.split("/").str[0] if all_apps else pd.Series("", index=spans.index)
    parts = []
    for _, part in spans.groupby(groups.to_numpy()):
        w, _ = prep_trace_tt_ob(part.drop(columns="time").copy(), input_freq=INPUT_FREQ, smooth_span=5)
        parts.append(w.reindex(index).fillna(0.0))
    wide = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=index)

    x = np.zeros((steps, len(nodes), len(TRACE_FEATURES)), dtype=np.float32)
    mask = np.zeros((len(nodes), len(TRACE_FEATURES)), dtype=bool)
    for n, node in enumerate(nodes):
        for f, feat in enumerate(TRACE_FEATURES):
            if f"{node}_{feat}" in wide.columns:
                x[:, n, f] = wide[f"{node}_{feat}"].to_numpy(dtype=np.float32)
                mask[n, f] = True

    return x, mask, clip_edges(edges, case.case_id, start, steps)


def load_log_records(case: MicroCERLCase, nodes: list[str]) -> pd.DataFrame:
    """All log records of the case's namespace as [t (epoch s), node, severity, message]."""
    rows = []
    for path in sorted((case.run_dir / case.namespace / "log").glob("*.pkl")):
        node = pod_node(re.sub(r"(_full)?\.pkl$", "", path.name), case.system)
        if node not in nodes:
            raise ValueError(f"{case.case_id}: log file {path.name} maps to unknown node {node!r}")
        with open(path, "rb") as f:
            records = pickle.load(f)
        if records is None:  # a None file holds no log records
            continue
        rows += [(r["timestampUnix"] / 1e3, node, r["severity"], r["message"]) for r in records]
    return pd.DataFrame(rows, columns=["t", "node", "severity", "message"])


def log_tensor(case: MicroCERLCase, nodes: list[str], start: int, steps: int, template_map: dict, all_apps: bool = False):
    """Shared log features (preprocess.log_features) on the case grid, plus per-step template counts."""
    logs = (load_log_records_all if all_apps else load_log_records)(case, nodes)
    lines = pd.DataFrame({
        "step": np.floor((logs["t"] - case.inject_time) / STEP_SECONDS).astype(int) - start,
        "node": logs["node"],
        "head": message_heads(logs["message"]),
        "above_info": is_above_info(logs["severity"], logs["message"]),
    })
    return shared_log_tensor(lines, nodes, steps, template_map)


def case_heads(job) -> list[str]:
    """Distinct message heads of a case in time order (input of the dataset's template fit)."""
    case, nodes, all_apps = job
    logs = (load_log_records_all if all_apps else load_log_records)(case, nodes).sort_values("t", kind="stable")
    return list(message_heads(logs["message"]).unique())


def root_node(case: MicroCERLCase, all_apps: bool) -> str:
    return f"{case.namespace}/{case.root_cause}" if all_apps else case.root_cause


def build_case(case: MicroCERLCase, nodes: list[str], template_map: dict, all_apps: bool = False):
    """Return (x [T, N, F], mask [N, F], edges, first step, log template counts, namespaces without metrics)."""
    absent = []
    if all_apps:
        metric_x, metric_mask, start, absent = metric_tensor_all(case, nodes)
    else:
        metric_x, metric_mask, start = metric_tensor(case, nodes)
    steps = metric_x.shape[0]
    trace_x, trace_mask, edges = trace_tensor(case, nodes, start, steps, all_apps)
    log_x, log_mask, log_counts = log_tensor(case, nodes, start, steps, template_map, all_apps)
    x = np.concatenate([trace_x, metric_x, log_x], axis=2)
    mask = np.concatenate([trace_mask, metric_mask, log_mask], axis=1)
    if not np.isfinite(x).all():
        raise ValueError(f"{case.case_id}: non-finite features")
    root = root_node(case, all_apps)
    if root not in nodes:
        raise ValueError(f"{case.case_id}: root cause {root} is not a node")
    if not mask[nodes.index(root)].any():
        raise ValueError(f"{case.case_id}: root cause {root} has no features")
    return x, mask, edges, start, log_counts, absent


# --- Writing -----------------------------------------------------------------


def write_case(output_root: Path, case: MicroCERLCase, nodes: list[str], overwrite: bool, all_apps: bool = False):
    case_dir = output_root / f"{case.service_folder}_{case.fault}" / str(case.num)
    if case_dir.exists() and not overwrite:
        raise FileExistsError(f"MicroCERL output exists for {case.case_id}; pass --overwrite")
    x, mask, edges, start, log_counts, absent = build_case(case, nodes, load_template_map(output_root / TEMPLATE_MAP_FILE),
                                                           all_apps)
    steps = x.shape[0]
    timestamps = case.inject_time + (start + np.arange(steps)) * STEP_SECONDS
    labels = (np.arange(steps) >= -start).astype(np.int8)
    node_info = {node: [i, 1.0] for i, node in enumerate(nodes)}
    x_tensor, mask_tensor = torch.from_numpy(x), torch.from_numpy(mask)
    samples = [
        {
            "x": x_tensor[i],
            "label": int(labels[i]),
            "timestamp": float(timestamps[i]),
            "root_cause": root_node(case, all_apps),
            "fault_type": case.fault_type,
            "experiment": f"{case.service_folder}_{case.fault}",
            "run": case.case_id,
            "node_info": node_info,
            "feature_names": FEATURE_NAMES,
            "node_feature_mask": mask_tensor,
        }
        for i in range(steps)
    ]
    case_dir.mkdir(parents=True, exist_ok=True)
    seq_tmp, edge_tmp = case_dir / "sequence.h5.tmp", case_dir / "trace_edges.parquet.tmp"
    save_sequence_h5(samples, seq_tmp)
    edges.to_parquet(edge_tmp, index=False)
    write_template_counts(log_counts, case_dir)
    seq_tmp.replace(case_dir / "sequence.h5")
    edge_tmp.replace(case_dir / "trace_edges.parquet")
    if all_apps:  # the caller-side record names its destination, so the caller-side table is the joined table
        local_tmp = case_dir / "trace_edges_local.parquet.tmp"
        edges.assign(group=None, named=True)[["t", "caller", "callee", "kind", "group", "lat", "err", "named"]].to_parquet(local_tmp, index=False)
        local_tmp.replace(case_dir / "trace_edges_local.parquet")
        cross = edges["caller"].str.split("/").str[0] != edges["callee"].str.split("/").str[0]
        info = {"absent_namespaces": absent, "cross_namespace_calls": int(cross.sum()), "calls": len(edges),
                "nodes_with_features": int(mask.any(axis=1).sum())}
        (case_dir / "all_apps_info.json").write_text(json.dumps(info))
    return set(edges[["caller", "callee", "kind"]].itertuples(index=False, name=None)), -start, steps + start


def _process(job):
    output_root, case, nodes, overwrite, all_apps = job
    try:
        return case, write_case(output_root, case, nodes, overwrite, all_apps), None
    except ValueError as exc:
        return case, None, str(exc)


def preprocess_microcerl(
    datapath: Path,
    processed_dir: Path,
    case_ids: list[str] | None,
    overwrite: bool,
    num_workers: int,
    all_apps: bool = False,
) -> list[Path]:
    """all_apps: write MICROCERL-<SYSTEM>-ALL with the services of every namespace as nodes (the existing datasets are
    not touched)."""
    source_root = Path(datapath) / SOURCE_DIRNAME
    if not source_root.is_dir():
        raise NotADirectoryError(f"MicroCERL source directory not found: {source_root}")
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")

    outputs, seen_ids = [], set()
    for system, (dataset, namespace) in SYSTEMS.items():
        if all_apps:
            dataset = dataset + ALL_SUFFIX
        rejected = []
        all_cases = find_cases(source_root / system, rejected)
        # from all cases, so a subset run keeps the same node axis
        nodes = find_nodes_all(all_cases) if all_apps else find_nodes(all_cases)
        cases = all_cases
        if case_ids is not None:
            cases = [c for c in cases if c.case_id in case_ids]
            seen_ids |= {c.case_id for c in cases}
            if not cases:
                continue
        output_root = Path(processed_dir) / PHASE_NAME / dataset
        output_root.mkdir(parents=True, exist_ok=True)
        # One Drain template map per dataset, fitted on all its cases so template ids stay
        # shared; refitted only by a full --overwrite run.
        map_path = output_root / TEMPLATE_MAP_FILE
        if not map_path.exists() or (overwrite and case_ids is None):
            with Pool(num_workers) as pool:
                fit_template_map(pool.imap(case_heads, [(c, nodes, all_apps) for c in all_cases]), map_path)
        jobs = [(output_root, case, nodes, overwrite, all_apps) for case in cases]
        topology, written = set(), {}
        with Pool(num_workers) as pool:
            for i, (case, result, error) in enumerate(pool.imap_unordered(_process, jobs), 1):
                if error is not None:
                    rejected.append({"case": case.case_id, "stage": "features", "reason": error})
                else:
                    topology |= result[0]
                    written[case.case_id] = (case, result[1], result[2])
                if i % 50 == 0 or i == len(jobs):
                    print(f"{dataset}: {i}/{len(jobs)} cases processed ({len(written)} written)")
        if not written:
            raise ValueError(f"{dataset}: preprocessing wrote no cases")

        pd.DataFrame(rejected, columns=["case", "stage", "reason"]).to_csv(output_root / "rejected_cases.csv", index=False)
        pd.DataFrame(sorted(topology), columns=["caller", "callee", "kind"]).to_csv(output_root / "topology_edges.csv", index=False)
        manifest = {
            "format_version": 1,
            "dataset": dataset,
            "source": f"{SOURCE_DIRNAME}/{system}",
            "namespace": namespace,
            "input_freq": INPUT_FREQ,
            "window": "[first metric sample, fault recovery) on a 5 s grid anchored at the "
            "injection second; label 0 before the injection, 1 while the fault is active",
            "nodes": nodes,
            "feature_names": FEATURE_NAMES,
            "signals": {"metrics": True, "traces": True, "logs": True},
            "excluded_metrics": sorted(EXCLUDED_METRICS),
            "fault_types": {k: v[0] for k, v in FAULT_TYPES.items()},
            "root_cause_rule": "service folder name (bookinfo: + '-v1' for details/productpage/ratings)"
            + (", prefixed by its namespace" if all_apps else ""),
            "candidates": "services of every namespace folder, '<namespace>/<service>'" if all_apps else "the system's namespace",
            "cases": [
                {
                    "event_id": case_id,
                    "root_cause": root_node(case, all_apps),
                    "fault_type": case.fault_type,
                    "inject_time": pd.Timestamp(case.inject_time, unit="s", tz="UTC").isoformat(),
                    "recover_time": pd.Timestamp(case.recover_time, unit="s", tz="UTC").isoformat(),
                    "normal_steps": normal_steps,
                    "fault_steps": fault_steps,
                }
                for case_id, (case, normal_steps, fault_steps) in sorted(written.items())
            ],
            "topology": "topology_edges.csv",
            "trace_edges": "per-case trace_edges.parquet",
        }
        tmp = output_root / "dataset_manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(output_root / "dataset_manifest.json")
        print(f"{dataset}: wrote {len(written)} cases, rejected {len(rejected)}")
        outputs.append(output_root)

    if case_ids is not None and set(case_ids) - seen_ids:
        raise ValueError(f"Unknown MicroCERL case IDs: {sorted(set(case_ids) - seen_ids)}")
    return outputs
