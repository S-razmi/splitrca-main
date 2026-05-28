# Adapted from https://github.com/phamquiluan/MicroRCA (Wu et al., ICSOC 2020)
#
# Two execution paths:
#   1. Trace-based (preferred): loads traces.csv from the same directory as
#      metrics.csv.  Builds the service call graph and per-invocation latency
#      time series directly from spans, then runs the original MicroRCA
#      algorithm (BIRCH anomaly detection → anomalous subgraph → personalised
#      PageRank).  Resource metrics (cpu / memory / network) for personalisation
#      are read from the metrics DataFrame received from run_baselines.py.
#
#   2. Metrics-only fallback: used when traces.csv is absent.  Approximates
#      the call graph via Pearson correlation of latency columns and runs the
#      same downstream algorithm.

import os
import warnings
warnings.filterwarnings("ignore")

from os.path import dirname, exists, join

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.cluster import Birch
from sklearn import preprocessing


# ── Hyperparameters (mirror the original paper defaults) ─────────────────────
_SMOOTHING_WINDOW = 12
_ALPHA            = 0.55    # weight for anomalous edges
_AD_THRESHOLD     = 0.045   # BIRCH branching threshold
_CORR_MIN         = 0.3     # min |r| to add an edge (metrics-only fallback)
_PR_ALPHA         = 0.85    # PageRank damping factor


# ── Shared helpers ────────────────────────────────────────────────────────────

_LATENCY_SUFFIXES  = ("_latency", "_lat_90")
_RESOURCE_SUFFIXES = ("_cpu", "_memory", "_network")


def _svc_name(col: str) -> str:
    """Strip known metric suffix to recover the service name."""
    for s in _LATENCY_SUFFIXES + _RESOURCE_SUFFIXES:
        if col.endswith(s):
            return col[: -len(s)]
    return col.rsplit("_", 1)[0]


def _birch_ad(df: pd.DataFrame, threshold: float) -> list:
    """Return column names whose smoothed, normalised time series cluster into
    more than one group (BIRCH), indicating an anomalous regime change."""
    anomalies = []
    for col in df.columns:
        x = df[col].rolling(window=_SMOOTHING_WINDOW, min_periods=1).mean().values
        x = np.where(np.isnan(x), 0, x)
        X = preprocessing.normalize([x]).reshape(-1, 1)
        brc = Birch(branching_factor=50, n_clusters=None,
                    threshold=threshold, compute_labels=True)
        brc.fit(X)
        brc.predict(X)
        if np.unique(brc.labels_).size > 1:
            anomalies.append(col)
    return anomalies


def _resource_corr(svc: str, lat_series: pd.Series, metrics_df: pd.DataFrame) -> float:
    """Max |Pearson(lat_series, resource_col)| across all resource metrics for svc.

    Tries both the exact service name and a 'service'-stripped variant to handle
    naming mismatches (e.g. 'frontendservice' in traces vs 'frontend' in metrics).
    Returns 0.01 if no metrics column is found or all correlations are NaN.
    """
    max_corr = 0.01
    candidates = [svc]
    if svc.endswith("service"):
        candidates.append(svc[: -len("service")])
    if "time" in metrics_df.columns:
        mdf = metrics_df.set_index("time")
    else:
        mdf = metrics_df

    for cand in candidates:
        for sfx in ("cpu", "memory", "network"):
            col = f"{cand}_{sfx}"
            if col not in mdf.columns:
                continue
            # Align on the time index
            combined = pd.concat(
                [lat_series.rename("lat"), mdf[col].rename("res")], axis=1
            ).dropna()
            if len(combined) < 3:
                continue
            r = abs(combined["lat"].corr(combined["res"]))
            if not np.isnan(r) and r > max_corr:
                max_corr = r
    return max_corr


# ── Anomalous-subgraph + personalised PageRank (faithful to original) ─────────

def _run_pagerank(
    DG: nx.DiGraph,
    anomalies: list,          # anomalous invocation column names, e.g. "a_b"
    inv_latency: pd.DataFrame,# full invocation latency DataFrame (rows=time, cols=invocations)
    metrics_df: pd.DataFrame, # resource metrics (for personalisation)
    alpha: float,
) -> list:
    """Core MicroRCA algorithm (Section 3.3 of the paper).

    anomalies : list of anomalous invocation names (caller_callee format)
    inv_latency : per-second invocation latency matrix (all invocations, whole window)

    Returns a list of service names ranked by anomaly score (descending).
    """
    # ── decode anomalous edges and nodes ──────────────────────────────────────
    edges   = []      # (caller, callee) tuples flagged as anomalous
    nodes   = set()   # callee services involved in anomalous invocations
    baseline_df = {}  # callee → its anomalous invocation latency series

    for inv in anomalies:
        parts = inv.split("_")   # service names use hyphens → split on '_' is safe
        if len(parts) != 2:
            continue
        caller, callee = parts
        edges.append((caller, callee))
        nodes.add(callee)
        if inv in inv_latency.columns:
            baseline_df[callee] = inv_latency[inv]

    if not nodes:
        return list(DG.nodes())

    # ── build anomalous subgraph ──────────────────────────────────────────────
    anomaly_graph = nx.DiGraph()
    personalization = {n: 0 for n in nodes if n in DG.nodes()}

    for node in nodes:
        if node not in DG.nodes():
            anomaly_graph.add_node(node)
            anomaly_graph.nodes[node]["type"] = "service"
            continue

        # In-edges of this anomalous callee
        for u, v, _ in DG.in_edges(node, data=True):
            if (u, v) in edges:
                w = alpha
            else:
                inv_col = f"{u}_{v}"
                if inv_col in inv_latency.columns and v in baseline_df:
                    r = baseline_df[v].corr(inv_latency[inv_col])
                    w = 0.01 if (np.isnan(r) or r == 0) else round(abs(r), 3)
                else:
                    w = 0.01
            anomaly_graph.add_edge(u, v, weight=w)
            for n in (u, v):
                if n not in anomaly_graph.nodes:
                    anomaly_graph.add_node(n)
                anomaly_graph.nodes[n]["type"] = DG.nodes[n].get("type", "service") if n in DG else "service"

        # Out-edges of this anomalous callee
        for u, v, _ in DG.out_edges(node, data=True):
            if (u, v) in edges:
                w = alpha
            elif DG.nodes.get(v, {}).get("type") == "host":
                # host out-edges: weight via node_weight (simplified here)
                w = 0.01
            else:
                inv_col = f"{u}_{v}"
                if inv_col in inv_latency.columns and u in baseline_df:
                    r = baseline_df[u].corr(inv_latency[inv_col])
                    w = 0.01 if (np.isnan(r) or r == 0) else round(abs(r), 3)
                else:
                    w = 0.01
            anomaly_graph.add_edge(u, v, weight=w)
            for n in (u, v):
                if n not in anomaly_graph.nodes:
                    anomaly_graph.add_node(n)
                anomaly_graph.nodes[n]["type"] = DG.nodes[n].get("type", "service") if n in DG else "service"

    # ── compute per-node personalisation ─────────────────────────────────────
    for node in anomaly_graph.nodes():
        # Max |corr(callee_invocation_latency, resource_metric)|
        max_corr = (
            _resource_corr(node, baseline_df[node], metrics_df)
            if node in baseline_df else 0.01
        )

        # Average weight over in-edges + service out-edges
        wsum, cnt = 0.0, 0
        for _, _, d in anomaly_graph.in_edges(node, data=True):
            wsum += d.get("weight", 0); cnt += 1
        for _, v, d in anomaly_graph.out_edges(node, data=True):
            if anomaly_graph.nodes[v].get("type", "service") == "service":
                wsum += d.get("weight", 0); cnt += 1
        w_avg = wsum / max(cnt, 1)

        personalization[node] = w_avg * max_corr / max(anomaly_graph.degree(node), 1)

    # Ensure non-trivial personalisation vector
    total = sum(personalization.values())
    if total == 0:
        u = 1.0 / max(len(personalization), 1)
        personalization = {k: u for k in personalization}

    # ── reverse graph and run personalised PageRank ───────────────────────────
    rev = anomaly_graph.reverse(copy=True)
    if len(rev.nodes()) == 0:
        return list(DG.nodes())

    try:
        scores = nx.pagerank(
            rev, alpha=_PR_ALPHA,
            personalization=personalization,
            max_iter=10_000,
            weight="weight",
        )
    except nx.PowerIterationFailedConvergence:
        scores = {s: 1.0 / len(rev.nodes()) for s in rev.nodes()}

    ranked = [s for s, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
    # Append services that were not included in the subgraph
    seen = set(ranked)
    for svc in DG.nodes():
        if svc not in seen:
            ranked.append(svc)
    return ranked


# ── Path 1: trace-based (preferred) ──────────────────────────────────────────

def _try_load_traces(run_args) -> pd.DataFrame | None:
    """Load traces.csv from the same directory as metrics.csv, or return None."""
    if run_args is None or not hasattr(run_args, "data_path"):
        return None
    path = join(dirname(run_args.data_path), "traces.csv")
    if not exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _microrca_trace(
    metrics_df: pd.DataFrame,
    traces_df: pd.DataFrame,
    inject_time: int | float,
) -> dict:
    """MicroRCA executed on the real service call graph derived from traces."""

    # ── 1. Derive parent service per span ─────────────────────────────────────
    sid_to_svc = dict(zip(traces_df["spanID"], traces_df["serviceName"]))
    traces_df = traces_df.copy()
    traces_df["parentService"] = traces_df["parentSpanID"].map(sid_to_svc)
    # startTime is in microseconds; convert to seconds for alignment with metrics
    traces_df["startTime_sec"] = traces_df["startTime"] // 1_000_000

    # ── 2. Extract service-to-service invocations ─────────────────────────────
    inv_df = traces_df[
        traces_df["parentService"].notna()
        & (traces_df["parentService"] != traces_df["serviceName"])
    ].copy()
    # Name: "caller_callee"
    inv_df["invocation"] = inv_df["parentService"] + "_" + inv_df["serviceName"]
    # Filter out message queues and databases (mirrors original MicroRCA)
    inv_df = inv_df[
        ~inv_df["invocation"].str.contains(r"rabbitmq|db", case=False, regex=True)
    ]

    if inv_df.empty:
        # No inter-service calls found in traces → fall back
        return _microrca_metric(metrics_df, inject_time)

    # ── 3. Build attributed call graph (DG) ───────────────────────────────────
    DG = nx.DiGraph()
    for _, row in inv_df[["parentService", "serviceName"]].drop_duplicates().iterrows():
        u, v = row["parentService"], row["serviceName"]
        DG.add_node(u, type="service")
        DG.add_node(v, type="service")
        DG.add_edge(u, v)

    # ── 4. Compute per-invocation latency time series ────────────────────────
    # Group by second bucket + invocation → mean span duration (µs)
    inv_lat = (
        inv_df.groupby(["startTime_sec", "invocation"])["duration"]
        .mean()
        .unstack(fill_value=0)
    )

    # Re-index to the metrics.csv time grid (1-second resolution)
    if "time" in metrics_df.columns:
        time_grid = metrics_df["time"].values.astype(int)
        inv_lat = inv_lat.reindex(time_grid, method="nearest", tolerance=2)
        inv_lat = inv_lat.fillna(method="ffill").fillna(method="bfill").fillna(0)

    if inv_lat.empty or inv_lat.shape[0] < 5:
        return _microrca_metric(metrics_df, inject_time)

    # ── 5. Split normal / anomal windows ─────────────────────────────────────
    normal_lat = inv_lat[inv_lat.index < inject_time]
    anomal_lat = inv_lat[inv_lat.index >= inject_time]

    if len(normal_lat) < 3:
        normal_lat = inv_lat.head(max(len(inv_lat) // 2, 1))
    if len(anomal_lat) < 3:
        anomal_lat = inv_lat.tail(max(len(inv_lat) // 2, 1))

    # ── 6. BIRCH anomaly detection on anomal-window invocation latency ────────
    anomalous_invocations = _birch_ad(anomal_lat, _AD_THRESHOLD)

    if not anomalous_invocations:
        # Fallback: flag invocations with the largest variance increase
        delta = (anomal_lat.var() - normal_lat.var()).fillna(0)
        n_flag = max(1, len(inv_lat.columns) // 3)
        anomalous_invocations = list(delta.nlargest(n_flag).index)

    # ── 7. Run core algorithm ─────────────────────────────────────────────────
    # Use the full window for correlation edge weights (mirrors original)
    ranks = _run_pagerank(DG, anomalous_invocations, inv_lat, metrics_df, _ALPHA)

    return {
        "ranks": ranks,
        "node_names": [c for c in metrics_df.columns if c != "time"],
        "adj": [],
    }


# ── Path 2: metrics-only fallback ─────────────────────────────────────────────

def _microrca_metric(data: pd.DataFrame, inject_time) -> dict:
    """MicroRCA fallback when no traces are available.

    Approximates the call graph with a Pearson-correlation graph built from
    the normal-window latency columns, then runs the same downstream algorithm.
    """
    all_cols = [c for c in data.columns if c != "time"]
    lat_cols = [c for c in all_cols if any(c.endswith(s) for s in _LATENCY_SUFFIXES)]
    if not lat_cols:
        lat_cols = all_cols

    # service → latency column (first match wins)
    svc_to_lat: dict = {}
    for col in lat_cols:
        svc = _svc_name(col)
        svc_to_lat.setdefault(svc, col)

    services = list(svc_to_lat.keys())
    if not services:
        return {"ranks": all_cols, "node_names": all_cols, "adj": []}

    # Split normal / anomal
    normal_data = data[data["time"] < inject_time]
    anomal_data = data[data["time"] >= inject_time]
    if len(normal_data) < 3:
        normal_data = data.head(max(len(data) // 2, 1))
    if len(anomal_data) < 3:
        anomal_data = data.tail(max(len(data) // 2, 1))

    lat_normal = normal_data[[svc_to_lat[s] for s in services]].copy()
    lat_normal.columns = services
    lat_anomal = anomal_data[[svc_to_lat[s] for s in services]].copy()
    lat_anomal.columns = services
    lat_full   = data[[svc_to_lat[s] for s in services]].copy()
    lat_full.columns = services
    if "time" in data.columns:
        lat_full.index = data["time"].values

    # Build correlation-based attributed graph
    DG = nx.DiGraph()
    for svc in services:
        DG.add_node(svc, type="service")

    if lat_normal.shape[0] >= 3:
        corr = lat_normal.corr().fillna(0).abs()
        for i, u in enumerate(services):
            for j, v in enumerate(services):
                if i != j and corr.loc[u, v] > _CORR_MIN:
                    DG.add_edge(u, v)

    if DG.number_of_edges() == 0:
        for i in range(len(services) - 1):
            DG.add_edge(services[i], services[i + 1])
            DG.add_edge(services[i + 1], services[i])

    # Synthetic invocation latency: treat each service as its own "caller"
    # Column names: "{svc}_{svc}" so the splitting in _run_pagerank yields (svc, svc)
    # Instead, we use the direct BIRCH result and call _run_pagerank with a
    # manually constructed latency frame aligned to how _run_pagerank expects it.
    # ─────────────────────────────────────────────────────────────────────────
    # BIRCH anomaly detection on service latency columns
    anomalous_cols = _birch_ad(lat_anomal, _AD_THRESHOLD)
    anomalous_svcs = set(anomalous_cols)
    if not anomalous_svcs:
        delta = (lat_anomal.var() - lat_normal.var()).fillna(0)
        n_flag = max(1, len(services) // 3)
        anomalous_svcs = set(delta.nlargest(n_flag).index)

    # Build anomalous subgraph and personalization directly (no invocation split needed)
    anomaly_graph = nx.DiGraph()
    baseline_df   = {svc: lat_full[svc] for svc in anomalous_svcs if svc in lat_full.columns}
    personalization: dict = {}

    for svc in anomalous_svcs:
        if svc not in DG.nodes:
            anomaly_graph.add_node(svc)
            anomaly_graph.nodes[svc]["type"] = "service"
            continue
        for u, v in DG.in_edges(svc):
            w = _ALPHA if v in anomalous_svcs else _corr_w(lat_full, u, v)
            anomaly_graph.add_edge(u, v, weight=w)
            _set_node_type(anomaly_graph, DG, u, v)
        for u, v in DG.out_edges(svc):
            w = _ALPHA if u in anomalous_svcs else _corr_w(lat_full, u, v)
            anomaly_graph.add_edge(u, v, weight=w)
            _set_node_type(anomaly_graph, DG, u, v)
        if svc not in anomaly_graph.nodes:
            anomaly_graph.add_node(svc)
            anomaly_graph.nodes[svc]["type"] = "service"

    for svc in anomaly_graph.nodes():
        max_corr = (
            _resource_corr(svc, baseline_df[svc], data)
            if svc in baseline_df else 0.01
        )
        wsum, cnt = 0.0, 0
        for _, _, d in anomaly_graph.in_edges(svc, data=True):
            wsum += d.get("weight", 0); cnt += 1
        for _, v, d in anomaly_graph.out_edges(svc, data=True):
            if anomaly_graph.nodes[v].get("type", "service") == "service":
                wsum += d.get("weight", 0); cnt += 1
        w_avg = wsum / max(cnt, 1)
        personalization[svc] = w_avg * max_corr / max(anomaly_graph.degree(svc), 1)

    total = sum(personalization.values())
    if total == 0:
        u = 1.0 / max(len(personalization), 1)
        personalization = {k: u for k in personalization}

    rev = anomaly_graph.reverse(copy=True)
    if len(rev.nodes()) == 0:
        return {"ranks": services, "node_names": all_cols, "adj": []}

    try:
        scores = nx.pagerank(
            rev, alpha=_PR_ALPHA,
            personalization=personalization,
            max_iter=10_000, weight="weight",
        )
    except nx.PowerIterationFailedConvergence:
        scores = {s: 1.0 / len(rev.nodes()) for s in rev.nodes()}

    ranked = [s for s, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
    seen = set(ranked)
    for svc in services:
        if svc not in seen:
            ranked.append(svc)

    return {"ranks": ranked, "node_names": all_cols, "adj": []}


def _corr_w(lat_df: pd.DataFrame, u: str, v: str) -> float:
    """Edge weight = |Pearson(lat_u, lat_v)|; returns 0.01 if unavailable."""
    if u not in lat_df.columns or v not in lat_df.columns:
        return 0.01
    r = abs(lat_df[u].corr(lat_df[v]))
    return 0.01 if (np.isnan(r) or r == 0) else round(r, 3)


def _set_node_type(ag: nx.DiGraph, DG: nx.DiGraph, *nodes):
    for n in nodes:
        if n not in ag.nodes:
            ag.add_node(n)
        ag.nodes[n]["type"] = DG.nodes[n].get("type", "service") if n in DG else "service"


# ── Public entry point ────────────────────────────────────────────────────────

def microrca(data: pd.DataFrame, inject_time=None, dataset=None, **kwargs):
    """MicroRCA — Wu et al., ICSOC 2020.

    Uses trace data (traces.csv co-located with metrics.csv) when available to
    build the real service call graph and per-invocation latency time series.
    Falls back to a Pearson-correlation graph on latency metrics when traces
    are absent (e.g., sock-shop datasets).

    Parameters
    ----------
    data : pd.DataFrame
        Metrics DataFrame (metrics.csv) with ``time`` column and
        ``{service}_{metric}`` columns.
    inject_time : int | float
        Unix timestamp (seconds) of fault injection.
    dataset : str, optional
        Ignored; kept for API compatibility.
    **kwargs
        Must include ``args`` (argparse.Namespace with ``.data_path`` attribute)
        so that traces.csv can be resolved from the same directory.

    Returns
    -------
    dict
        ``ranks``      – service names ranked by anomaly score (descending).
        ``node_names`` – all metric column names.
        ``adj``        – empty list.
    """
    traces_df = _try_load_traces(kwargs.get("args"))
    if traces_df is not None:
        return _microrca_trace(data, traces_df, inject_time)
    return _microrca_metric(data, inject_time)
