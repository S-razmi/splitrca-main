"""Home worker (host) of every model node of a run, by the rules of the SplitRCA v3 plan feedback (A1).

Rules, in this order, for each node:
  stale     a pod is listed but has no telemetry in the run: the pod is removed, then the node is checked again
  moved     the node's pods sit on different workers at different times: the worker just before the fault
  copies    pods on different workers are alive at the same time before the fault: the worker with the most telemetry
            rows before the fault (ties: the first worker name)
  unplaced  no worker found: its own worker 'unknown:<node>'
Observations before the fault decide the worker; observations after it only set the 'moved' flag.

Sources: RE2 pod-node-1.csv (written before injection) and pod-node-2.csv (after); RCABench metric rows
(attr.k8s.pod.name, attr.k8s.node.name, time); MicroCERL metrics/graph.csv (pod -> worker per timestamp) with
metrics/instance.csv as the per-pod telemetry.
"""

import numpy as np
import pandas as pd

from preprocess import microcerl, rcabench


def decide(obs, nodes):
    """obs: one row per observation [node, pod, worker, t, rows, before] (t: seconds from injection; rows: telemetry
    rows of the pod before the fault). Returns {node: (worker, flag)} for every node in `nodes`."""
    out = {}
    for node in nodes:
        o = obs[obs["node"] == node]
        pre = o[o["before"]]
        if pre.empty:
            out[node] = (f"unknown:{node}", "unplaced")
            continue
        flag = ""
        if o["worker"].nunique() > 1:
            flag = "moved"
        span = pre.groupby(["pod", "worker"]).agg(first=("t", "min"), last=("t", "max"), rows=("rows", "max")).reset_index()
        if span["worker"].nunique() == 1:
            out[node] = (span["worker"].iloc[0], flag)
            continue
        overlap = any(
            a.worker != b.worker and a.first <= b.last and b.first <= a.last
            for a in span.itertuples() for b in span.itertuples() if a.Index < b.Index
        )
        if overlap:
            rows = span.groupby("worker")["rows"].sum()
            out[node] = (sorted(rows[rows == rows.max()].index)[0], "copies")
        else:
            out[node] = (span.loc[span["last"].idxmax(), "worker"], "moved")
    return out


def re2_obs(raw_dir, nodes):
    """RE2 lists pods only (no per-pod telemetry): pod-node-1.csv is the snapshot before the fault, pod-node-2.csv the
    one after. Copies tie on telemetry rows, so the first worker name wins; the stale rule cannot be checked."""
    parts = []
    for name, t, before in (("pod-node-1.csv", -1.0, True), ("pod-node-2.csv", 1.0, False)):
        p = pd.read_csv(raw_dir / name)
        parts.append(pd.DataFrame({"node": p["POD"].str.rsplit("-", n=2).str[0], "pod": p["POD"], "worker": p["NODE_NAME"],
                                   "t": t, "rows": 0, "before": before}))
    obs = pd.concat(parts, ignore_index=True)
    return obs[obs["node"].isin(nodes)]


def rcabench_obs(raw_dir, nodes):
    """Every metric row names its pod and worker; a pod's telemetry rows are its metric rows before the fault."""
    case = rcabench.load_case(raw_dir)
    cols = ["time", "service_name", "attr.k8s.container.name", "attr.k8s.pod.name", "attr.k8s.replicaset.name",
            "attr.k8s.node.name"]
    m = rcabench._read_both(case, "metrics", cols).dropna(subset=["attr.k8s.pod.name", "attr.k8s.node.name"])
    m = m[(m["attr.k8s.pod.name"] != "") & (m["attr.k8s.node.name"] != "")]
    t = m["time"].astype("int64").to_numpy() / 1e9 - case.inject_time
    obs = pd.DataFrame({"node": rcabench._resolve_service(m).to_numpy(), "pod": m["attr.k8s.pod.name"].to_numpy(),
                        "worker": m["attr.k8s.node.name"].to_numpy(), "t": t, "before": t < 0})
    obs = obs[obs["node"].isin(nodes)]
    rows = obs[obs["before"]].groupby("pod").size()
    obs["rows"] = obs["pod"].map(rows).fillna(0).astype(int)
    return obs.groupby(["node", "pod", "worker", "t", "before"], as_index=False)["rows"].max()


def microcerl_obs(case, nodes, all_apps=False):
    """graph.csv rows whose source is a pod give its worker per timestamp. A pod with no instance.csv value in the whole
    run is stale and removed; a pod's telemetry rows are its instance.csv rows with a value before the fault.
    all_apps: every namespace of the run, nodes named '<namespace>/<service>' (MICROCERL-<SYSTEM>-ALL)."""
    parts = []
    for ns in (microcerl.run_namespaces(case) if all_apps else [case.namespace]):
        metrics = case.run_dir / ns / "metrics"
        inst = pd.read_csv(metrics / "instance.csv")
        inst = inst[inst["timestamp"] != "timestamp"]
        ti = pd.to_datetime(inst["timestamp"], format="%Y-%m-%d %H:%M:%S", utc=True).astype("int64") / 1e9 - case.inject_time
        has = inst.drop(columns="timestamp").apply(pd.to_numeric, errors="coerce").notna()
        pod_of = has.columns.map(lambda c: c.rsplit("_", 1)[0])
        alive = has.T.groupby(pod_of).any().T  # [time, pod]: the pod has any value at that time
        seen, rows = alive.any(), alive[(ti < 0).to_numpy()].sum()
        g = pd.read_csv(metrics / "graph.csv", usecols=["source", "destination", "timestamp"])
        g = g[g["source"].isin(seen.index[seen])]  # pods only; stale pods (never any telemetry) removed
        t = pd.to_datetime(g["timestamp"], format="%Y-%m-%d %H:%M:%S", utc=True).astype("int64") / 1e9 - case.inject_time
        node = g["source"].map(lambda q: microcerl.ns_pod_node(q, ns) if all_apps else microcerl.pod_node(q, case.system))
        parts.append(pd.DataFrame({"node": node.to_numpy(), "pod": g["source"].to_numpy(),
                                   "worker": g["destination"].to_numpy(), "t": t.to_numpy(),
                                   "rows": g["source"].map(rows).to_numpy()}))
    obs = pd.concat(parts, ignore_index=True)
    obs["before"] = obs["t"] < 0
    return obs[obs["node"].isin(nodes)].drop_duplicates()


def placement(group, raw, nodes, all_apps=False):
    """{node: (worker, flag)} for one run. raw: RE2 / RCABench raw run dir, or (MicroCERL case, case nodes)."""
    if group.startswith("RE2"):
        obs = re2_obs(raw, nodes)
    elif group == "RCABENCH":
        obs = rcabench_obs(raw, nodes)
    else:
        obs = microcerl_obs(raw[0], nodes, all_apps)
    return decide(obs, nodes)
