"""How informative are the logs per worker (k8s node)? Four raw log signals per worker on 60 s windows.

The template counts of all pods that run on a worker (processed log_templates.parquet; template ids are
shared by all runs of a dataset) are summed per worker. Pod placement: RE2 pod-node-1/2.csv, RCABench the
k8s.node.name of its metrics, MicroCERL the pod -> node rows of metrics/graph.csv; a run where a service
sits on more than one worker is left out.
Every WINDOW_SEC window ending on a STRIDE_SEC grid (aligned to the fault start) holds a worker's counts c_t.
Baseline per worker from the normal windows of the same run (placement differs between runs): template
probabilities p_k; templates with p_k = 0 form the "unknown" dimension. Scores (N = log messages in the window):
    volume       N, the number of log messages in the past WINDOW_SEC seconds
    errors       the number of error-level messages (ERROR, SEVERE, FATAL) in the past WINDOW_SEC seconds,
                 read from the raw logs and mapped onto the steps of sequence.h5
    composition  Jensen-Shannon divergence (base 2) between p and the window's distribution (NaN when N = 0)
    novelty      unknown messages / N (NaN when N = 0)
Every train and val run of CV fold FOLD is scored. Writes scores, summary tables, an index page and two
pages per fault type (a random val run): the signals per worker, and the raw template counts per worker.

    python scripts/log_informativeness.py --datasets RE2-OB RE2-TT RCABENCH MICROCERL-HIPSTER MICROCERL-SOCKSHOP
"""
import argparse
import html
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yaml
from plotly.subplots import make_subplots
from scipy.spatial.distance import jensenshannon
from scipy.stats import mannwhitneyu

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from preprocess.log_features import log_level  # noqa: E402
from preprocess.microcerl import SYSTEMS, load_log_records, pod_node  # noqa: E402
from preprocess.misc import CV_NUM_PARTITIONS, cv_partitions  # noqa: E402

WINDOW_SEC = 60
STRIDE_SEC = 5
FOLD = 0
SIGNALS = ["volume", "errors", "composition", "novelty"]
RAW_COUNTS = {"volume", "errors"}  # signals without a per-worker baseline: no root-cause rank
# dataset -> (processed dir, config holding seed / excluded_runs)
DATASETS = {
    "RE2-OB": ("RE2/RE2-OB", "re2-ob.yaml"),
    "RE2-TT": ("RE2/RE2-TT", "re2-tt.yaml"),
    "RCABENCH": ("RCABENCH/RCABENCH", "rcabench.yaml"),
    "MICROCERL-HIPSTER": ("MICROCERL/MICROCERL-HIPSTER", "microcerl.yaml"),  # MICROCERL-BOOKINFO has no logs
    "MICROCERL-SOCKSHOP": ("MICROCERL/MICROCERL-SOCKSHOP", "microcerl.yaml"),
}
CONTAINER_POD = {"redis": "redis-cart"}  # RE2-OB: the redis container runs in the redis-cart pod
ERROR_LEVELS = {"ERROR", "SEVERE", "FATAL"}  # log_level maps CRITICAL to FATAL


# --- Splits, placement and run loading ---------------------------------------


def dataset_splits(dataset):
    """{(fault, run): split} with split in train / val, using main.py's CV partitions."""
    root = REPO / "processed_data" / DATASETS[dataset][0]
    cfg = yaml.safe_load((REPO / "configs" / DATASETS[dataset][1]).read_text())
    excluded = set(cfg["excluded_runs"])
    runs = [(f.name, r.name) for f in sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")),
                                             key=lambda p: p.name)
            for r in sorted(f.iterdir(), key=lambda p: p.name) if f"{f.name}/{r.name}" not in excluded]
    parts = cv_partitions(SimpleNamespace(fault_ids=[f for f, _ in runs]), cfg["seed"])
    splits = {runs[i]: "train" for i in parts[FOLD % CV_NUM_PARTITIONS]}
    splits.update({runs[i]: "val" for i in parts[(FOLD + 1) % CV_NUM_PARTITIONS]})
    return root, splits


def microcerl_source(dataset, key):
    """(system, source run dir, namespace) of a MicroCERL run in data/microcerl."""
    system, namespace = next((s, ns) for s, (name, ns) in SYSTEMS.items() if name == dataset)
    service_folder, fault = key[0].rsplit("_", 1)
    found = list((REPO / "data" / "microcerl" / system / service_folder).glob(f"*_{fault}_{key[1]}"))
    if len(found) != 1:
        raise ValueError(f"{dataset} {key}: expected one source run dir, found {found}")
    return system, found[0], namespace


def placement(dataset, root, key):
    """{service: worker} of a run, or None when a service sits on more than one worker during the run."""
    if dataset.startswith("MICROCERL"):  # graph.csv rows whose source is a pod of the namespace point to its node
        system, run_dir, namespace = microcerl_source(dataset, key)
        metrics = run_dir / namespace / "metrics"
        pods = {c.rsplit("_", 1)[0] for c in pd.read_csv(metrics / "instance.csv", nrows=0).columns if c != "timestamp"}
        graph = pd.read_csv(metrics / "graph.csv", usecols=["source", "destination"]).drop_duplicates()
        graph = graph[graph["source"].isin(pods)]
        if set(graph["source"]) != pods:
            raise ValueError(f"{dataset} {key}: pods without a node in graph.csv: {sorted(pods - set(graph['source']))}")
        service, worker = graph["source"].map(lambda pod: pod_node(pod, system)), graph["destination"]
    elif dataset.startswith("RE2"):
        run_dir = REPO / "data" / dataset / key[0] / key[1]
        pods = pd.concat([pd.read_csv(run_dir / f"pod-node-{i}.csv") for i in (1, 2)])
        service, worker = pods["POD"].str.rsplit("-", n=2).str[0], pods["NODE_NAME"]
    else:
        run_dir = REPO / "data" / "rcabench" / key[1]
        m = pd.concat([pd.read_parquet(run_dir / f"{p}_metrics.parquet", columns=["service_name", "attr.k8s.node.name"])
                       for p in ("normal", "abnormal")]).dropna()
        m = m[m["service_name"] != ""]
        service, worker = m["service_name"], m["attr.k8s.node.name"]
    pairs = pd.DataFrame({"service": service.to_numpy(), "worker": worker.to_numpy()}).drop_duplicates()
    if pairs["service"].duplicated().any():
        return None
    return dict(zip(pairs["service"], pairs["worker"]))


def raw_logs(dataset, key, nodes):
    """All raw log records of a run as [t (epoch s), node, level]; level as in the preprocessing."""
    if dataset.startswith("RE2"):
        d = pd.read_csv(REPO / "data" / dataset / key[0] / key[1] / "logs.csv",
                        usecols=["timestamp", "container_name", "level", "message"])
        d = pd.DataFrame({"t": d["timestamp"] / 1e9, "node": d["container_name"], "level": d["level"], "message": d["message"]})
    elif dataset == "RCABENCH":
        d = pd.concat([pd.read_parquet(REPO / "data" / "rcabench" / key[1] / f"{p}_logs.parquet",
                                       columns=["time", "service_name", "level", "message"]) for p in ("normal", "abnormal")],
                      ignore_index=True)
        d = pd.DataFrame({"t": d["time"].astype("int64") / 1e9, "node": d["service_name"], "level": d["level"],
                          "message": d["message"]})
    else:
        system, run_dir, namespace = microcerl_source(dataset, key)
        case = SimpleNamespace(run_dir=run_dir, namespace=namespace, system=system, case_id="/".join(key))
        d = load_log_records(case, nodes).rename(columns={"severity": "level"})
    return pd.DataFrame({"t": d["t"], "node": d["node"], "level": log_level(d["level"], d["message"])})


def load_windows(dataset, key, run_dir, n_templates, place):
    """Window template counts [W, workers, K], window error counts [W, workers], error messages of the run,
    window end times (s since fault start), workers and run info."""
    with h5py.File(run_dir / "sequence.h5") as f:
        y, ts = f["label"][()], f["timestamp"][()]
        root_cause, fault_type = str(f.attrs["root_cause"]), str(f.attrs["fault_type"])
        node_info = json.loads(f.attrs["node_info"])
    dt = np.unique(np.diff(ts))
    if len(dt) != 1 or STRIDE_SEC % dt[0] or WINDOW_SEC % STRIDE_SEC:
        raise ValueError(f"{run_dir}: step {dt} s does not divide the {STRIDE_SEC} s stride")
    onset = int(np.flatnonzero(y)[0])
    if y[:onset].any() or not y[onset:].all():
        raise ValueError(f"{run_dir}: label is not one normal block followed by one fault block")
    workers = sorted(set(place.values()))
    per_block, per_window = int(STRIDE_SEC // dt[0]), WINDOW_SEC // STRIDE_SEC

    counts = pd.read_parquet(run_dir / "log_templates.parquet")
    service = counts["node"].replace(CONTAINER_POD)
    unplaced = set(service) - set(place)
    if unplaced:
        raise ValueError(f"{run_dir}: logging services without a worker: {sorted(unplaced)}")
    worker_of = {w: i for i, w in enumerate(workers)}

    # raw log records on the steps of sequence.h5; their totals per (step, node) must match the template counts
    logs = raw_logs(dataset, key, list(node_info))
    logs["step"] = np.floor((logs["t"] - ts[0]) / dt[0]).astype(int)
    logs = logs[(logs["step"] >= 0) & (logs["step"] < len(y)) & logs["node"].isin(node_info)]
    raw_total = logs.groupby(["step", "node"]).size()
    total = counts.groupby(["step", "node"])["count"].sum()
    n_diff = int((raw_total.sub(total, fill_value=0) != 0).sum())
    if n_diff:
        raise ValueError(f"{run_dir}: raw log counts differ from log_templates.parquet in {n_diff} (step, node) cells")
    errors = logs[logs["level"].isin(ERROR_LEVELS)]

    # blocks of STRIDE_SEC aligned so that the fault starts on a block edge; only full blocks are kept
    first = -(onset // per_block)
    n_blocks = (len(y) - onset) // per_block - first
    block = (counts["step"].to_numpy() - onset) // per_block - first
    keep = (block >= 0) & (block < n_blocks)
    worker_idx = service.map(place).map(worker_of).to_numpy()
    c = np.zeros((n_blocks, len(workers), n_templates))
    np.add.at(c, (block[keep], worker_idx[keep], counts["template"].to_numpy()[keep]), counts["count"].to_numpy()[keep])
    e_block = (errors["step"].to_numpy() - onset) // per_block - first
    e_keep = (e_block >= 0) & (e_block < n_blocks)
    e_worker = errors["node"].replace(CONTAINER_POD).map(place).map(worker_of).to_numpy()
    e = np.zeros((n_blocks, len(workers)))
    np.add.at(e, (e_block[e_keep], e_worker[e_keep]), 1)
    t_end = (np.arange(per_window, n_blocks + 1) + first) * STRIDE_SEC
    return window_sums(c, per_window), window_sums(e, per_window), len(errors), t_end, workers, root_cause, fault_type


def window_sums(blocks, per_window):
    """Sums over per_window consecutive blocks; window i covers blocks i .. i + per_window - 1."""
    cs = np.concatenate([np.zeros((1,) + blocks.shape[1:]), np.cumsum(blocks, axis=0)])
    return cs[per_window:] - cs[:-per_window]


# --- Scores -------------------------------------------------------------------


def worker_signals(c, normal):
    """Volume, composition and novelty of one worker's window counts c [W, K]; baseline = its normal rows."""
    total = c[normal].sum(axis=0)
    known = total > 0
    n = c.sum(axis=1)
    has_logs = n > 0
    unknown = c[:, ~known].sum(axis=1)
    novelty = np.where(has_logs, unknown / np.where(has_logs, n, 1), np.nan)
    composition = np.full(len(c), np.nan)
    if known.any() and has_logs.any():
        p = np.append(total[known] / total.sum(), 0.0)
        q = np.column_stack([c[has_logs][:, known], unknown[has_logs]])
        composition[has_logs] = jensenshannon(np.broadcast_to(p, q.shape), q, base=2, axis=1) ** 2
    return {"volume": n, "composition": composition, "novelty": novelty}


def score_runs(dataset, root, splits, n_templates):
    """One row per (run, window, worker) with the four raw signals, the services each worker hosts per run,
    the runs left out because a service moved between workers and the error messages of all scored runs."""
    rows, hosted, moved, n_err = [], {}, [], 0
    for key, split in splits.items():
        place = placement(dataset, root, key)
        if place is None:
            moved.append(key)
            continue
        w, err, run_err, t_end, workers, root_cause, fault_type = load_windows(dataset, key, root / key[0] / key[1],
                                                                               n_templates, place)
        n_err += run_err
        hosted[key] = {wk: sorted(s for s, x in place.items() if x == wk) for wk in workers}
        for i, worker in enumerate(workers):
            rows.append(pd.DataFrame({"fault": key[0], "run": key[1], "split": split, "fault_type": fault_type,
                                      "root_cause": root_cause, "rc_worker": place.get(root_cause), "worker": worker,
                                      "t_end": t_end, "errors": err[:, i], **worker_signals(w[:, i], t_end <= 0)}))
    if moved:
        print(f"  {len(moved)} runs left out, a service moved between workers: {['/'.join(k) for k in moved]}")
    return pd.concat(rows, ignore_index=True), hosted, moved, n_err


# --- Summary -----------------------------------------------------------------


def root_rank(run, sig):
    """Rank of the root-cause worker among the workers by mean score over the fault windows (ties count
    against it; a window where the score is unavailable counts as 0)."""
    fault = run[run["t_end"] > 0]
    evidence = fault[sig].fillna(0.0).groupby(fault["worker"]).mean()
    rc = run["rc_worker"].iloc[0]
    if rc not in evidence.index:
        return np.nan
    return int((evidence >= evidence[rc]).sum())


def summarise(scores, by):
    """Per value of column `by` and signal: coverage, root-cause worker mean scores, AUROC and rank."""
    rows = []
    for key, g in scores.groupby(by):
        rc = g[g["worker"] == g["rc_worker"]]
        rc_normal, rc_fault = rc[rc["t_end"] <= 0], rc[rc["t_end"] > 0]
        runs = g.groupby(["fault", "run"])
        rc_known = runs["rc_worker"].first().notna()
        rc_logs = rc_fault.groupby(["fault", "run"])["volume"].sum().reindex(rc_known.index, fill_value=0) > 0
        worker_logs = g.groupby(["fault", "run", "worker"])["volume"].sum() > 0
        for sig in SIGNALS:
            s_n, s_f = rc_normal[sig].dropna(), rc_fault[sig].dropna()
            # a raw message count ranks the busiest worker, not the most anomalous one
            ranks = pd.Series(dtype=float) if sig in RAW_COUNTS else runs.apply(lambda r: root_rank(r, sig)).dropna()
            auroc = mannwhitneyu(s_f, s_n).statistic / (len(s_f) * len(s_n)) if len(s_f) and len(s_n) else np.nan
            rows.append({by: key, "signal": sig, "runs": len(runs),
                         "workers_per_run": runs["worker"].nunique().mean(), "workers_with_logs": worker_logs.mean(),
                         "rc_worker_known": rc_known.mean(), "rc_worker_logs_in_fault": rc_logs.mean(),
                         "rc_normal_mean": s_n.mean(), "rc_fault_mean": s_f.mean(),
                         "rc_available": rc_fault[sig].notna().mean(), "auroc": auroc,
                         "rc_top1": (ranks <= 1).mean() if len(ranks) else np.nan,
                         "rc_top3": (ranks <= 3).mean() if len(ranks) else np.nan})
    return pd.DataFrame(rows)


# --- Per-worker time series page ---------------------------------------------

PANELS = [("volume", f"log messages / {WINDOW_SEC} s"), ("errors", f"error messages / {WINDOW_SEC} s"),
          ("composition", "composition (JSD)"), ("novelty", "novelty (unknown share)")]
FAULT_FILL = "rgba(227,73,72,0.10)"
# categorical slots in fixed order (dataviz reference palette); templates past the 8th fold into "other"
TEMPLATE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER_COLOR = "#b5b3ad"


def worker_figure(w, t_max, is_root):
    """Stacked step-line panels (the four signals) of one worker over the run's windows."""
    fig = make_subplots(rows=len(PANELS), cols=1, shared_xaxes=True, vertical_spacing=0.05)
    for row, (col, label) in enumerate(PANELS, start=1):
        fig.add_trace(go.Scatter(x=w["t_end"], y=w[col], mode="lines", connectgaps=False, showlegend=False,
                                 line=dict(color="#e34948" if is_root else "#0b0b0b", width=2, shape="hv"),
                                 hovertemplate=f"window end %{{x}} s<br>{label}: %{{y:.3g}}<extra></extra>"),
                      row=row, col=1)
        fig.add_vrect(x0=0, x1=t_max, fillcolor=FAULT_FILL, line_width=0, layer="below", row=row, col=1)
        fig.update_yaxes(title_text=label, title_font_size=11, rangemode="tozero", row=row, col=1)
    fig.add_annotation(text=f"fault injected: 0–{t_max:g} s", x=t_max / 2, xref="x", y=1, yref="y domain",
                       yanchor="bottom", showarrow=False, font=dict(color="#b52a2a", size=11))
    fig.update_xaxes(title_text="window end (s since fault start)", row=len(PANELS), col=1)
    fig.update_layout(height=170 * len(PANELS), template="plotly_white", plot_bgcolor="#fcfcfb",
                      paper_bgcolor="#fcfcfb", font=dict(color="#0b0b0b", family="system-ui, sans-serif"),
                      margin=dict(t=30, l=70, r=20, b=50), hovermode="x")
    return fig


def worker_order(run):
    """Root-cause worker first, then the other workers with logs; workers without any log message are only listed."""
    rc_worker = run["rc_worker"].iloc[0]
    totals = run.groupby("worker")["volume"].sum()
    silent = sorted(w for w in totals.index if totals[w] == 0 and w != rc_worker)
    workers = ([rc_worker] if rc_worker in totals.index else []) + \
        sorted(w for w in totals.index if w != rc_worker and w not in silent)
    return workers, silent, totals


def write_page(run, hosted, dataset, path, intro, figures):
    """HTML page of one run with a block per worker; figures = {worker: plotly figure}."""
    rc, rc_worker = run["root_cause"].iloc[0], run["rc_worker"].iloc[0]
    workers, silent, totals = worker_order(run)
    blocks = []
    if rc_worker not in totals.index:
        blocks.append(f"<p class='rc'>The root cause {html.escape(rc)} has no worker in the pod placement of this run.</p>")
    for i, worker in enumerate(workers):
        pods = ", ".join(f"<b class='rc'>{html.escape(s)}</b>" if s == rc else html.escape(s) for s in hosted[worker])
        tag = "<span class='rc'>ROOT CAUSE</span> " if worker == rc_worker else ""
        note = " (its pods write no log message in this run)" if totals[worker] == 0 else ""
        div = figures[worker].to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False,
                                      config={"displayModeBar": False})
        blocks.append(f"<section class='{'root' if worker == rc_worker else ''}' id='{html.escape(worker)}'>"
                      f"<h2>{tag}{html.escape(worker)}{note}</h2><p><small>{len(hosted[worker])} pods: {pods}</small></p>"
                      f"{div}</section>")
    nav = " · ".join(f"<a href='#{html.escape(w)}'>{html.escape(w)}</a>" for w in workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(run['fault'].iloc[0])} logs</title>
<style>:root{{--bg:#fcfcfb;--ink:#0b0b0b;--muted:#52514e;--link:#2a78d6;--red:#e34948}}
body{{background:var(--bg);color:var(--ink);font-family:system-ui,sans-serif;margin:16px auto;max-width:1400px;padding:0 16px}}
a{{color:var(--link)}} p,small{{color:var(--muted)}} h2{{font-size:17px;margin:24px 0 4px}}
section{{border-top:1px solid #d9d8d3}} section.root{{border:2px solid var(--red);border-radius:6px;padding:0 8px}}
.rc{{color:var(--red);font-weight:700}}</style></head><body>
<h1>{dataset} · {html.escape(run['fault'].iloc[0])}/{html.escape(run['run'].iloc[0])}</h1>
<p>Fault {html.escape(run['fault_type'].iloc[0])}, root cause <span class='rc'>{html.escape(rc)}</span> on worker
<span class='rc'>{html.escape(str(rc_worker))}</span>, {run['split'].iloc[0]} split. {intro}</p>
<p><small>Workers: {nav}</small></p>
<p><small>Workers whose pods write no log message in this run: {html.escape(", ".join(silent)) if silent else "none"}.</small></p>
{''.join(blocks)}</body></html>""")


def plot_run(run, hosted, dataset, path, templates_link):
    """Signal page of one run: stacked panels of the four signals per worker."""
    t_max = float(run["t_end"].max())
    rc_worker = run["rc_worker"].iloc[0]
    figures = {w: worker_figure(g.sort_values("t_end"), t_max, w == rc_worker) for w, g in run.groupby("worker")}
    intro = f"""The log messages of all pods on a worker are summed. Every point is a {WINDOW_SEC} s window that ends at the
x value (seconds since the fault start), and a new window starts every {STRIDE_SEC} s. The red band is the fault period.
Volume is the number of log messages in the window, and errors is the number of those with level ERROR (or SEVERE / FATAL).
Composition and novelty have gaps where the window holds no log message. Each worker's baseline template distribution comes
from its own normal windows in this run. <a href="{templates_link}">Raw template counts of this run</a>."""
    write_page(run, hosted, dataset, path, intro, figures)


def template_texts(root):
    """{template id: an example message head} (the first head of the template in the dataset's template map)."""
    m = pd.read_parquet(root / "log_template_map.parquet").drop_duplicates("template")
    return dict(zip(m["template"], m["head"]))


def template_figure(c, t_end, texts):
    """Stacked step areas of one worker's template counts c [W, K]: its 8 largest templates and the rest as 'other'."""
    totals = c.sum(axis=0)
    order = [k for k in np.argsort(-totals, kind="stable") if totals[k] > 0]
    top, rest = order[:len(TEMPLATE_COLORS)], order[len(TEMPLATE_COLORS):]
    series = [(f"#{k} {texts[k][:60]}", texts[k], c[:, k], color) for k, color in zip(top, TEMPLATE_COLORS)]
    if rest:
        series.append((f"other ({len(rest)} templates)", f"{len(rest)} other templates", c[:, rest].sum(axis=1), OTHER_COLOR))
    fig = go.Figure()
    for name, full, y, color in series:
        fig.add_trace(go.Scatter(x=t_end, y=y, name=name, mode="lines", stackgroup="one",
                                 line=dict(color="#fcfcfb", width=1, shape="hv"), fillcolor=color,
                                 hovertemplate=f"%{{y:.0f}} · {html.escape(full[:90])}<extra></extra>"))
    t_max = float(t_end.max())
    fig.add_vrect(x0=0, x1=t_max, fillcolor=FAULT_FILL, line_width=0, layer="below")
    fig.add_annotation(text=f"fault injected: 0–{t_max:g} s", x=t_max / 2, y=1, yref="y domain", yanchor="bottom",
                       showarrow=False, font=dict(color="#b52a2a", size=11))
    fig.update_xaxes(title_text="window end (s since fault start)")
    fig.update_yaxes(title_text=f"log messages / {WINDOW_SEC} s", title_font_size=11, rangemode="tozero")
    fig.update_layout(height=430, template="plotly_white", plot_bgcolor="#fcfcfb", paper_bgcolor="#fcfcfb",
                      font=dict(color="#0b0b0b", family="system-ui, sans-serif"), margin=dict(t=30, l=70, r=20, b=50),
                      hovermode="x unified", legend=dict(orientation="h", y=-0.22, font=dict(size=11), traceorder="normal"))
    return fig


def plot_templates(run, hosted, dataset, path, w, t_end, workers, texts, signals_link):
    """Template page of one run: the raw template counts per worker over the 60 s windows."""
    figures = {worker: template_figure(w[:, i], t_end, texts) for i, worker in enumerate(workers)}
    intro = f"""Each band is the number of messages of one log template written by the pods on the worker in the
{WINDOW_SEC} s window that ends at the x value (seconds since the fault start); a new window starts every {STRIDE_SEC} s.
The bands are stacked, so the top edge is the worker's total log volume. A worker's 8 largest templates in this run have
their own colour, and the rest are summed into the grey "other" band. A template is named by its id and an example of its
masked message. The red band is the fault period. <a href="{signals_link}">Signals of this run</a>."""
    write_page(run, hosted, dataset, path, intro, figures)


# --- Index page ---------------------------------------------------------------

COLUMN_NOTES = [
    ("runs", "The number of runs in the split."),
    ("workers", "The mean number of workers per run."),
    ("workers with logs", "The share of (run, worker) pairs where at least one pod on the worker writes a log message during the run."),
    ("rc worker logs", "The share of runs where the pods on the root-cause worker write at least one log message during the fault."),
    ("rc normal mean", "The mean score of the root-cause worker over its normal windows."),
    ("rc fault mean", "The mean score of the root-cause worker over its fault windows."),
    ("rc avail", "The share of the root-cause worker's fault windows where the score can be computed. Composition and novelty need at least one log message in the window."),
    ("AUROC", "The probability that a random fault window of the root-cause worker has a higher score than a random normal window of the same worker. A value of 0.5 means the score does not change with the fault. For volume and errors, a value below 0.5 means the worker writes fewer such messages during the fault."),
    ("rc top-1 / top-3", "The share of runs where the root-cause worker is ranked first, or within the first three, among all workers of the run. Workers are ranked by their mean score over the fault windows. A window without the score counts as 0, and ties count against the root-cause worker. Volume and errors have no rank (shown as -), because a raw message count ranks the busiest worker rather than the most anomalous one. MicroCERL runs have only two to four workers, so its top-3 is close to 100% by construction."),
]


def pct(x):
    return "-" if np.isnan(x) else f"{x:.0%}"


def index_page(summaries, pages, moved, n_err, out):
    """Index with the val-split summary table and the run-page links of every dataset."""
    parts = []
    for dataset, summary in summaries.items():
        val = summary[summary["split"] == "val"]
        head = "".join(f"<th>{c}</th>" for c in ["signal", "runs", "workers", "workers with logs", "rc worker logs",
                                                 "rc normal mean", "rc fault mean", "rc avail", "AUROC", "rc top-1",
                                                 "rc top-3"])
        body = "".join(
            f"<tr><td>{r.signal}</td><td>{r.runs}</td><td>{r.workers_per_run:.1f}</td><td>{r.workers_with_logs:.0%}</td>"
            f"<td>{r.rc_worker_logs_in_fault:.0%}</td><td>{r.rc_normal_mean:.3g}</td><td>{r.rc_fault_mean:.3g}</td>"
            f"<td>{r.rc_available:.0%}</td><td>{r.auroc:.2f}</td><td>{pct(r.rc_top1)}</td><td>{pct(r.rc_top3)}</td></tr>"
            for r in val.itertuples())
        links = "".join(f'<li><a href="{html.escape(p)}">{html.escape(ft)}</a> (<a href="{html.escape(tp)}">templates</a>): '
                        f"root cause {html.escape(rc)} on {html.escape(str(w))} <small>({html.escape(run)})</small></li>"
                        for ft, p, tp, rc, w, run in pages[dataset])
        left_out = (f"<p>{len(moved[dataset])} runs are left out because a service moved between workers: "
                    f"{html.escape(', '.join('/'.join(k) for k in moved[dataset]))}.</p>" if moved[dataset] else "")
        errors = f"<p>The scored runs hold {n_err[dataset]:,} error-level log messages.</p>"
        parts.append(f"<h2>{dataset}</h2>{errors}{left_out}<div class='scroll'><table><tr>{head}</tr>{body}</table></div>"
                     f"<h3>Per-worker time series, one val run per fault type (signals, and raw template counts)</h3><ul>{links}</ul>")
    notes = "".join(f"<li><b>{c}</b>: {html.escape(t)}</li>" for c, t in COLUMN_NOTES)
    (out / "index.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Worker Log Signals</title>
<style>:root{{--bg:#fcfcfb;--ink:#0b0b0b;--muted:#52514e;--link:#2a78d6;--rule:#d9d8d3}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#1a1a19;--ink:#f0efec;--muted:#c3c2b7;--link:#3987e5;--rule:#383835}}}}
body{{background:var(--bg);color:var(--ink);font-family:system-ui,sans-serif;max-width:1000px;margin:32px auto;padding:0 16px;line-height:1.5}}
a{{color:var(--link)}} li{{margin:4px 0}} p{{color:var(--muted)}} .scroll{{overflow-x:auto}}
table{{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}} th,td{{padding:4px 10px;border-bottom:1px solid var(--rule);text-align:right}}
th:first-child,td:first-child{{text-align:left}}</style></head><body>
<h1>How informative are the logs per worker?</h1>
<p>The log template counts of all pods on a worker (k8s node) are summed and taken over {WINDOW_SEC} s windows that end
every {STRIDE_SEC} s. Pod placement comes from pod-node-1/2.csv in RE2 and from the k8s node of the metrics in RCABench.
In MicroCERL it comes from the pod -> node rows of metrics/graph.csv (dell2018 is the edge node, the izbp... nodes are
cloud nodes).
Placement differs between runs, so each worker's baseline template probabilities come from its own normal windows in the
same run. Four raw signals are computed per window: volume (the number of log messages in the window), errors (the number
of messages with level ERROR, SEVERE or FATAL; the level comes from the level field, or from the first level word in
the message when the field is empty), composition
(Jensen-Shannon divergence to the baseline template distribution) and novelty (the share of messages whose template the
worker did not write in its normal windows). The tables use the val runs of CV fold {FOLD}. summary.csv also holds the train rows,
and summary_fault_type.csv breaks the val rows down by fault type.</p>
{''.join(parts)}
<h2>Column definitions</h2><ul>{notes}</ul></body></html>""")


# --- Main -------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=list(DATASETS), required=True)
    ap.add_argument("--seed", type=int, default=0, help="seed of the plotted run choice")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "rcabench_fault_sliders" / "logs")
    args = ap.parse_args()

    summaries, by_fault, pages, moved, n_err = {}, [], {}, {}, {}
    for dataset in args.datasets:
        print(f"== {dataset}")
        root, splits = dataset_splits(dataset)
        n_templates = 1 + int(pd.read_parquet(root / "log_template_map.parquet", columns=["template"])["template"].max())
        print(f"  runs: {pd.Series(splits).value_counts().to_dict()}, templates: {n_templates}")
        scores, hosted, moved[dataset], n_err[dataset] = score_runs(dataset, root, splits, n_templates)
        print(f"  error messages: {n_err[dataset]}")
        out = args.out / dataset
        out.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(out / "scores.parquet", index=False)
        summaries[dataset] = summarise(scores, "split").assign(dataset=dataset)
        by_fault.append(summarise(scores[scores["split"] == "val"], "fault_type").assign(dataset=dataset))
        print(summaries[dataset][summaries[dataset]["split"] == "val"].round(3).to_string(index=False))

        texts = template_texts(root)
        rng = random.Random(args.seed)
        val = scores[scores["split"] == "val"]
        pages[dataset] = []
        for fault_type, g in val.groupby("fault_type"):
            key = rng.choice(sorted(set(zip(g["fault"], g["run"]))))
            name, tname = f"{key[0]}__{key[1]}.html", f"{key[0]}__{key[1]}_templates.html"
            run = g[(g["fault"] == key[0]) & (g["run"] == key[1])]
            plot_run(run, hosted[key], dataset, out / name, tname)
            w, _, _, t_end, workers, _, _ = load_windows(dataset, key, root / key[0] / key[1], n_templates,
                                                         placement(dataset, root, key))
            plot_templates(run, hosted[key], dataset, out / tname, w, t_end, workers, texts, name)
            pages[dataset].append((fault_type, f"{dataset}/{name}", f"{dataset}/{tname}", run["root_cause"].iloc[0],
                                   run["rc_worker"].iloc[0], f"{key[0]}/{key[1]}"))
        missing = set(scores["fault_type"]) - set(val["fault_type"])
        if missing:
            print(f"  fault types without a val run (no page): {sorted(missing)}")

    pd.concat(summaries.values()).to_csv(args.out / "summary.csv", index=False)
    pd.concat(by_fault).to_csv(args.out / "summary_fault_type.csv", index=False)
    index_page(summaries, pages, moved, n_err, args.out)
    print(f"index: {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
