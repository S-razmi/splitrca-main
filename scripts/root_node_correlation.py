"""Call rate and call latency of the root cause and N_OTHER random nodes during the fault, and their correlation.

For each sampled run, the incoming calls of every node (raw spans, edge rules of fault_signal_check.py) are binned
to BIN seconds over the fault window: calls/s and mean callee-side latency. Per node, the Pearson correlation
between its call rate and its latency is computed over a trailing window of CORR_WINDOW bins (and over the whole
fault). One Plotly HTML per run (call rate, latency, rate-latency correlation panels), plus series.csv and
corr.csv per dataset group.

    python scripts/root_node_correlation.py --n_runs 3 --workers 4
"""

import argparse
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.fault_signal_check import call_edges, jobs_for, microcerl_spans, rcabench_spans, re2_spans  # noqa: E402
from scripts.root_edge_signals import GROUPS  # noqa: E402

BIN = 5  # seconds per bin
N_OTHER = 5  # random non-root nodes per run
CORR_WINDOW = 12  # bins in the trailing rolling-correlation window (60 s)
CORR_MIN = 6  # bins with calls needed inside a window for a correlation value
ROOT_COLOR = "#0b0b0b"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def load_edges(job) -> pd.DataFrame:
    dataset, _, raw = job
    if dataset.startswith("RE2"):
        return call_edges(re2_spans(raw))
    if dataset == "RCABENCH":
        spans, db_edges = rcabench_spans(raw)
        return pd.concat([call_edges(spans), db_edges], ignore_index=True)
    return call_edges(microcerl_spans(*raw))


def node_signals(args):
    """Fault-window call rate, latency and rate-latency correlation of root + N_OTHER random nodes; None-like
    result (skipped) if the root cause has no traced calls."""
    job, seed = args
    _, seq_path, _ = job
    with h5py.File(seq_path) as f:
        root, fault_type = str(f.attrs["root_cause"]), str(f.attrs["fault_type"])
        label, ts = f["label"][:], f["timestamp"][:]
    inject = ts[np.argmax(label)]
    fault_end = ts[label == 1].max() - inject + (ts[1] - ts[0])
    run = "/".join(seq_path.parts[-4:-1])

    edges = load_edges(job)
    end = min(fault_end, edges["t"].max())  # traces may stop before the fault ends
    n_bins = int(end // BIN)
    if n_bins < CORR_WINDOW:
        raise ValueError(f"{run}: only {n_bins} traced fault bins, need {CORR_WINDOW}")
    edges = edges[(edges["t"] >= 0) & (edges["t"] < n_bins * BIN)]
    traced = set(edges["callee"])
    if root not in traced:
        return {"run": run, "root": root, "skipped": True}
    candidates = sorted(traced - {root})
    if len(candidates) < N_OTHER:
        raise ValueError(f"{run}: only {len(candidates)} traced non-root nodes, need {N_OTHER}")
    nodes = [root] + random.Random(f"{seed}/{run}").sample(candidates, N_OTHER)

    edges = edges[edges["callee"].isin(nodes)].assign(bin=(edges["t"] // BIN).astype(int) * BIN)
    g = edges.groupby(["callee", "bin"])["dur"].agg(["size", "mean"])
    bins = np.arange(n_bins) * BIN
    rate = g["size"].unstack(0).reindex(index=bins, columns=nodes).fillna(0.0) / BIN  # no calls in a bin = 0 calls/s
    lat = g["mean"].unstack(0).reindex(index=bins, columns=nodes)  # no calls in a bin = no latency (NaN)
    # trailing-window correlation; a window where either series is constant has no correlation (NaN)
    roll = pd.DataFrame({n: rate[n].rolling(CORR_WINDOW, min_periods=CORR_MIN).corr(lat[n]) for n in nodes})
    roll = roll.where(np.isfinite(roll))
    whole = pd.Series({n: rate[n].corr(lat[n]) for n in nodes})
    return {"run": run, "root": root, "fault_type": fault_type, "nodes": nodes, "rate": rate, "lat": lat,
            "roll": roll, "whole": whole, "skipped": False}


def plot_run(r: dict):
    """Call rate, latency and rate-latency correlation panels over the fault window; root cause thick black."""
    panels = [("rate", "Incoming calls / s", "Call rate"),
              ("lat", "Latency (ms)", "Mean call latency, callee side"),
              ("roll", "Pearson r", f"Call rate vs latency correlation, trailing {CORR_WINDOW * BIN}s window")]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=[title for _, _, title in panels])
    x = r["rate"].index.to_numpy() + BIN / 2
    for i, node in enumerate(r["nodes"]):
        is_root = node == r["root"]
        name = f"{node} (root cause)" if is_root else node
        for row, (key, _, _) in enumerate(panels, start=1):
            fig.add_trace(go.Scatter(
                x=x, y=r[key][node], mode="lines", legendgroup=node, showlegend=row == 1,
                name=f"{name}  [whole-fault r = {r['whole'][node]:.2f}]",
                line=dict(color=ROOT_COLOR if is_root else COLORS[i - 1], width=3.5 if is_root else 2),
            ), row=row, col=1)
    for row, (_, ytitle, _) in enumerate(panels, start=1):
        fig.update_yaxes(title_text=ytitle, row=row, col=1)
    fig.update_yaxes(type="log", row=2, col=1)
    fig.update_yaxes(range=[-1.05, 1.05], zeroline=True, zerolinecolor="#898781", row=3, col=1)
    fig.update_xaxes(range=[0, x[-1] + BIN / 2])
    fig.update_xaxes(title_text="Seconds since fault injection", row=3, col=1)
    fig.update_layout(
        title=(f"Root cause + {N_OTHER} random nodes during the fault — run {r['run']}, root cause {r['root']}<br>"
               f"<sup>fault {r['fault_type']}, {BIN}s bins; legend r = call rate vs latency over the whole fault</sup>"),
        template="plotly_white", hovermode="x unified", height=1200,
    )
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=list(GROUPS))
    ap.add_argument("--n_runs", type=int, required=True, help="sampled runs per dataset group")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out_dir", default="outputs/root_node_correlation")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    for group in args.groups:
        jobs = [j for ds in GROUPS[group] for j in jobs_for(ds, None)]
        rng.shuffle(jobs)
        results = []
        with Pool(args.workers) as pool:  # walk the shuffled runs until n_runs have a traced root cause
            for r in pool.imap(node_signals, [(j, args.seed) for j in jobs]):
                if r["skipped"]:
                    print(f"{group}  {r['run']}  skipped: root cause {r['root']} has no traced calls in the fault")
                    continue
                results.append(r)
                if len(results) == args.n_runs:
                    break
        if len(results) < args.n_runs:
            raise ValueError(f"{group}: only {len(results)} runs with a traced root cause, need {args.n_runs}")

        out_dir = Path(args.out_dir) / group
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in results:
            path = out_dir / (r["run"].replace("/", "__") + ".html")
            plot_run(r).write_html(path)
            w = r["whole"]
            print(f"{group}  {r['run']}  root={r['root']}  fault={r['fault_type']}  bins={len(r['rate'])}  "
                  f"whole-fault r(rate, lat): root {w[r['root']]:.2f}, others {w.drop(r['root']).round(2).tolist()}"
                  f"  -> {path}")
        meta = lambda r: dict(run=r["run"], root=r["root"], fault_type=r["fault_type"])  # noqa: E731
        pd.concat([pd.concat({"rate": r["rate"], "lat": r["lat"], "roll_corr": r["roll"]}, axis=1)
                   .stack(1, dropna=False).rename_axis(["bin", "node"]).reset_index().assign(**meta(r))
                   for r in results]).to_csv(out_dir / "series.csv", index=False)
        pd.concat([r["whole"].rename_axis("node").rename("r_rate_lat").reset_index().assign(**meta(r))
                   for r in results]).to_csv(out_dir / "corr.csv", index=False)


if __name__ == "__main__":
    main()
