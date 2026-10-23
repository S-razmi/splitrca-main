"""Trace signals on the one-hop edges of the root-cause node, for a random subsample of faults.

For each sampled run, every caller->callee edge with the root cause on either end (raw spans, edge
rules of fault_signal_check.py) is binned to BIN seconds: caller-side latency, callee-side latency,
calls/s and error rate (only where the dataset records status codes). One Plotly HTML per run, plus
one in nodes/ with every node's latency, the max over its one-hop edges (root cause drawn thick), and one in
graph/: the call graph with a time slider, edges coloured by caller-side latency and labelled with calls.

    python scripts/root_edge_signals.py --n_faults 6 --workers 6
    python scripts/root_edge_signals.py --n_faults 8 --workers 6 --out_dir outputs/root_edge_signals_network \
        --fault_types delay loss network-bandwidth network-corrupt network-delay network-loss network-partition
"""

import argparse
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative, sample_colorscale
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.fault_signal_check import call_edges, jobs_for, microcerl_spans, rcabench_spans, re2_spans  # noqa: E402

BIN = 10  # seconds per bin
WINDOW = 600  # plotted seconds before and after the injection
GROUPS = {
    "RE2-OB": ["RE2-OB"],
    "RE2-TT": ["RE2-TT"],
    "RCABENCH": ["RCABENCH"],
    "MICROCERL": ["MICROCERL-BOOKINFO", "MICROCERL-HIPSTER", "MICROCERL-SOCKSHOP"],
}
PANELS = [
    ("clat", "Latency, caller side (ms)"),
    ("dur", "Latency, callee side (ms)"),
    ("calls", "Calls / s"),
    ("err", "Error rate"),
]
NODE_PANELS = PANELS[:2]


def root_edges(job) -> dict:
    """Binned signals of every edge between the root cause and a traced neighbour."""
    dataset, seq_path, raw = job
    with h5py.File(seq_path) as f:
        root, fault_type = str(f.attrs["root_cause"]), str(f.attrs["fault_type"])
    if dataset.startswith("RE2"):
        edges = call_edges(re2_spans(raw))
    elif dataset == "RCABENCH":
        spans, db_edges = rcabench_spans(raw)
        edges = pd.concat([call_edges(spans), db_edges], ignore_index=True)
    else:
        edges = call_edges(microcerl_spans(*raw))
    traced = (max(edges["t"].min(), -WINDOW), min(edges["t"].max(), WINDOW))  # time span the traces cover
    edges = edges[(edges["caller"] != "external") & (edges["t"] >= -WINDOW) & (edges["t"] < WINDOW)]
    edges = edges.assign(bin=np.floor(edges["t"] / BIN).astype(int) * BIN)
    # node latency per bin: max over its one-hop edges (in and out) of the edge's mean latency
    per_edge = binned_signals(edges, ["caller", "callee"])
    nodes = pd.concat([per_edge.assign(node=per_edge["caller"]), per_edge.assign(node=per_edge["callee"])])
    nodes = nodes.groupby(["node", "bin"])[["clat", "dur"]].max().reset_index()
    hop = edges[(edges["caller"] == root) | (edges["callee"] == root)]
    hop = hop.assign(
        neighbour=np.where(hop["caller"] == root, hop["callee"], hop["caller"]),
        direction=np.where(hop["caller"] == root, "out", "in"),
    )
    run = "/".join(seq_path.parts[-4:-1])
    return {"run": run, "root": root, "fault_type": fault_type, "traced": traced,
            "edges": binned_signals(hop, ["neighbour", "direction"]), "nodes": nodes, "per_edge": per_edge}


def binned_signals(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per key and bin: calls/s, mean caller- and callee-side latency over all calls, error rate."""
    g = df.groupby(keys + ["bin"]).agg(
        calls=("dur", "size"), dur=("dur", "mean"), clat=("cdur", "mean"), err=("err", "mean")
    ).reset_index()
    g["calls"] = g["calls"] / BIN
    return g


def panel_series(sub: pd.DataFrame, col: str, traced: tuple) -> np.ndarray:
    """One signal on the full bin grid; a traced bin without calls is 0 calls/s, untraced bins stay NaN."""
    bins = np.arange(-WINDOW, WINDOW, BIN)
    y = sub.set_index("bin")[col].reindex(bins)
    if col == "calls":
        lo, hi = traced
        y = y.where(y.notna() | (y.index < lo - BIN) | (y.index > hi), 0.0)
    return y.to_numpy()


def finish_figure(fig, df: pd.DataFrame, panels: list, title: str, show: bool):
    """Shared axes, fault line, layout and the missing-data notes of both figures."""
    if df.empty:
        fig.add_annotation(text="No trace edges to plot", showarrow=False,
                           xref="paper", yref="paper", x=0.5, y=0.5, font=dict(color="red"))
    elif "err" in df and not np.isfinite(df["err"]).any():
        fig.add_annotation(text="No status codes in these traces", showarrow=False,
                           xref="x4 domain", yref="y4 domain", x=0.5, y=0.5, font=dict(color="gray"))
    fig.add_vline(
        x=0, line=dict(color="black", width=2, dash="dot"),
        annotation_text="fault injected", annotation_position="top left",
    )
    for row, (col, ytitle) in enumerate(panels, start=1):
        fig.update_yaxes(title_text=ytitle, type="log" if col in ("clat", "dur") else "linear", row=row, col=1)
    fig.update_xaxes(title_text="Seconds since fault injection", row=len(panels), col=1)
    fig.update_layout(title=title, template="plotly_white", hovermode="x unified", height=250 * len(panels))
    if show:
        fig.show()
    return fig


def new_figure(panels: list):
    return make_subplots(
        rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=[title for _, title in panels],
    )


def plot_root_edges(r: dict, *, show=True):
    """Stacked panels of one run's root-cause edges; colour = neighbour, solid = into root, dash = out of root."""
    e = r["edges"]
    fig = new_figure(PANELS)
    neighbours = e.groupby("neighbour")["calls"].sum().sort_values(ascending=False).index
    for i, nbr in enumerate(neighbours):
        color = qualitative.Plotly[i % len(qualitative.Plotly)]
        for direction, dash, name in (("in", "solid", f"{nbr} → root"), ("out", "dash", f"root → {nbr}")):
            sub = e[(e["neighbour"] == nbr) & (e["direction"] == direction)]
            if sub.empty:
                continue
            for row, (col, _) in enumerate(PANELS, start=1):
                fig.add_trace(
                    go.Scatter(
                        x=np.arange(-WINDOW, WINDOW, BIN) + BIN / 2, y=panel_series(sub, col, r["traced"]),
                        mode="lines", name=name, legendgroup=nbr, showlegend=row == 1,
                        line=dict(color=color, width=2, dash=dash),
                    ), row=row, col=1,
                )
    title = (f"Root-cause one-hop trace edges — run {r['run']}, root cause {r['root']}<br>"
             f"<sup>fault {r['fault_type']}, {BIN}s bins; solid = neighbour → root, dash = root → neighbour</sup>")
    return finish_figure(fig, e, PANELS, title, show)


def plot_node_max(r: dict, *, show=True):
    """Every node's latency, the max over its one-hop edges; the root cause is drawn thick."""
    n = r["nodes"]
    fig = new_figure(NODE_PANELS)
    nodes = [r["root"]] + sorted(set(n["node"]) - {r["root"]})
    for i, node in enumerate(nodes):
        is_root = node == r["root"]
        color = "black" if is_root else qualitative.Plotly[i % len(qualitative.Plotly)]
        for row, (col, _) in enumerate(NODE_PANELS, start=1):
            fig.add_trace(
                go.Scatter(
                    x=np.arange(-WINDOW, WINDOW, BIN) + BIN / 2, y=panel_series(n[n["node"] == node], col, r["traced"]),
                    mode="lines", name=f"{node} (root cause)" if is_root else node, legendgroup=node,
                    showlegend=row == 1, line=dict(color=color, width=4 if is_root else 1.5),
                ), row=row, col=1,
            )
    title = (f"All nodes, max one-hop call latency — run {r['run']}, root cause {r['root']}<br>"
             f"<sup>fault {r['fault_type']}, {BIN}s bins; each line is the max over a node's incoming and outgoing edges</sup>")
    return finish_figure(fig, n, NODE_PANELS, title, show)


def plot_call_graph(r: dict, *, show=True):
    """Call graph with a time slider: one frame per bin, arrows coloured by caller-side latency (log scale),
    calls in the bin written on each arrow; thin grey = no calls, thick grey = calls without caller-side latency."""
    e = r["per_edge"]
    bins = np.arange(-WINDOW, WINDOW, BIN)
    pairs = sorted(set(zip(e["caller"], e["callee"])))
    pos = nx.kamada_kawai_layout(nx.Graph(pairs))
    log_lat = np.log10(e["clat"].dropna().clip(lower=1e-3))
    cmin, cmax = log_lat.min(), log_lat.max()
    reds = [[0.0, "#fcbba1"], [1.0, "#67000d"]]

    def arrow_ends(u, v):
        """Arrow from u to v, cut short of both node markers and shifted to its right so u->v and v->u separate."""
        p0, p1 = np.asarray(pos[u]), np.asarray(pos[v])
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        side = np.array([d[1], -d[0]]) * 0.012
        return p0 + 0.05 * d + side, p1 - 0.05 * d + side

    ends = {(u, v): arrow_ends(u, v) for u, v in pairs}
    by_bin = {b: sub.set_index(["caller", "callee"]) for b, sub in e.groupby("bin")}
    fault_label = dict(x=0, y=1, xref="x2", yref="y2", yanchor="bottom", showarrow=False,
                       text="⚡ fault injected", font=dict(color="red", size=11))
    frames = []
    for b in bins:
        sub = by_bin.get(b)
        arrows, mx, my, text, hover, color = [], [], [], [], [], []
        for u, v in pairs:
            calls, lat = (0.0, np.nan) if sub is None or (u, v) not in sub.index else sub.loc[(u, v), ["calls", "clat"]]
            n_calls = int(round(calls * BIN))
            a, c = ends[(u, v)]
            z = (np.log10(max(lat, 1e-3)) - cmin) / (cmax - cmin) if np.isfinite(lat) else np.nan
            arrows.append(dict(x=c[0], y=c[1], ax=a[0], ay=a[1], xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2.5 if n_calls else 0.8,
                               arrowcolor=sample_colorscale(reds, [z])[0] if np.isfinite(z) else "#c8c8c8", text=""))
            m = (a + c) / 2
            mx.append(m[0])
            my.append(m[1])
            text.append(str(n_calls) if n_calls else "")
            color.append(np.log10(max(lat, 1e-3)) if np.isfinite(lat) else cmin)
            lat_txt = f"{lat:.1f} ms" if np.isfinite(lat) else "not measured"
            hover.append(f"{u} → {v}<br>calls in bin: {n_calls}<br>caller-side latency: {lat_txt}")
        phase = "<span style='color:red'>FAULT ACTIVE</span>" if b >= 0 else "before fault"
        frames.append(go.Frame(
            name=str(b), traces=[1, 2],
            data=[go.Scatter(x=mx, y=my, text=text, hovertext=hover, marker=dict(color=color)),
                  go.Scatter(x=[b + BIN / 2], y=[0.5])],
            layout=dict(annotations=arrows + [fault_label], title=dict(
                text=f"Call graph — run {r['run']}, root cause {r['root']}, fault {r['fault_type']}<br>"
                     f"<sup>t = {b}…{b + BIN} s since injection ({phase}); arrow colour = caller-side latency, "
                     f"number = calls in the {BIN}s bin</sup>")),
        ))

    names = list(pos)
    short = lambda n: n.removeprefix("ts-").removesuffix("-service")
    node_trace = go.Scatter(
        x=[pos[n][0] for n in names], y=[pos[n][1] for n in names], mode="markers+text",
        text=[f"<b>{short(n)} (root)</b>" if n == r["root"] else short(n) for n in names],
        hovertext=names, hoverinfo="text", textposition="top center", textfont=dict(size=10), showlegend=False,
        marker=dict(size=[22 if n == r["root"] else 13 for n in names],
                    color=["black" if n == r["root"] else "#636efa" for n in names],
                    line=dict(color="white", width=1.5)),
    )
    ticks = np.arange(np.floor(cmin), np.ceil(cmax) + 1)
    first = frames[0].data[0]
    edge_labels = go.Scatter(  # invisible markers: hover targets on the arrows and carrier of the colour bar
        x=first.x, y=first.y, text=first.text, hovertext=first.hovertext, mode="markers+text", hoverinfo="text",
        textfont=dict(size=10), showlegend=False,
        marker=dict(size=12, opacity=0, color=first.marker.color, colorscale=reds, cmin=cmin, cmax=cmax,
                    colorbar=dict(title="caller-side<br>latency (ms)", tickvals=ticks, len=0.8, y=0.6,
                                  ticktext=[f"{10 ** t:g}" for t in ticks])),
    )
    # timeline strip above the slider: red band = fault window, black marker = shown bin
    now = go.Scatter(x=[bins[0] + BIN / 2], y=[0.5], mode="markers", hoverinfo="skip", showlegend=False,
                     marker=dict(symbol="line-ns", size=22, line=dict(width=3, color="black")), xaxis="x2", yaxis="y2")
    steps = [dict(method="animate", label=f"{b}",
                  args=[[str(b)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
             for b in bins]
    fig = go.Figure(data=[node_trace, edge_labels, now], frames=frames)
    fig.add_shape(type="rect", xref="x2", yref="y2", x0=0, x1=WINDOW, y0=0, y1=1, fillcolor="red", opacity=0.2,
                  line_width=0)
    fig.add_shape(type="line", xref="x2", yref="y2", x0=0, x1=0, y0=0, y1=1, line=dict(color="red", width=2))
    fig.update_layout(
        annotations=frames[0].layout.annotations, title=frames[0].layout.title,
        template="plotly_white", height=1000, hovermode="closest",
        xaxis=dict(visible=False, domain=[0, 1]), yaxis=dict(visible=False, scaleanchor="x", domain=[0.1, 1]),
        xaxis2=dict(domain=[0, 1], range=[-WINDOW, WINDOW], anchor="y2", showgrid=False, ticksuffix=" s",
                    dtick=60, tickfont=dict(size=9)),
        yaxis2=dict(domain=[0.02, 0.06], range=[0, 1], visible=False, fixedrange=True),
        sliders=[dict(active=0, steps=steps, x=0, len=1, y=0, yanchor="top", pad=dict(t=30),
                      currentvalue=dict(prefix="bin start (s since injection): "), font=dict(size=9),
                      ticklen=3)],
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.17, xanchor="left", yanchor="top", buttons=[
            dict(label="▶ play", method="animate",
                 args=[None, dict(frame=dict(duration=400, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
            dict(label="⏸ pause", method="animate",
                 args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))]),
            dict(label="⚡ jump to fault", method="animate",
                 args=[["0"], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))]),
        ])],
        margin=dict(b=200),
    )
    if show:
        fig.show()
    return fig

def fault_type_of(seq_path: Path) -> str:
    with h5py.File(seq_path) as f:
        return str(f.attrs["fault_type"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=list(GROUPS))
    ap.add_argument("--n_faults", type=int, required=True, help="sampled runs per dataset group")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--fault_types", nargs="+", default=None, help="sample only runs with these fault types")
    ap.add_argument("--out_dir", default="outputs/root_edge_signals")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    sampled = {}
    for group in args.groups:
        jobs = [j for ds in GROUPS[group] for j in jobs_for(ds, None)]
        if args.fault_types is not None:
            jobs = [j for j in jobs if fault_type_of(j[1]) in args.fault_types]
        if len(jobs) < args.n_faults:
            raise ValueError(f"{group}: only {len(jobs)} runs match, cannot sample {args.n_faults}")
        sampled[group] = sorted(rng.sample(jobs, args.n_faults), key=lambda j: str(j[1]))
    all_jobs = [j for jobs in sampled.values() for j in jobs]
    with Pool(args.workers) as pool:
        results = pool.map(root_edges, all_jobs, chunksize=1)

    i = 0
    for group, jobs in sampled.items():
        res = results[i : i + len(jobs)]
        i += len(jobs)
        out_dir = Path(args.out_dir) / group
        (out_dir / "nodes").mkdir(parents=True, exist_ok=True)
        (out_dir / "graph").mkdir(parents=True, exist_ok=True)
        for r in res:
            name = r["run"].replace("/", "__") + ".html"
            plot_root_edges(r, show=False).write_html(out_dir / name)
            plot_node_max(r, show=False).write_html(out_dir / "nodes" / name)
            plot_call_graph(r, show=False).write_html(out_dir / "graph" / name, auto_play=False)
            print(f"{group}  {r['run']}  root={r['root']}  neighbours={r['edges']['neighbour'].nunique()}  "
                  f"nodes={r['nodes']['node'].nunique()}  -> {out_dir / name}, {out_dir / 'nodes' / name}")
        for key in ("edges", "nodes"):
            pd.concat([r[key].assign(run=r["run"], root=r["root"], fault_type=r["fault_type"]) for r in res]).to_csv(
                out_dir / f"{key}.csv", index=False
            )


if __name__ == "__main__":
    main()
