"""Link anomaly score (spec 11.1) of sampled test faults: raw series, z-scores and link score, one Plotly page per fault.

For each sampled fault of the saved Nov 9 runs, the link series of model/link_score.py are computed from the caller-side
link table (trace_edges_local.parquet), with the settings of configs/agent_protocol.yaml (link_score) and the saved run
(warm-up, step, RCA window). Plotted links: every link that touches the cause (solid = into the cause, dash = out of it)
and the N_OTHER other links with the highest mean link score in the incident window (dotted grey), its competitors.
Panels, stacked: raw lat (median latency), raw err (error share), raw drop (calls per window), z_lat, z_err, z_drop,
and the capped link score. Shaded: the warm-up steps (baseline) and the incident window [fault, fault + L).

Baseline of the z-scores: --baseline warmup (the run's own warm-up steps) or calib (each link's values pooled over the
steps before the fault of the calibration runs, the same 25% of val runs of the fold as the node SPOT fit; a link never
seen there has no baseline). --compare writes a table of both variants on the same faults.

    python scripts/link_score_plots.py --n_faults 10 --workers 6                      # outputs/link_score_plots
    python scripts/link_score_plots.py --n_faults 10 --workers 6 --baseline calib     # outputs/link_score_plots_calib
    python scripts/link_score_plots.py --compare outputs/link_score_plots outputs/link_score_plots_calib
"""

import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yaml
from plotly.colors import qualitative
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.link_score import COMPONENTS, baseline, link_series, link_z, score, window_mean  # noqa: E402
from preprocess.misc import calibration_indices  # noqa: E402
from scripts.agent_protocol_study import CONFIG, processed_dir, run_settings  # noqa: E402

N_OTHER = 3
PANELS = [("lat", "Median latency (ms), last 30 s"), ("err", "Error share, last 30 s"), ("drop", "Calls in the last 30 s"),
          ("z_lat", "z_lat"), ("z_err", "z_err"), ("z_drop", "z_drop (fewer calls = positive)"), ("s", "Link score s (capped)")]
GROUP = {"RE2-OB": "RE2-OB", "RE2-TT": "RE2-TT", "RCABENCH": "RCABENCH", "MICROCERL-BOOKINFO": "MICROCERL",
         "MICROCERL-HIPSTER": "MICROCERL", "MICROCERL-SOCKSHOP": "MICROCERL"}


def test_faults(runs):
    """Every saved test fault: (dataset, group, fold, h5 path, fault type, key)."""
    out = []
    for group, run_root in runs.items():
        for test in sorted(Path(run_root).glob("*_fold*/node_loss_map_*_test.h5")):
            dataset = test.name[len("node_loss_map_"):-len("_test.h5")]
            with h5py.File(test, "r") as f:
                out += [(dataset, group, test.parent.name.split("_")[-1], str(test), ft, k) for ft in f for k in f[ft]]
    return out


def sample(faults, n, seed):
    """n faults per dataset, spread over fault types: one per fault type in random order, then again."""
    rng = random.Random(seed)
    picked = []
    for ds in sorted({f[0] for f in faults}):
        by_type = {}
        for f in faults:
            if f[0] == ds:
                by_type.setdefault(f[4], []).append(f)
        for v in by_type.values():
            rng.shuffle(v)
        types = sorted(by_type)
        rng.shuffle(types)
        chosen, i = [], 0
        while len(chosen) < n and any(by_type.values()):
            ft = types[i % len(types)]
            if by_type[ft]:
                chosen.append(by_type[ft].pop())
            i += 1
        picked += chosen
    return picked


def calib_values(job):
    """{(caller, callee): [steps before the fault, 3]} raw series of one calibration run."""
    group, dataset, path, ft, key, st, ls = job
    with h5py.File(path, "r") as f:
        g = f[ft][key]
        onset, T = int(g.attrs["t_fault"]) - st["window_size"], g["z_rca_hist"].shape[0]
        run_dir = processed_dir(group, dataset, g)
    calls = pd.read_parquet(run_dir / "trace_edges_local.parquet", columns=["t", "caller", "callee", "lat", "err", "named"])
    calls = calls[calls["named"] & (calls["caller"] != calls["callee"])]
    return {k: x[:onset] for k, x in link_series(calls, onset, T, st["step"], ls["roll_sec"], ls["min_calls"]).items()}


def calib_baselines(group, dataset, fold_test_path, st, ls, pool):
    """{(caller, callee): (mean, spread)} pooled over the calibration runs of the fold (val runs, calibration_indices)."""
    val = fold_test_path.replace("_test.h5", "_val.h5")
    with h5py.File(val, "r") as f:
        keys = {int(k): (ft, k) for ft in f for k in f[ft]}
    calib = calibration_indices(len(keys), st["ad_calib_fraction"], st["seed"])
    parts = pool.map(calib_values, [(group, dataset, val, *keys[i], st, ls) for i in calib], chunksize=1)
    pooled = {}
    for part in parts:
        for k, x in part.items():
            pooled.setdefault(k, []).append(x)
    return {k: baseline(np.concatenate(v)) for k, v in pooled.items()}


def fault_series(job):
    dataset, group, fold, path, ft, key, st, ls, bases = job
    with h5py.File(path, "r") as f:
        g = f[ft][key]
        onset, T = int(g.attrs["t_fault"]) - st["window_size"], g["z_rca_hist"].shape[0]
        root, run = str(g.attrs["root_cause"]), str(g.attrs["run"])
        run_dir = processed_dir(group, dataset, g)
    calls = pd.read_parquet(run_dir / "trace_edges_local.parquet", columns=["t", "caller", "callee", "lat", "err", "named"])
    calls = calls[calls["named"] & (calls["caller"] != calls["callee"])]
    series = link_series(calls, onset, T, st["step"], ls["roll_sec"], ls["min_calls"])
    t_end = (np.arange(T) - onset + 1) * st["step"]  # end of each step's 30 s window, seconds from the fault
    rows, summary = [], []
    pre = slice(st["warmup_steps"], onset)  # fault-free steps not used by the warm-up baseline
    for (c, v), x in series.items():
        if bases is None:
            z = link_z(x, st["warmup_steps"], ls["floors"], uncapped=True)
            s = link_z(x, st["warmup_steps"], ls["floors"], cap=ls["cap"])
        else:
            z = score(x, bases.get((c, v)), ls["floors"], uncapped=True)
            s = score(x, bases.get((c, v)), ls["floors"], cap=ls["cap"])
        known = np.isfinite(s[pre])
        summary.append(dict(caller=c, callee=v, touches_cause=root in (c, v), mean_s=window_mean(s, onset, st["rca_window"]),
                            has_baseline=bool(np.isfinite(s).any()), pre_steps_known=int(known.sum()),
                            pre_steps_s_ge2=int((s[pre][known] >= 2).sum()),
                            **{f"mean_z_{k}": window_mean(z[:, i], onset, st["rca_window"]) for i, k in enumerate(COMPONENTS)},
                            warmup_calls=float(np.nansum(x[:st["warmup_steps"], 2]))))
        rows.append(pd.DataFrame({"caller": c, "callee": v, "t": t_end, "lat": x[:, 0], "err": x[:, 1], "drop": x[:, 2],
                                  "z_lat": z[:, 0], "z_err": z[:, 1], "z_drop": z[:, 2], "s": s}))
    return dict(dataset=dataset, fold=fold, fault_type=ft, run=run, root=root, series=pd.concat(rows, ignore_index=True),
                baseline="warm-up baseline" if bases is None else "calibration-run baseline",
                summary=pd.DataFrame(summary).sort_values("mean_s", ascending=False),
                warmup_end=float(t_end[st["warmup_steps"] - 1]), window=st["rca_window"] * st["step"])


def compare(dir_a, dir_b):
    """Both baseline variants on the same faults: rank of the cause's best link, links scoring high in the incident
    window, and the false-positive level before the fault."""
    rows = []
    for name, d in (("A", dir_a), ("B", dir_b)):
        for f in sorted(Path(d).glob("*/*_links.csv")):
            x = pd.read_csv(f)
            s = x.dropna(subset=["mean_s"]).sort_values("mean_s", ascending=False).reset_index(drop=True)
            c = s[s.touches_cause]
            rows.append(dict(variant=name, dataset=f.parent.name, fault=f.name[:-len("_links.csv")], links=len(x),
                             no_baseline=int((~x.has_baseline).sum()), cause_rank=int(c.index[0]) + 1 if len(c) else np.nan,
                             cause_first=bool(len(c)) and c.index[0] == 0, share_incident_s_ge2=float((s.mean_s >= 2).mean()),
                             pre_false_positive=x.pre_steps_s_ge2.sum() / max(x.pre_steps_known.sum(), 1),
                             best_cause_s=c.mean_s.iloc[0] if len(c) else np.nan,
                             best_other_s=s[~s.touches_cause].mean_s.max()))
    df = pd.DataFrame(rows)
    agg = df.groupby(["dataset", "variant"]).agg(
        faults=("fault", "size"), links_without_baseline=("no_baseline", "mean"),
        median_rank_best_cause_link=("cause_rank", "median"), cause_link_first=("cause_first", "mean"),
        links_with_mean_s_ge2=("share_incident_s_ge2", "median"), prefault_steps_s_ge2=("pre_false_positive", "mean"),
    ).unstack("variant")
    agg.columns = [f"{m} ({v})" for m, v in agg.columns]
    per_fault = df.pivot_table(index=["dataset", "fault"], columns="variant",
                               values=["cause_rank", "best_cause_s", "best_other_s", "pre_false_positive"]).round(3)
    per_fault.columns = [f"{m} ({v})" for m, v in per_fault.columns]
    text = "\n".join([
        f"# Link anomaly score: A = {dir_a}, B = {dir_b}", "", agg.round(3).reset_index().to_markdown(index=False), "",
        "**Terms.** 'links_without_baseline' is the mean number of links per fault without a baseline (no calls in the "
        "baseline data), which therefore have no score. 'median_rank_best_cause_link' ranks all scored links of a fault by "
        "their mean link score over the incident window and gives the rank of the best link that touches the cause. "
        "'cause_link_first' is the share of faults where that link is first. 'links_with_mean_s_ge2' is the median share "
        "of scored links whose mean score is at least 2 (the smallest link-score gate). 'prefault_steps_s_ge2' is the "
        "share of link-steps between the warm-up and the fault with a score of at least 2: these steps are fault-free and "
        "not used by either baseline, so it is the false-positive level.", "",
        "## Per fault", "", per_fault.reset_index().to_markdown(index=False), "",
        "**Terms.** cause_rank: rank of the best cause link; best_cause_s / best_other_s: mean link score of the best "
        "cause link and of the best other link; pre_false_positive: as prefault_steps_s_ge2 above, for this fault."])
    out = Path(dir_b).parent / "link_score_baseline_compare.md"
    out.write_text(text + "\n")
    df.to_csv(out.with_suffix(".csv"), index=False)
    print(text[:4000])
    print(f"\nwritten to {out}")


def plot(r):
    fig = make_subplots(rows=len(PANELS), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=[t for _, t in PANELS])
    sm, df, root = r["summary"], r["series"], r["root"]
    cause = sm[sm.touches_cause]
    others = sm[~sm.touches_cause].dropna(subset=["mean_s"]).head(N_OTHER)
    nbrs = sorted({v if c == root else c for c, v in zip(cause.caller, cause.callee)})
    for _, l in pd.concat([cause, others]).iterrows():
        sub = df[(df.caller == l.caller) & (df.callee == l.callee)]
        if l.touches_cause:
            nbr = l.callee if l.caller == root else l.caller
            color, dash = qualitative.Plotly[nbrs.index(nbr) % len(qualitative.Plotly)], "dash" if l.caller == root else "solid"
            name = f"{l.caller} → {l.callee}" if l.caller != root else f"cause → {l.callee}"
            name = name.replace(f"→ {root}", "→ cause")
        else:
            color, dash, name = "gray", "dot", f"{l.caller} → {l.callee} (other)"
        name += f"  [mean s {l.mean_s:.1f}]" if np.isfinite(l.mean_s) else "  [no score]"
        for row, (col, _) in enumerate(PANELS, start=1):
            fig.add_trace(go.Scatter(x=sub.t, y=sub[col], mode="lines", name=name, legendgroup=name, showlegend=row == 1,
                                     line=dict(color=color, width=2, dash=dash)), row=row, col=1)
    t0 = df.t.min()
    for row in range(1, len(PANELS) + 1):
        if r["baseline"] == "warm-up baseline":
            fig.add_vrect(x0=t0, x1=r["warmup_end"], fillcolor="lightblue", opacity=0.25, line_width=0, row=row, col=1)
        fig.add_vrect(x0=0, x1=r["window"], fillcolor="orange", opacity=0.12, line_width=0, row=row, col=1)
    fig.add_vline(x=0, line=dict(color="black", width=2, dash="dot"))
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_xaxes(title_text="Seconds since fault injection (end of the 30 s window)", row=len(PANELS), col=1)
    title = (f"Link anomaly score ({r['baseline']}) — {r['dataset']} {r['fold']}, fault {r['fault_type']}, run {r['run']}, cause {root}<br>"
             "<sup>solid = neighbour → cause, dash = cause → neighbour, dotted grey = the other links with the highest mean "
             f"score; {'blue band = warm-up (baseline), ' if r['baseline'] == 'warm-up baseline' else 'baseline from the calibration runs, '}"
             "orange band = incident window; [mean s] = mean link score over the incident window</sup>")
    fig.update_layout(title=title, template="plotly_white", hovermode="x unified", height=230 * len(PANELS))
    if df[["err"]].isna().all().all():
        fig.add_annotation(text="No status codes in these traces", showarrow=False, xref="x2 domain", yref="y2 domain",
                           x=0.5, y=0.5, font=dict(color="gray"))
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_faults", type=int, default=10, help="faults per dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--baseline", default="warmup", choices=["warmup", "calib"])
    ap.add_argument("--out_dir", default=None, help="default: outputs/link_score_plots (warmup), _calib (calib)")
    ap.add_argument("--compare", nargs=2, default=None, metavar=("DIR_A", "DIR_B"))
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    out = Path(a.out_dir or ("outputs/link_score_plots" + ("_calib" if a.baseline == "calib" else "")))
    cfg = yaml.safe_load(CONFIG.read_text())
    settings = {g: run_settings(r) for g, r in cfg["runs"].items()}
    faults = sample(test_faults(cfg["runs"]), a.n_faults, a.seed)
    with Pool(a.workers) as pool:
        bases = {}
        if a.baseline == "calib":
            for dataset, group, fold, path, *_ in faults:
                if (dataset, fold) not in bases:
                    bases[(dataset, fold)] = calib_baselines(group, dataset, path, settings[group], cfg["link_score"], pool)
                    print(f"calibration baseline {dataset} {fold}: {sum(b is not None for b in bases[(dataset, fold)].values())} links")
        jobs = [(*f, settings[f[1]], cfg["link_score"], bases.get((f[0], f[2]))) for f in faults]
        results = pool.map(fault_series, jobs, chunksize=1)
    label = "baseline: the run's own warm-up" if a.baseline == "warmup" else "baseline: calibration runs of the fold"
    index = [f"<html><body><h2>Link anomaly score, sampled test faults ({label})</h2>"]
    for ds in sorted({r["dataset"] for r in results}):
        (out / ds).mkdir(parents=True, exist_ok=True)
        index.append(f"<h3>{ds}</h3><ul>")
        for r in [x for x in results if x["dataset"] == ds]:
            name = f"{r['fault_type']}__{r['root']}__{r['run'].replace('/', '__')}"
            plot(r).write_html(out / ds / f"{name}.html")
            r["series"].assign(cause=r["root"]).to_csv(out / ds / f"{name}_series.csv", index=False)
            r["summary"].assign(cause=r["root"]).to_csv(out / ds / f"{name}_links.csv", index=False)
            top = r["summary"].dropna(subset=["mean_s"])
            rank = (top.reset_index(drop=True).touches_cause.idxmax() + 1) if top.touches_cause.any() else None
            index.append(f"<li><a href='{ds}/{name}.html'>{r['fault_type']} — {r['run']} (cause {r['root']})</a>; "
                         f"best-ranked cause link by mean score: {rank} of {len(top)}</li>")
            print(f"{ds:20s} {r['fault_type']:28s} {r['run'][:40]:40s} cause={r['root']:28s} links={len(r['summary'])}")
        index.append("</ul>")
    (out / "index.html").write_text("\n".join(index) + "</body></html>")
    print(f"\nwritten to {out}/ (open {out}/index.html)")


if __name__ == "__main__":
    main()
