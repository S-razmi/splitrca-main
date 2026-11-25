"""SplitRCA v3 agent protocol study (method spec Sections 5, 6 and 9).

reference          M1a: the two-round protocol on the reference inputs (pagerank_gating_study graphs.pkl / edges.pkl),
                   every fault's rank compared with scripts/reference/agent_protocol_study.py.
forward_reference  F1/F2: the forward protocol and the two aggregator-only baselines against
                   scripts/reference/protocol_forward_study.py and protocol_stages_study.py.
runs               F3/F4: every design on the saved Nov 9 runs (h5 + trace_edges.parquet + placement), oracle mode.

    OMP_NUM_THREADS=1 python scripts/agent_protocol_study.py forward_reference
    OMP_NUM_THREADS=1 python scripts/agent_protocol_study.py runs --protocol forward two_round --max_runs 2 --workers 4
"""

import argparse
import importlib.util
import json
import sys
from multiprocessing import Pool
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.agent_protocol import (  # noqa: E402
    aggregator_pagerank, blame_at_aggregator, central_push, central_solve, rank_of, simulate, simulate_forward,
)

CONFIG = Path("configs/agent_protocol.yaml")
REFERENCE = Path(__file__).resolve().parent / "reference" / "agent_protocol_study.py"


def reference_module():
    """scripts/reference/agent_protocol_study.py, loaded by path (it has the same name as this script)."""
    spec = importlib.util.spec_from_file_location("reference_agent_protocol_study", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OUT = Path("outputs/agent_protocol")


def avg5(ranks):
    return np.mean([(np.asarray(ranks) <= k) for k in range(1, 6)], axis=0)


def ac1(ranks):
    return (np.asarray(ranks) <= 1).astype(float)


def macro(df, col, f):
    return float(np.mean([f(g[col]).mean() for _, g in df.groupby("dataset")]))


def reference_functions(name, res):
    """Functions of scripts/reference/<name>.py: only its code before the main loop ('rows = []') is run."""
    path = REFERENCE.parent / f"{name}.py"
    head = path.read_text().split("\nrows = []")[0]
    ns = {"__file__": str(path), "__name__": f"reference_{name}"}
    argv, sys.argv = sys.argv, [str(path), str(res)]
    try:
        exec(compile(head, str(path), "exec"), ns)
    finally:
        sys.argv = argv
    return ns


def run_forward_reference(a, p):
    """F1 and F2: forward protocol and the two baselines against the reference scripts, every answered fault."""
    fw = reference_functions("protocol_forward_study", a.reference_inputs)
    stg = reference_functions("protocol_stages_study", a.reference_inputs)
    faults = fw["S"]
    if a.max_runs:
        faults = faults[:: max(1, len(faults) // a.max_runs)][: a.max_runs]
    f = p["forward"]
    variants = {f"hops {h}, gate {g}": (h, g) for h in (0, 1, 2) for g in (1.0, 2.0)}
    rows = []
    for s in faults:
        start = fw["starters"](s)
        if not start:
            continue
        host, rows_s = s["host"], s["edges"]
        pods = {}
        for i, g in enumerate(host):
            pods.setdefault(g, []).append(i)
        view = lambda g, onset: ({i: s["e"][i] for i in pods[g]}, [r for r in rows_s if host[r[0]] == g])
        r = dict(dataset=s["dataset"], fold=s["fold"])
        for name, (hops, gate) in variants.items():
            ref_rank, ref_msgs, ref_bytes, ref_act = fw["fwd"](s, start, hops, tau=gate)
            out = simulate_forward(host, s["z"], view, {g: (0.0, 0.0) for g in start}, f["alpha"], f["mu"], gate,
                                   p["eps_rel"], hops, 1.0, p["list_len"])
            mine = out["ranking"].index(s["root"]) + 1 if s["root"] in out["ranking"] else 99
            r[name] = mine
            r[f"{name} rank differs"] = mine != ref_rank
            r[f"{name} msgs differ"] = out["cost"]["agent_messages"] + out["active"] != ref_msgs
            r[f"{name} bytes differ"] = _ref_bytes(out) != ref_bytes
        # baselines with the reference design values (gate 2, beta 0.3)
        b0, _, _ = blame_at_aggregator(s["e"], s["z"], host, rows_s, start, 0.25, 2.0)
        c, _, _ = aggregator_pagerank(s["e"], s["z"], host, rows_s, start, 0.6, 0.3, 0.25, 2.0)
        for name, order, kind in (("blame_at_aggregator", b0, "B0"), ("aggregator_pagerank", c, "C")):
            r[name] = order.index(s["root"]) + 1 if s["root"] in order else 99
            r[f"{name} rank differs"] = r[name] != stg["stage"](s, start, kind)[0]
        rows.append(r)
    df = pd.DataFrame(rows)
    checks = [c for c in df.columns if c.endswith("differ") or c.endswith("differs")]
    rep = df[df.fold != "fold0"]
    show = lambda d, c: f"{macro(d, c, avg5):.3f} / {macro(d, c, ac1):.3f}"
    lines = [f"# F1 and F2: forward protocol and baselines against the reference ({len(df)} answered faults)", "",
             "| row | mine, folds 1+2 | mine, fold 0 |", "|---|---|---|"]
    for name in list(variants) + ["blame_at_aggregator", "aggregator_pagerank"]:
        lines.append(f"| {name} | {show(rep, name)} | {show(df[df.fold == 'fold0'], name)} |")
    lines += ["", "| check | faults that differ from the reference |", "|---|---|"]
    lines += [f"| {c} | {int(df[c].sum())} |" for c in checks]
    lines += ["", "**Terms.** Cells are the 6-dataset macro Avg@5 / AC@1 over answered faults. 'hops h, gate g' is the "
              "forward protocol with h message hops and blame on links with weight above g; hops 1, gate 1 is the "
              "default. 'rank differs' counts faults where my rank of the cause differs from the reference script's. "
              "'msgs differ' compares agent-to-agent messages plus one report per active agent (the reference count). "
              "'bytes differ' compares the reference byte model (header 64 B, entry 12 B, report 164 B per active agent). "
              "The baselines use the reference design values (gate 2, beta 0.3)."]
    text = "\n".join(lines)
    out = OUT / f"f1_f2_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    df.to_csv(out / "per_fault.csv", index=False)
    (out / "summary.md").write_text(text + "\n")
    print(text)
    print(f"\nwritten to {out}")


def _ref_bytes(out):
    """Reference byte model: header 64 B and 12 B per entry per agent message, 64 + 100 B report per active agent."""
    return 64 * out["cost"]["agent_messages"] + 12 * out["cost"]["agent_entries"] + (64 + 100) * out["active"]


def links_with_blame(edges, tau, mu):
    """Reference links (caller, callee, severity) -> protocol links with blame mu * ln(severity) above tau."""
    return [(c, v, sev, mu * np.log(sev) if sev > tau else 0.0) for c, v, sev in edges]


def reference_fault(s, R, p, caps):
    """Ranks of one reference fault with my functions, next to the reference script's ranks (R: reference module)."""
    links = links_with_blame(s["edges"], p["tau"], p["mu"])
    host = s["host"]
    pods = {}
    for i, g in enumerate(host):
        pods.setdefault(g, []).append(i)

    def view(g, onset):
        return {i: s["e"][i] for i in pods[g]}, [l for l in links if host[l[0]] == g]

    y_solve = central_solve(s["e"], links, p["alpha"], p["beta"])
    y_push, pushes = central_push(s["e"], links, p["alpha"], p["beta"], p["eps_rel"])
    r = dict(dataset=s["dataset"], fold=s["fold"], ft=s["ft"],
             local=rank_of(s["z"], s["z"], s["root"]), ref_local=R.rank_of(s["z"], s["z"], s["root"]),
             central=rank_of(y_solve, s["z"], s["root"]), ref_central=R.rank_of(R.central(s), s["z"], s["root"]),
             central_push=rank_of(y_push, s["z"], s["root"]),
             push_vs_solve=float(np.max(np.abs(y_push - y_solve)) / max(np.max(np.abs(y_solve)), 1e-12)))
    start = sorted({host[i] for i in R.alarmed_pods(s)} | {host[c] for c, v, sev in s["edges"] if sev > p["tau"]})
    r["answered"] = bool(start)
    for name, rounds in caps.items():
        if not start:
            r[name] = r[f"ref {name}"] = 99
            continue
        out = simulate(host, s["z"], view, {g: (0.0, 0.0) for g in start}, p["alpha"], p["beta"], p["eps_rel"],
                       rounds, "incident", 1.0, p["list_len"])
        r[name] = out["ranking"].index(s["root"]) + 1 if s["root"] in out["ranking"] else 99
        r[f"ref {name}"] = R.simulate(s, start, max_rounds=rounds)[0]
        if rounds == 2:
            r.update({f"2r {k}": v for k, v in out["cost"].items()}, **{"2r time": out["time_to_answer"]})
    return r


def run_reference(a, p):
    R = reference_module()
    faults = R.load(Path(a.reference_inputs))
    if a.max_runs:
        faults = faults[:: max(1, len(faults) // a.max_runs)][: a.max_runs]
    caps = {"1 round": 1, "2 rounds": 2, "3 rounds": 3, "5 rounds": 5, "until quiet": None}
    df = pd.DataFrame([reference_fault(s, R, p, caps) for s in faults])
    rep = df[df.fold != "fold0"]
    lines = [f"# M1a: my protocol functions on the reference inputs ({len(df)} faults)", "",
             "| row | mine, answered, folds 1+2 | reference | mine, all faults, folds 1+2 | reference | faults with a different rank |",
             "|---|---|---|---|---|---|"]
    show = lambda d, c: f"{macro(d, c, avg5):.3f} / {macro(d, c, ac1):.3f}"
    for c in ["local", "central"] + list(caps):
        ans = rep[rep.answered]
        lines.append(f"| {c} | {show(ans, c)} | {show(ans, 'ref ' + c if c in caps else 'ref_' + c)} | {show(rep, c)} | "
                     f"{show(rep, 'ref ' + c if c in caps else 'ref_' + c)} | "
                     f"{int((df[c] != df['ref ' + c if c in caps else 'ref_' + c]).sum())} |")
    lines += ["", f"Central push (eps = {p['eps_rel']} x total start) against the linear solve: largest relative score "
              f"difference {df.push_vs_solve.max():.2e}; faults whose rank differs {int((df.central_push != df.central).sum())}.",
              "", f"Cost per answered fault, 2 rounds (payload bytes): messages {df.loc[df.answered, '2r messages'].mean():.2f}, "
              f"reports {df.loc[df.answered, '2r report_messages'].mean():.2f}, bytes {df.loc[df.answered, '2r bytes'].mean():.0f}, "
              f"pushes {df.loc[df.answered, '2r pushes'].mean():.2f}, time to answer {df.loc[df.answered, '2r time'].mean():.2f} d.",
              "", "**Terms.** Each cell is the 6-dataset macro Avg@5 / AC@1. 'Answered' faults are those where at least one "
              "agent starts on its own (reference alarm proxy or a link with severity > 2); 'all faults' counts the others "
              "as a miss. 'local' ranks by the mean z-score, 'central' is the exact linear solve of the same scores, and the "
              "round rows are the agent protocol with that round cap counted per incident (as the reference). The last "
              "column counts faults where my rank and the reference rank differ (must be 0)."]
    text = "\n".join(lines)
    out = OUT / f"m1a_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    df.to_csv(out / "per_fault.csv", index=False)
    (out / "summary.md").write_text(text + "\n")
    print(text)
    print(f"\nwritten to {out}")


# --- Saved runs (F3 / F4): node_loss_map h5 + trace_edges.parquet + placement, oracle mode ----------------------------

NETWORK = {"delay", "loss", "network-bandwidth", "network-corrupt", "network-delay", "network-loss", "network-partition"}
SETTING_KEYS = ["window_size", "horizon", "input_freq", "rca_window", "rca_pre_trigger_sec", "warmup_steps", "ad_spot_q", "ad_spot_level",
                "ad_spot_min_peaks", "ad_node_quantile", "ad_calib_fraction", "seed"]
PLACEMENT_CACHE = OUT / "placement_cache"
TABLE_FILES = {"joined": "trace_edges.parquet", "local": "trace_edges_local.parquet"}


def unnamed_rows(table, offsets, Lsec, names, idx):
    """{offset: [(caller, None, severity)]} for unnamed calls, one row per (caller, span name) group (local table)."""
    from preprocess.trace_edges import _summarize_edge_windows

    t = pd.read_parquet(table, columns=["t", "caller", "kind", "group", "lat", "named"])
    t = t[~t["named"] & t["caller"].isin(names)]
    t = t[(t["t"] >= min(offsets) - Lsec) & (t["t"] < max(offsets) + Lsec)]  # only calls inside some window
    out = {o: [] for o in offsets}
    if t.empty:
        return out
    t = t.assign(callee="unnamed:" + t["group"].astype(str))
    for o, summary in _summarize_edge_windows(t, str(table), list(offsets), Lsec).items():
        s = summary[(summary["pre_calls"] > 0) & (summary["post_calls"] > 0) & (summary["pre_latency_p95"] > 0)]
        out[o] = [(idx[r.caller], None, float(r.post_latency_mean / r.pre_latency_p95)) for r in s.itertuples(index=False)]
    return out


def run_settings(run_root):
    """Settings of a saved run, read from its repeats_avg_report.txt."""
    import re

    text = (Path(run_root) / "repeats_avg_report.txt").read_text()
    s = {k: re.search(rf"^  {k}: (\S+)$", text, re.M).group(1) for k in SETTING_KEYS}
    from utils.utils import freq_to_seconds
    return {**{k: float(v) if "." in v or "e-" in v else v for k, v in s.items()}, "step": freq_to_seconds(s["input_freq"]),
            **{k: int(s[k]) for k in ("window_size", "horizon", "rca_window", "rca_pre_trigger_sec", "warmup_steps",
                                        "ad_spot_min_peaks", "seed")}}


def present_mask(g, registry):
    """[N] node in the run's node_info with a non-zero stored error (absent nodes get zero error)."""
    info = json.loads(g.attrs["node_info"])
    nll = g["per_step_nll"][:]
    return np.array([n in info and bool(np.any(nll[:, i] != 0)) for i, n in enumerate(registry)])


def service_mask(g, registry):
    info = json.loads(g.attrs["node_info"])
    return np.array([n in info and bool(info[n][1]) for n in registry])


def fit_node_thresholds(val_path, st):
    """Per-node SPOT state (or the quantile rule) fitted on the calibration runs' ad_score, as
    RCAClient._detection_threshold (ad_threshold=spot)."""
    from model.scoring import fit_local_threshold, fit_spot, spot_peaks
    from preprocess.misc import calibration_indices

    with h5py.File(val_path, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        groups = {int(k): f[ft][k] for ft in f for k in f[ft]}
        calib = calibration_indices(len(groups), st["ad_calib_fraction"], st["seed"])
        normal = []
        for i in calib:
            g = groups[i]
            onset = int(g.attrs["t_fault"]) - st["window_size"]
            mon = present_mask(g, registry) & service_mask(g, registry)
            normal.append((torch.from_numpy(g["ad_score_hist"][:])[st["warmup_steps"]:onset], mon))
    fits = []
    for n in range(len(registry)):
        runs = [sc[:, n] for sc, mon in normal if mon[n]]
        if not runs:
            fits.append(None)
        elif len(spot_peaks(runs, st["ad_spot_level"])[2]) < st["ad_spot_min_peaks"]:
            fits.append(("local", *fit_local_threshold(runs, st["ad_node_quantile"])))
        else:
            fits.append(("spot", fit_spot(runs, st["ad_spot_level"], st["ad_spot_q"], registry[n])))
    return registry, fits


def node_alarms(score, monitored, fits, st):
    """[T, N] per-node alarm (persistent exceedance of the node's own threshold), as RCAClient._run_threshold + detect."""
    from model.scoring import fit_local_threshold, persistent_hot, spot_stream

    T, N = score.shape
    warmup = st["warmup_steps"]
    thresh = torch.full((T, N), float("inf"), dtype=torch.float64)
    k = torch.ones(N, dtype=torch.long)
    for n in np.nonzero(monitored)[0]:
        fit = fits[n]
        if fit is None:
            t, kn = fit_local_threshold([score[:warmup, n]], st["ad_node_quantile"])
            thresh[:, n], k[n] = t, kn
        elif fit[0] == "local":
            thresh[:, n], k[n] = fit[1], fit[2]
        else:
            thresh[:, n], k[n] = spot_stream(score[:, n], fit[1], warmup, st["ad_spot_q"]), fit[1]["k"]
    s = score.double().clone()
    s[:warmup] = -float("inf")
    return (persistent_hot(s, thresh, k) & torch.from_numpy(monitored).unsqueeze(0)).numpy()


def raw_dirs():
    """{processed run dir: raw source} for every dataset (scripts/fault_signal_check.jobs_for)."""
    from scripts.fault_signal_check import DATASETS, jobs_for

    out = {}
    for ds in DATASETS:
        for _, seq, raw in jobs_for(ds, None):
            out[str(seq.parent.resolve())] = raw
    return out


def processed_dir(group, dataset, g):
    run, root, fault = str(g.attrs["run"]), str(g.attrs["root_cause"]), str(g.attrs["fault_type"])
    if group == "RCABENCH":
        (m,) = Path("processed_data/RCABENCH/RCABENCH").glob(f"*/{run}")
        return m
    if group.startswith("RE2"):
        return Path("processed_data/RE2") / dataset / f"{root}_{fault}" / run
    fault_dir, run_id = run.rsplit("_", 1)
    return Path("processed_data/MICROCERL") / dataset / fault_dir / run_id


def cached_placement(group, dataset, run_dir, raw, names):
    """{node: (worker, flag)} of a run, cached as JSON (reading RCABench metrics is the slow part)."""
    from preprocess.placement import placement

    path = PLACEMENT_CACHE / dataset / (str(run_dir).replace("/", "__") + ".json")
    if path.is_file():
        pl = json.loads(path.read_text())
        if set(names) <= set(pl):
            return {n: tuple(pl[n]) for n in names}
    pl = placement(group, raw, names, all_apps=dataset.endswith("-ALL"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pl))
    return pl


def link_alarm_series(parquet, names, host, onset, T, st, p):
    """{agent: [T] bool} rolling stand-in link alarm (plan feedback A6): at step j, an own outgoing link alarms when its
    mean caller-side latency in [end_j - C, end_j) (at least link_check_min_calls calls) divided by its p95 latency in
    [end_j - C - L, end_j - C) is above link_alarm_severity; end_j = (j - onset + 1) * step as scripts/edge_alarm.py.
    Rows of one pair with several kinds take the largest ratio. Steps in the warm-up never alarm."""
    C, step, Lsec = p["link_check_sec"], st["step"], st["rca_window"] * st["step"]
    edges = pd.read_parquet(parquet, columns=["t", "caller", "callee", "kind", "lat"])
    edges = edges[edges.caller.isin(names) & edges.callee.isin(names) & (edges.caller != edges.callee)]
    ends = (np.arange(T) - onset + 1) * step
    steps = np.arange(T) >= st["warmup_steps"]
    ratio = {}
    for (c, v, _), g in edges.groupby(["caller", "callee", "kind"], sort=True):
        g = g.sort_values("t")
        t, lat = g["t"].to_numpy(float), g["lat"].to_numpy(float)
        cs = np.concatenate([[0.0], np.cumsum(lat)])
        lo, hi, blo = np.searchsorted(t, ends - C), np.searchsorted(t, ends), np.searchsorted(t, ends - C - Lsec)
        r = np.full(T, np.nan)
        for j in np.nonzero(steps & (hi - lo >= p["link_check_min_calls"]) & (lo > blo))[0]:
            p95 = np.quantile(lat[blo[j]:lo[j]], 0.95)
            if p95 > 0:
                r[j] = (cs[hi[j]] - cs[lo[j]]) / (hi[j] - lo[j]) / p95
        ratio[(c, v)] = np.fmax(ratio.get((c, v), np.full(T, np.nan)), r)
    out = {}
    for (c, _), r in ratio.items():
        h = host[names.index(c)]
        out[h] = out.get(h, np.zeros(T, dtype=bool)) | (np.nan_to_num(r) > p["link_alarm_severity"])
    return out


def link_score_grid(table, names, idx, host, pods, onset_gt, T, st, p, fw, agent_onset, rows_at, zbar_cache, zmix,
                    starts, d, root):
    """Forward protocol with link-score blame (spec 11.1) for every (gate, mu_z, g) of the grid. Blame of an own link =
    mu_z x its mean link score over the agent's window; gate 'sev': the link also needs severity above the forward
    blame gate; gate 'g<g>': the mean link score must be at least g (a link without severity, e.g. vanished, then blames
    both ends but takes no part in PageRank). PageRank weights stay the severity."""
    from model.link_score import link_series, link_z, window_mean

    ls = p["link_score"]
    calls = pd.read_parquet(table, columns=["t", "caller", "callee", "lat", "err"])
    calls = calls[calls["callee"].notna() & calls["caller"].isin(names) & calls["callee"].isin(names)
                  & (calls["caller"] != calls["callee"])]
    series = link_series(calls, onset_gt, T, st["step"], ls["roll_sec"], ls["min_calls"], ls["lat_stat"])
    score = {(idx[c], idx[v]): link_z(x, st["warmup_steps"], ls["floors"], cap=ls["cap"]) for (c, v), x in series.items()}
    sbar = {o: {k: window_mean(sv, o, st["rca_window"]) for k, sv in score.items()} for o in set(agent_onset.values())}
    sev = {o: {(c, v): w for c, v, w in rows_at[o] if v is not None} for o in sbar}
    out = {"ls_links": len(score), "ls_links_scored": int(np.mean([np.isfinite(list(m.values())).sum() for m in sbar.values()]))}
    gates = [("sev", None)] + [(f"g{g}", g) for g in ls["g_grid"]]
    for gate, g in gates:
        for mu in ls["mu_grid"]:
            def view(h, o, gate=gate, g=g, mu=mu):
                blame = {}
                for (c, v), m in sbar[o].items():
                    if host[c] != h or not np.isfinite(m):
                        continue
                    if (gate == "sev" and sev[o].get((c, v), 0.0) > fw["blame_gate"]) or (g is not None and m >= g):
                        blame[(c, v)] = mu * m
                return ({i: max(zbar_cache[o][i], 0.0) for i in pods[h]}, [x for x in rows_at[o] if host[x[0]] == h], blame)
            res = simulate_forward(host, zmix, view, starts, fw["alpha"], fw["mu"], fw["blame_gate"], p["eps_rel"],
                                   fw["hops"], d, p["list_len"])
            out[f"ls_{gate}_mu{mu}"] = res["ranking"].index(root) + 1 if root in res["ranking"] else 99
    return out


# --- Link detector (spec 11.2, plan feedback A7) ---------------------------------------------------------------------

def named_calls(table, names):
    calls = pd.read_parquet(table, columns=["t", "caller", "callee", "lat", "err"])
    return calls[calls["callee"].notna() & calls["caller"].isin(names) & calls["callee"].isin(names)
                 & (calls["caller"] != calls["callee"])]


DET_COMPONENTS = {"lat": 0, "err": 1, "drop": 2}


def agent_link_stats(table, names, host, onset, T, st, p, base=None):
    """{agent: [T, 3] (m_lat, m_err, m_drop)}: the largest uncapped z_lat, z_err and z_drop over the agent's own
    outgoing links (z_drop is positive when fewer calls arrive); -inf
    where none of its links is known. Each link is z-scored against the run's own warm-up steps (base None) or against
    base[(caller, callee)], a baseline pooled over the calibration runs (a link missing there has no score). Returns
    (stats, number of links, links without a baseline)."""
    from model.link_score import link_series, link_z, score

    ls = p["link_score"]
    out, n_links, missing = {}, 0, 0
    for (c, v), x in link_series(named_calls(table, names), onset, T, st["step"], ls["roll_sec"], ls["min_calls"], ls["lat_stat"]).items():
        n_links += 1
        if base is None:
            z = link_z(x, st["warmup_steps"], ls["floors"], uncapped=True)
        else:
            missing += (c, v) not in base
            z = score(x, base.get((c, v)), ls["floors"], uncapped=True)
        h = host[names.index(c)]
        with np.errstate(invalid="ignore"):
            out[h] = np.fmax(out.get(h, np.full((T, 3), np.nan)), z)
    return {h: np.where(np.isnan(m), -np.inf, m) for h, m in out.items()}, n_links, missing


def calib_run(job):
    """(names, host, run_dir, onset, T) of one calibration run."""
    group, dataset, val_path, ft, key, st, raw, p, a = job[:9]
    with h5py.File(val_path, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        g = f[ft][key]
        info = json.loads(g.attrs["node_info"])
        onset = int(g.attrs["t_fault"]) - st["window_size"]
        T = g["z_rca_hist"].shape[0]
        run_dir = processed_dir(group, dataset, g)
    names = [n for n in registry if n in info]
    pl = cached_placement(group, dataset, run_dir, raw, names)
    return names, [pl[n][0] for n in names], run_dir, onset, T


def calib_link_values(job):
    """{(caller, callee): raw link series [onset, 3]} of one calibration run on its fault-free steps [0, onset)."""
    from model.link_score import link_series

    names, _, run_dir, onset, T = calib_run(job)
    st, p, a = job[5], job[7], job[8]
    ls = p["link_score"]
    series = link_series(named_calls(run_dir / TABLE_FILES[a.table], names), onset, T, st["step"], ls["roll_sec"], ls["min_calls"], ls["lat_stat"])
    return {k: x[:onset] for k, x in series.items()}


def calib_link_stats(job):
    """Agent statistics (m_lat, m_err, m_drop) of one calibration run on its normal steps [warmup, onset): three lists
    of 1-D arrays, one per agent, with the steps where no link is known left out. job[9]: pooled link baselines or None."""
    names, host, run_dir, onset, T = calib_run(job)
    st, p, a, base = job[5], job[7], job[8], job[9]
    stats, _, _ = agent_link_stats(run_dir / TABLE_FILES[a.table], names, host, onset, T, st, p, base)
    normal = [m[st["warmup_steps"]:onset] for m in stats.values()]
    return [[x[np.isfinite(x)] for x in (m[:, j] for m in normal)] for j in range(3)]


def fit_link_detector(runs, st, rule, name):
    """Threshold of one agent statistic, fitted on the pooled calibration values (runs: list of 1-D arrays).
    rule 'spot': SPOT with the node-alarm settings (quantile rule below ad_spot_min_peaks peaks); 'quantile': the 0.99
    quantile. Persistence k = longest calibration run above the threshold + 1. None when there are too few values."""
    from model.scoring import fit_local_threshold, fit_spot, spot_peaks

    runs = [torch.from_numpy(r).double() for r in runs if len(r)]
    if sum(len(r) for r in runs) < 2:
        return None
    if rule == "quantile":
        return ("fixed", *fit_local_threshold(runs, 0.99))
    if len(spot_peaks(runs, st["ad_spot_level"])[2]) < st["ad_spot_min_peaks"]:
        return ("fixed", *fit_local_threshold(runs, st["ad_node_quantile"]))
    return ("spot", fit_spot(runs, st["ad_spot_level"], st["ad_spot_q"], name))


def detector_alarm(stat, fit, st):
    """[T] persistent alarm of one agent statistic; steps where no link is known never alarm and do not update SPOT."""
    from model.scoring import persistent_hot, spot_stream

    T = len(stat)
    if fit is None:
        return np.zeros(T, dtype=bool)
    warmup = st["warmup_steps"]
    thresh = np.full(T, np.inf)
    known = np.nonzero(np.isfinite(stat))[0]
    if fit[0] == "fixed":
        thresh[known], k = fit[1], fit[2]
    else:
        start = int((known < warmup).sum())
        thresh[known] = spot_stream(torch.from_numpy(stat[known]), fit[1], start, st["ad_spot_q"]).numpy()
        k = fit[1]["k"]
    x = stat.copy()
    x[:warmup] = -np.inf
    return persistent_hot(torch.from_numpy(x)[:, None], torch.from_numpy(thresh)[:, None], torch.tensor([k]))[:, 0].numpy()


def first_at_or_after(mask, start):
    hit = np.nonzero(mask[start:])[0]
    return int(hit[0]) + start if len(hit) else None


def fault_rows(job):
    """Every design on one saved test fault. Oracle mode: every window starts at the true fault time. Alarm mode: each
    agent starts at its own first alarm at or after the fault, with its own window."""
    from math import ceil

    from model.trace_pagerank import trace_edge_weights
    from preprocess.trace_edges import build_window_edge_summaries_from_parquet

    group, dataset, fold, path, ft, key, st, fits, raw, p, a, det = job
    with h5py.File(path, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        g = f[ft][key]
        info = json.loads(g.attrs["node_info"])
        onset_gt = int(g.attrs["t_fault"]) - st["window_size"]
        z_hist, score = g["z_rca_hist"][:], torch.from_numpy(g["ad_score_hist"][:])
        monitored = present_mask(g, registry) & service_mask(g, registry)
        stored_pred = g["step_pred"][:].astype(bool)
        run_dir = processed_dir(group, dataset, g)
        root_name, run = str(g.attrs["root_cause"]), str(g.attrs["run"])
    T, L, step, warmup = z_hist.shape[0], st["rca_window"], st["step"], st["warmup_steps"]
    alarms = node_alarms(score, monitored, fits, st)
    names = [n for n in registry if n in info]  # as the reference graphs (stage_a_features.py)
    pos = {n: i for i, n in enumerate(registry)}
    idx = {n: i for i, n in enumerate(names)}
    root = idx[root_name]
    pl = cached_placement(group, dataset, run_dir, raw, names)
    host = [pl[n][0] for n in names]
    flags = {fl for n in names for _, fl in [pl[n]] if fl}
    pods = {}
    for i, h in enumerate(host):
        pods.setdefault(h, []).append(i)
    sec = lambda j: (j - onset_gt + st["horizon"] - 1) * step  # seconds from the fault to the start of step j
    zbar_at = lambda o: np.array([z_hist[o:o + L, pos[n]].mean() for n in names])
    tr, fw, bl = p["two_round"], p["forward"] | ({"hops": a.hops} if a.hops is not None else {}) | (
        {"blame_gate": a.blame_gate} if a.blame_gate is not None else {}), p["baselines"]

    # --- when each agent starts, and the window it uses ---
    node_agent = {h: alarms[:, [pos[names[i]] for i in pods[h]]].any(axis=1) for h in pods}
    r = dict(group=group, dataset=dataset, fold=fold, fault_type=ft, network=ft in NETWORK, run=run, root=root_name,
             n_pods=len(names), n_hosts=len(pods), flags=";".join(sorted(flags)), root_flag=pl[root_name][1],
             copies_nodes=";".join(n for n in names if pl[n][1] == "copies"),
             alarm_check_mismatch=int((alarms.any(axis=1) != stored_pred).sum()))
    if a.mode == "oracle":
        onsets = {onset_gt}
    else:
        if a.link_alarm == "severity":
            link_agent = link_alarm_series(run_dir / TABLE_FILES[a.table], names, host, onset_gt, T, st, p)
        elif a.link_alarm.startswith("detector"):
            stats, n_links, missing = agent_link_stats(run_dir / TABLE_FILES[a.table], names, host, onset_gt, T, st, p,
                                                       det["base"])
            link_agent = {h: np.logical_or.reduce([detector_alarm(m[:, DET_COMPONENTS[c]], det[c], st)
                                                   for c in a.detector_components])
                          for h, m in stats.items()}
            r.update(det_links=n_links, det_links_without_baseline=missing)
        else:
            link_agent = {}
        any_agent = {h: node_agent[h] | link_agent.get(h, False) for h in pods}
        first = {h: first_at_or_after(m, onset_gt) for h, m in any_agent.items()}
        first = {h: j for h, j in first.items() if j is not None}
        pre_steps = ceil(st["rca_pre_trigger_sec"] / step)
        agent_onset = {h: max(warmup, j - pre_steps) for h, j in first.items()}
        node_first = first_at_or_after(alarms.any(axis=1), onset_gt)
        link_any = np.zeros(T, dtype=bool)
        for m in link_agent.values():
            link_any |= m
        link_first = first_at_or_after(link_any, onset_gt)
        pre = slice(warmup, onset_gt)
        pre_active = {h for h, j in first.items() if j == onset_gt and onset_gt > 0 and any_agent[h][onset_gt - 1]}
        t_sys = min(first.values()) if first else None
        r.update(detected=bool(first), delay_s=(t_sys - onset_gt) * step if first else np.nan,
                 node_detected=node_first is not None, node_delay_s=(node_first - onset_gt) * step if node_first is not None else np.nan,
                 link_detected=link_first is not None, link_delay_s=(link_first - onset_gt) * step if link_first is not None else np.nan,
                 fa_node=float(alarms[pre].any(axis=1).mean()), fa_link=float(link_any[pre].mean()),
                 fa_any=float((alarms[pre].any(axis=1) | link_any[pre]).mean()), n_pre_active=len(pre_active),
                 pre_active_first=bool(first) and min(first, key=first.get) in pre_active)
        sys_onset = max(warmup, t_sys - pre_steps) if first else None
        onsets = set(agent_onset.values()) | ({sys_onset} if first else set())
    offsets = {o: sec(o) for o in onsets}
    table = run_dir / TABLE_FILES[a.table]
    summaries = build_window_edge_summaries_from_parquet(table, sorted(set(offsets.values())), L * step,
                                                         set(registry)) if onsets else {}
    unnamed = unnamed_rows(table, set(offsets.values()), L * step, names, idx) \
        if (a.table == "local" and a.unnamed_blame == "caller" and onsets) else {}
    if a.table == "local":  # share of client spans in the incident window at the fault that have no callee name
        tl = pd.read_parquet(table, columns=["t", "named"])
        w = tl[(tl["t"] >= 0) & (tl["t"] < L * step)]
        r["unnamed_share"] = float((~w["named"]).mean()) if len(w) else np.nan
    rows_at, zbar_cache = {}, {}
    for o in onsets:
        pairs = trace_edge_weights(summaries[offsets[o]], set(names), "latency")
        rows_at[o] = [(idx[x.caller], idx[x.callee], float(x.severity)) for x in pairs.itertuples(index=False)] \
            + unnamed.get(offsets[o], [])
        zbar_cache[o] = zbar_at(o)
    if a.mode == "oracle":
        alarmed = {h for h in pods if node_agent[h][onset_gt:onset_gt + L].any()}
        linked = {host[c] for c, v, sev in rows_at[onset_gt] if v is not None and sev > p["link_alarm_severity"]}
        agent_onset = {h: onset_gt for h in sorted(alarmed | linked)}
        sys_onset = onset_gt
    starters = sorted(agent_onset)
    starts = {h: (sec(o + L), o) for h, o in agent_onset.items()}  # an agent starts when its window closes
    d = a.d if a.d is not None else (st["step"] if a.d_step else p["d"])

    # per pod: evidence and links from the window of its own agent (started agents), else the system window
    ref = zbar_cache[sys_onset] if sys_onset is not None else np.zeros(len(names))
    zmix = ref.copy()
    for h, o in agent_onset.items():
        zmix[pods[h]] = zbar_cache[o][pods[h]]
    emix = np.maximum(zmix, 0.0)
    rows_mix = [x for h, o in agent_onset.items() for x in rows_at[o] if host[x[0]] == h]
    blame2 = lambda rows: [(c, v, sev, tr["mu"] * np.log(sev) if sev > tr["tau"] else 0.0) for c, v, sev in rows]

    def fwd_view(h, o):
        return {i: max(zbar_cache[o][i], 0.0) for i in pods[h]}, [x for x in rows_at[o] if host[x[0]] == h]

    def two_view(h, o):
        return {i: max(zbar_cache[o][i], 0.0) for i in pods[h]}, [x for x in blame2(rows_at[o]) if host[x[0]] == h]

    t_close = min((s for s, _ in starts.values()), default=np.nan)
    r.update(answered=bool(starters), starters=len(starters), root_host_starts=host[root] in starters,
             n_links=sum(v is not None for _, v, _ in rows_at[sys_onset]) if sys_onset is not None else 0,
             flagged=any(pl[n][1] for n in names if n == root_name or ref[idx[n]] > 0), first_close_s=t_close)
    if sys_onset is not None:
        zs, es = zbar_cache[sys_onset], np.maximum(zbar_cache[sys_onset], 0.0)
        r.update(anomaly=rank_of(zs, zs, root),
                 central=rank_of(central_solve(es, blame2(rows_at[sys_onset]), tr["alpha"], tr["beta"]), zs, root))
    else:
        r.update(anomaly=99, central=99)

    variants = {"forward": fw, "forward_gate2": fw | {"blame_gate": 2.0}, "forward_alpha0": fw | {"alpha": 0.0}}
    for name, v in variants.items():
        if name != "forward" and "forward" not in a.protocol:
            continue
        if not starters:
            r[name] = 99
            continue
        out = simulate_forward(host, zmix, fwd_view, starts, v["alpha"], v["mu"], v["blame_gate"], p["eps_rel"],
                               v["hops"], d, p["list_len"])
        rk = out["ranking"]
        r[name] = rk.index(root) + 1 if root in rk else 99
        if name == "forward":
            c = out["cost"]
            r.update({
                "fwd_agent_msgs": c["agent_messages"], "fwd_reports": c["report_messages"], "fwd_pushes": c["pushes"],
                "fwd_bytes": HEADER_C * c["agent_messages"] + 8 * c["agent_entries"] + (HEADER_C + 60) * c["report_messages"],
                "fwd_bytes_reference": 64 * c["agent_messages"] + 12 * c["agent_entries"] + 164 * out["active"],
                "fwd_active": out["active"], "fwd_time_s": out["time_to_answer"], "fwd_time_d": out["time_to_answer"] / d,
                "fwd_final_s": t_close + out["time_to_answer"],
                "fwd_restarts": c["restarts"], "fwd_verdict_right": out["verdict"] == host[root],
                "fwd_cause_in_own_first_list": bool(out["starter_of"].get(host[root])) and root in out["first"][host[root]],
            })
    if a.blame == "link_score" and starters:
        r.update(link_score_grid(run_dir / TABLE_FILES[a.table], names, idx, host, pods, onset_gt, T, st, p, fw,
                                 agent_onset, rows_at, zbar_cache, zmix, starts, d, root))
    if "two_round" in a.protocol:
        if starters:
            out = simulate(host, zmix, two_view, starts, tr["alpha"], tr["beta"], p["eps_rel"], tr["rounds"], tr["cap"], d,
                           p["list_len"])
            rk = out["ranking"]
            c = out["cost"]
            r.update({"two_round": rk.index(root) + 1 if root in rk else 99, "two_agent_msgs": c["messages"],
                      "two_reports": c["report_messages"], "two_bytes": c["bytes"], "two_time_s": out["time_to_answer"],
                      "two_time_d": out["time_to_answer"] / d, "two_final_s": t_close + out["time_to_answer"],
                      "two_pushes": c["pushes"]})
        else:
            r["two_round"] = 99
    if starters:
        o, n_pod, n_extra = blame_at_aggregator(emix, zmix, host, rows_mix, starters, bl["mu"], bl["blame_gate"], p["list_len"])
        r.update(blame_at_aggregator=o.index(root) + 1 if root in o else 99, b0_msgs=len(starters),
                 b0_bytes=HEADER_C * len(starters) + 12 * n_pod + 8 * n_extra)
        o, n_pod, n_link = aggregator_pagerank(emix, zmix, host, rows_mix, starters, bl["alpha"], bl["beta"], bl["mu"],
                                               bl["blame_gate"])
        r.update(aggregator_pagerank=o.index(root) + 1 if root in o else 99, c_msgs=len(starters),
                 c_bytes=HEADER_C * len(starters) + 12 * n_pod + 20 * n_link)
    else:
        r["blame_at_aggregator"] = r["aggregator_pagerank"] = 99
    if a.eval == "fernando":
        r.update(fernando_ranks(names, root, root_name, host, zmix, zbar_cache, sys_onset, rows_at, blame2, tr, starters,
                                lambda v: simulate_forward(host, zmix, fwd_view, starts, v["alpha"], v["mu"], v["blame_gate"],
                                                           p["eps_rel"], v["hops"], d, len(names)),
                                fw, emix, rows_mix, bl))
    return r


FERNANDO_ROWS = ["anomaly", "blame_only", "forward", "aggregator_pagerank", "central"]


def mc_match(key, root):
    """MicroCERCL's root-cause match (util/utils.py top_k_node): both or neither name contains 'edge', and one name
    contains the other."""
    return ("edge" in root) == ("edge" in key) and (key in root or root in key)


def fernando_ranks(names, root, root_name, host, zmix, zbar_cache, sys_onset, rows_at, blame2, tr, starters, run_forward,
                   fw, emix, rows_mix, bl):
    """Evaluation of Fernando et al. / MicroCERCL: a full ranking of every candidate per design (agents report all their
    pods, for evaluation only; pods of agents that never started follow by anomaly score); the cause's rank under the
    MicroCERCL substring rule (fe_<row>) and exactly (fe_<row>_exact); a fault with no answer gives rank = number of
    candidates. Also: pods of other applications among forward's top 5, and how many of them share the cause's host."""
    n = len(names)
    rest = lambda first: list(first) + sorted(set(range(n)) - set(first), key=lambda i: (-zmix[i], i))
    orders = {}
    if sys_onset is not None:
        zs = zbar_cache[sys_onset]
        orders["anomaly"] = sorted(range(n), key=lambda i: (-zs[i], i))
        y = central_solve(np.maximum(zs, 0.0), blame2(rows_at[sys_onset]), tr["alpha"], tr["beta"])
        orders["central"] = sorted(range(n), key=lambda i: (-y[i], -zs[i], i))
    if starters:
        orders["forward"] = rest(run_forward(fw)["ranking"])
        orders["blame_only"] = rest(run_forward(fw | {"alpha": 0.0})["ranking"])
        o, _, _ = aggregator_pagerank(emix, zmix, host, rows_mix, starters, bl["alpha"], bl["beta"], bl["mu"], bl["blame_gate"])
        orders["aggregator_pagerank"] = rest(o)
    out = {"n_candidates": n}
    for row in FERNANDO_ROWS:
        order = orders.get(row)
        out[f"fe_{row}"] = next((k + 1 for k, i in enumerate(order) if mc_match(names[i], root_name)), n) if order else n
        out[f"fe_{row}_exact"] = order.index(root) + 1 if order else n
    app = lambda i: names[i].split("/")[0] if "/" in names[i] else ""
    other = [i for i in orders.get("forward", [])[:5] if app(i) != app(root)]
    out["fe_top5_other_app"] = len(other)
    out["fe_top5_other_app_same_host"] = sum(host[i] == host[root] for i in other)
    return out


def fernando_section(df):
    """Acc@k, MAR, MRR and Avg@5 per application, every fault once (all folds), MicroCERCL match rule."""
    L = ["## Evaluation as Fernando et al. / MicroCERCL (all folds, every fault once, MicroCERCL match rule)", "",
         "| dataset | design | faults | Acc@1 | Acc@2 | Acc@3 | Acc@5 | Acc@10 | MAR | MRR | Avg@5 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds, g in df.groupby("dataset"):
        for row in FERNANDO_ROWS:
            rk = g[f"fe_{row}"].to_numpy(float)
            L.append(f"| {ds} | {row} | {len(g)} | " + " | ".join(f"{(rk <= k).mean():.3f}" for k in (1, 2, 3, 5, 10))
                     + f" | {rk.mean():.2f} | {(1 / rk).mean():.3f} | {avg5(rk).mean():.3f} |")
    L += ["", "**Terms.** Acc@k is the share of faults whose cause is among the first k candidates. MAR is the mean rank "
          "of the cause, MRR the mean of 1 / rank. Every candidate is ranked: active agents report all their pods (for "
          "evaluation only) and pods of agents that never started follow by anomaly score; a fault with no answer gives "
          "the cause the last rank (number of candidates) and stays in the denominator. A candidate matches the cause by "
          "the MicroCERCL rule: both or neither name contains 'edge', and one name contains the other. 'blame_only' is "
          "forward with alpha 0 (no PageRank). Every fault is scored once, by the model of the fold where it is a test "
          "fault; no setting is tuned.", "",
          "| dataset | faults where the exact-match rank differs (forward) | mean pods of other applications in forward's top 5 | of them on the cause's host |",
          "|---|---|---|---|"]
    for ds, g in df.groupby("dataset"):
        L.append(f"| {ds} | {int((g.fe_forward != g.fe_forward_exact).sum())} | {g.fe_top5_other_app.mean():.2f} | "
                 f"{g.fe_top5_other_app_same_host.mean():.2f} |")
    return L + [""]


HEADER_C = 18  # compact byte model: header of every message


def collect_jobs(a, p):
    """Fault jobs, and the detector fits per (fold, dataset) when a link detector is used."""
    from preprocess.misc import calibration_indices

    jobs, raws, files = [], raw_dirs(), []
    for group, run_root in p["runs"].items():
        st = run_settings(run_root)
        for fold_dir in sorted(Path(run_root).glob("*_fold*")):
            for test in sorted(fold_dir.glob("node_loss_map_*_test.h5")):
                dataset = test.name[len("node_loss_map_"):-len("_test.h5")]
                fold = fold_dir.name.split("_")[-1]
                if (not a.datasets or dataset in a.datasets) and (not a.folds or fold in a.folds):
                    files.append((group, st, fold_dir.name.split("_")[-1], dataset, test))
    det, info = {}, {}
    if a.link_alarm.startswith("detector"):
        calib_jobs, owner = [], []
        for group, st, fold, dataset, test in files:
            val = test.with_name(test.name.replace("_test.h5", "_val.h5"))
            with h5py.File(val, "r") as f:
                groups = {int(k): (ft, k) for ft in f for k in f[ft]}
                for i in calibration_indices(len(groups), st["ad_calib_fraction"], st["seed"]):
                    ft, k = groups[i]
                    calib_jobs.append((group, dataset, str(val), ft, k, st, raws[str(processed_dir(group, dataset, f[ft][k]).resolve())], p, a))
                    owner.append((fold, dataset))
        bases = {key: None for key in set(owner)}
        if a.link_baseline == "calibration":  # per-link baseline pooled over the calibration runs' fault-free steps
            from model.link_score import baseline
            with Pool(a.workers) as pool:
                values = pool.map(calib_link_values, calib_jobs, chunksize=2)
            for key in bases:
                pooled = {}
                for v, o in zip(values, owner):
                    if o == key:
                        for link, x in v.items():
                            pooled.setdefault(link, []).append(x)
                bases[key] = {link: b for link, xs in pooled.items() if (b := baseline(np.concatenate(xs))) is not None}
        with Pool(a.workers) as pool:
            res = pool.map(calib_link_stats, [j + (bases[o],) for j, o in zip(calib_jobs, owner)], chunksize=2)
        rule = "quantile" if a.link_alarm == "detector_quantile" else "spot"
        for group, st, fold, dataset, test in files:
            mine = [r for r, o in zip(res, owner) if o == (fold, dataset)]
            det[(fold, dataset)] = {c: fit_link_detector([x for r in mine for x in r[DET_COMPONENTS[c]]], st, rule,
                                                         f"{dataset} {fold} m_{c}") for c in a.detector_components}
            det[(fold, dataset)]["base"] = bases[(fold, dataset)]
            info[f"{dataset} {fold}"] = {c: (None if v is None else [v[0], float(v[1]["z"]) if v[0] == "spot" else float(v[1]),
                                              int(v[1]["k"]) if v[0] == "spot" else int(v[2])])
                                         for c, v in det[(fold, dataset)].items() if c != "base"}
            if bases[(fold, dataset)] is not None:
                info[f"{dataset} {fold}"]["links_with_baseline"] = len(bases[(fold, dataset)])
            print(f"  link detector {dataset} {fold}: {info[f'{dataset} {fold}']}", flush=True)
    for group, st, fold, dataset, test in files:
        _, fits = fit_node_thresholds(test.with_name(test.name.replace("_test.h5", "_val.h5")), st)
        with h5py.File(test, "r") as f:
            keys = [(ft, k) for ft in f for k in f[ft]]
            if a.max_runs:
                keys = keys[:: max(1, len(keys) // a.max_runs)][: a.max_runs]
            for ft, k in keys:
                rd = processed_dir(group, dataset, f[ft][k])
                jobs.append((group, dataset, fold, str(test), ft, k, st, fits, raws[str(rd.resolve())], p, a,
                             det.get((fold, dataset))))
    return jobs, info


def bootstrap_diff(df, a_col, b_col, n, seed=0):
    """Paired bootstrap of Avg@5(a) - Avg@5(b) within each dataset; returns {dataset or 'macro': (mean, lo, hi)}."""
    rng = np.random.default_rng(seed)
    out, macro_draws = {}, []
    for ds, g in df.groupby("dataset"):
        diff = avg5(g[a_col]) - avg5(g[b_col])
        draws = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)])
        out[ds] = (diff.mean(), *np.quantile(draws, [0.025, 0.975]))
        macro_draws.append(draws)
    m = np.mean(macro_draws, axis=0)
    out["macro (6)"] = (np.mean([v[0] for v in out.values()]), *np.quantile(m, [0.025, 0.975]))
    return out


def dropped_section(df_all, dropped):
    """Count of dropped runs (copies flag) per dataset, and the dropped faults with their fault types."""
    L = ["## Runs dropped (a service with copies on more than one host at the same time)", "",
         "| dataset | runs | dropped |", "|---|---|---|"]
    for ds, g in df_all.groupby("dataset"):
        L.append(f"| {ds} | {len(g)} | {int(g.run_key.isin(dropped.run_key).sum())} |")
    L += ["", "**Terms.** 'runs' counts the test faults of all folds; 'dropped' counts those left out of every table below "
          "the M1 check. Runs where a pod moved (flag 'moved') are kept with the host from just before the fault.", ""]
    if len(dropped):
        L += ["Dropped faults by fault type:", "", "| dataset | fault type | dropped | of that type |", "|---|---|---|---|"]
        for (ds, ft), g in dropped.groupby(["dataset", "fault_type"]):
            total = int(((df_all.dataset == ds) & (df_all.fault_type == ft)).sum())
            L.append(f"| {ds} | {ft} | {len(g)} | {total} |")
        L += ["", "Dropped faults:", "", "| dataset | fold | fault type | cause | run | services with copies |", "|---|---|---|---|---|---|"]
        for r in dropped.sort_values(["dataset", "fault_type", "root", "run"]).itertuples():
            L.append(f"| {r.dataset} | {r.fold} | {r.fault_type} | {r.root} | {r.run} | {r.copies_nodes} |")
        L += ["", "**Terms.** 'of that type' counts all test faults of that dataset and fault type before the drop. "
              "'services with copies' are the services whose pods were alive on more than one host before the fault.", ""]
    return L


def link_score_section(df, p):
    """Link-score blame: the grid on fold 0, the chosen setting per gate, and its results on folds 1+2."""
    show = lambda d, c: f"{macro(d, c, avg5):.3f} / {macro(d, c, ac1):.3f}" if len(d) else "-"
    f0, rep = df[df.fold == "fold0"], df[df.fold != "fold0"]
    gates = ["sev"] + [f"g{g}" for g in p["link_score"]["g_grid"]]
    mus = p["link_score"]["mu_grid"]
    L = ["## Link-score blame (spec 11.1): grid on fold 0 (6-dataset macro Avg@5, all faults)", "",
         "| gate | " + " | ".join(f"mu_z {m}" for m in mus) + " |", "|---|" + "---|" * len(mus)]
    for gt in gates:
        L.append(f"| {gt} | " + " | ".join(f"{macro(f0, f'ls_{gt}_mu{m}', avg5):.3f}" for m in mus) + " |")
    chosen = {"severity gate": max((f"ls_sev_mu{m}" for m in mus), key=lambda c: macro(f0, c, avg5)),
              "link-score gate": max((f"ls_{gt}_mu{m}" for gt in gates[1:] for m in mus), key=lambda c: macro(f0, c, avg5))}
    L += ["", "**Terms.** 'sev': an own link gives blame mu_z x its mean link score when its severity is above the "
          "forward blame gate (1). 'g<g>': it gives that blame when its mean link score is at least g, also without "
          "severity (no PageRank weight then). Forward with blame 0.25 x ln(severity) is the reference row below.", "",
          f"Chosen on fold 0: severity gate `{chosen['severity gate']}`, link-score gate `{chosen['link-score gate']}`.", "",
          "## Link-score blame on folds 1+2 (Avg@5 / AC@1, all faults)", "",
          "| design | 6-dataset | 4-family | network | other | fold 0 |", "|---|---|---|---|---|---|"]
    fam = df.assign(dataset=df["group"])
    rows = {"forward (ln severity blame)": "forward", **{f"forward, {k} ({v})": v for k, v in chosen.items()}}
    for name, c in rows.items():
        L.append(f"| {name} | {show(rep, c)} | {show(fam[fam.fold != 'fold0'], c)} | {show(rep[rep.network], c)} | "
                 f"{show(rep[~rep.network], c)} | {show(f0, c)} |")
    cols = list(rows.values())
    L += ["", "## Per dataset and fault type, folds 1+2 (Avg@5: " + " / ".join(rows) + ")", "",
          "| dataset | fault type | faults | " + " | ".join(rows) + " |", "|---|---|---|" + "---|" * len(rows)]
    for (ds, ft), g in rep.groupby(["dataset", "fault_type"]):
        L.append(f"| {ds} | {ft} | {len(g)} | " + " | ".join(f"{avg5(g[c]).mean():.3f}" for c in cols) + " |")
    L += ["", "## Paired bootstrap against forward with ln-severity blame (Avg@5 difference, folds 1+2)", "",
          "| dataset | " + " | ".join(f"{k} - forward" for k in chosen) + " |", "|---|" + "---|" * len(chosen)]
    bs = [bootstrap_diff(rep, c, "forward", p["bootstrap"]) for c in chosen.values()]
    for ds in bs[0]:
        L.append(f"| {ds} | " + " | ".join(f"{b[ds][0]:+.3f} [{b[ds][1]:+.3f}, {b[ds][2]:+.3f}]" for b in bs) + " |")
    L += ["", f"Links with a link score per fault (mean): {df.ls_links.mean():.1f}; with a known mean score in the "
          f"window: {df.ls_links_scored.mean():.1f}.", ""]
    return L


def alarm_section(df, designs):
    """Alarm mode: detection, delay, false alarms, pre_active faults and time from the fault to the final list."""
    L = ["## Detection (alarm mode, all folds)", "",
         "| dataset | faults | detected, node alarm only | detected, node or link alarm | detected by the link alarm | "
         "delay s (median) | false-alarm rate: node / link / either | first alarm already active at the fault |",
         "|---|---|---|---|---|---|---|---|"]
    rows = []
    for ds, g in df.groupby("dataset"):
        rows.append((g.node_detected.mean(), g.detected.mean(), g.link_detected.mean(), g.delay_s.median(),
                     g.fa_node.mean(), g.fa_link.mean(), g.fa_any.mean(), g.pre_active_first.mean()))
        L.append(f"| {ds} | {len(g)} | {rows[-1][0]:.3f} | {rows[-1][1]:.3f} | {rows[-1][2]:.3f} | {rows[-1][3]:.0f} | "
                 f"{rows[-1][4]:.3f} / {rows[-1][5]:.3f} / {rows[-1][6]:.3f} | {rows[-1][7]:.3f} |")
    m = np.nanmean(np.array(rows, float), axis=0)
    L.append(f"| macro (6) | {len(df)} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {m[3]:.0f} | {m[4]:.3f} / {m[5]:.3f} / {m[6]:.3f} | {m[7]:.3f} |")
    L += ["", "**Terms.** A fault is detected when some agent alarms at or after the fault. The node alarm is the per-node "
          "SPOT alarm; the link alarm is the rolling stand-in (mean latency of the last 30 s over the p95 of the RCA-window "
          "length before it, above 2). 'Delay' is the median time from the fault to the first alarm over detected faults. "
          "False-alarm rates are the share of steps between the warm-up and the fault with an alarm. The last column is "
          "the share of faults whose first alarming agent was already alarming in the step before the fault (pre_active); "
          "such a detection may be a false alarm that only looks instant.", ""]
    if "det_links" in df:
        L += [f"Link detector: {df.det_links.mean():.1f} links per fault; links without a baseline (never seen in the "
              f"calibration runs, so never scored): {df.det_links_without_baseline.sum() / df.det_links.sum():.4f} of all.", ""]
    L += ["## Detection by fault type (all folds)", "",
          "| dataset | fault type | faults | detected, node only | detected, node or link | link alarm fired | delay s, node only (median) | delay s, node or link (median) |",
          "|---|---|---|---|---|---|---|---|"]
    for (ds, ft), g in df.groupby(["dataset", "fault_type"]):
        L.append(f"| {ds} | {ft} | {len(g)} | {g.node_detected.mean():.3f} | {g.detected.mean():.3f} | "
                 f"{g.link_detected.mean():.3f} | {g.node_delay_s.median():.0f} | {g.delay_s.median():.0f} |")
    L += ["", "**Terms.** 'link alarm fired' is the share of faults where some agent's link alarm fired at or after the "
          "fault. Delays are medians over the faults detected by that rule.", ""]
    show = lambda d, c: f"{macro(d, c, avg5):.3f} / {macro(d, c, ac1):.3f}" if len(d) else "-"
    rep = df[(df.fold != "fold0") & df.detected]
    L += ["## Accuracy on detected faults, by pre_active (folds 1+2, Avg@5 / AC@1)", "",
          "| design | first alarm not pre_active | first alarm pre_active |", "|---|---|---|"]
    for c in designs:
        L.append(f"| {c} | {show(rep[~rep.pre_active_first], c)} | {show(rep[rep.pre_active_first], c)} |")
    L += ["", "**Terms.** 6-dataset macro over detected faults of folds 1 and 2.", ""]
    for name, col in (("forward", "fwd_final_s"), ("two_round", "two_final_s")):
        if col in df:
            x = df[df.detected]
            L.append(f"- {name}: seconds from the fault to the final list, median {x[col].median():.0f}, "
                     f"mean {x[col].mean():.0f} (first window close: median {x.first_close_s.median():.0f}).")
    L += ["", f"- A woken agent later had its own alarm (one incident per agent) in "
          f"{(df.loc[df.detected, 'fwd_restarts'] > 0).mean():.3f} of detected faults." if "fwd_restarts" in df else "", ""]
    return L


def summarize_runs(df_all, designs, p):
    show = lambda d, c: f"{macro(d, c, avg5):.3f} / {macro(d, c, ac1):.3f}" if len(d) else "-"
    df_all = df_all.assign(run_key=df_all.dataset + "|" + df_all.fold + "|" + df_all.fault_type + "|" + df_all.root + "|" + df_all.run.astype(str))
    dropped = df_all[df_all["flags"].fillna("").str.contains("copies")]
    df = df_all[~df_all.run_key.isin(dropped.run_key)]
    rep_all = df_all[df_all.fold != "fold0"]
    fam = df.assign(dataset=df["group"])  # 4 families: MicroCERL pooled
    rep, f0 = df[df.fold != "fold0"], df[df.fold == "fold0"]
    mode = "alarm mode" if "detected" in df_all else "oracle mode"
    L = [f"# Agent protocol on the saved runs ({mode})", "",
         f"{len(df_all)} test faults, {len(dropped)} dropped (copies), {len(df)} kept, {int(df.answered.sum())} kept and answered. Node alarms: per-node SPOT on ad_score; the OR over "
         f"nodes differs from the stored step_pred on {int((df_all.alarm_check_mismatch > 0).sum())} faults.", "",
         *(["## M1 check against the reference (all runs, before the drop)", "",
            f"- Anomaly ranking, 6-dataset macro, folds 1+2, all faults: {show(rep_all, 'anomaly')} (reference 0.823 / 0.722).",
            f"- Central: {show(rep_all, 'central')} (reference 0.935 / 0.831).", ""] if mode == "oracle mode" else []),
         *dropped_section(df_all, dropped),
         "## Accuracy (Avg@5 / AC@1)", "",
         "| design | 6-dataset, folds 1+2, all faults | answered only | 4-family, folds 1+2, all | fold 0, all | network, folds 1+2 | other, folds 1+2 | without flagged runs, folds 1+2 |",
         "|---|---|---|---|---|---|---|---|"]
    for c in designs:
        L.append(f"| {c} | {show(rep, c)} | {show(rep[rep.answered], c)} | {show(fam[fam.fold != 'fold0'], c)} | {show(f0, c)} | "
                 f"{show(rep[rep.network], c)} | {show(rep[~rep.network], c)} | {show(rep[~rep.flagged], c)} |")
    L += ["", "**Terms.** Each cell is Avg@5 / AC@1, the mean over datasets of each dataset's mean (6 datasets, or 4 families "
          "with the three MicroCERL sets pooled). 'All faults' counts a fault where no agent starts as a miss for every "
          "design that needs agents; 'anomaly' (rank by the mean z-score) and 'central' (the two-round start scores solved "
          "on the whole graph) do not need agents. 'Answered' faults have at least one starting agent. 'Network' are the "
          "network fault types. 'Flagged' runs are those where the cause, or a node with evidence above 0, needed a placement rule (moved or unplaced).",
          "", "## Per dataset, folds 1+2, all faults (Avg@5 / AC@1)", "",
          "| dataset | faults | answered | " + " | ".join(designs) + " |", "|---|---|---|" + "---|" * len(designs)]
    for ds, g in rep.groupby("dataset"):
        L.append(f"| {ds} | {len(g)} | {int(g.answered.sum())} | " + " | ".join(
            f"{avg5(g[c]).mean():.3f} / {ac1(g[c]).mean():.3f}" for c in designs) + " |")
    L += ["", "**Terms.** 'faults' and 'answered' count test faults of folds 1 and 2; the other cells are as above.", ""]
    ans = df[df.answered]
    cost_cols = [("forward", "fwd_agent_msgs", "fwd_reports", "fwd_bytes", "fwd_time_d", "fwd_time_s"),
                 ("two_round", "two_agent_msgs", "two_reports", "two_bytes", "two_time_d", "two_time_s"),
                 ("blame_at_aggregator", None, "b0_msgs", "b0_bytes", None, None),
                 ("aggregator_pagerank", None, "c_msgs", "c_bytes", None, None)]
    L += ["## Cost per answered fault", "", "| design | agent messages (pooled / macro) | reports (pooled / macro) | "
          "payload bytes (pooled / macro) | delays to final list (pooled) | seconds to final list (pooled) |", "|---|---|---|---|---|---|"]
    mm = lambda c: f"{ans[c].mean():.1f} / {ans.groupby('dataset')[c].mean().mean():.1f}" if c and c in ans else "0"
    for name, am, rp, by, td, ts in cost_cols:
        if (am or rp) in ans:
            L.append(f"| {name} | {mm(am)} | {mm(rp)} | {mm(by)} | {ans[td].mean():.2f} | {ans[ts].mean():.2f} |" if td
                     else f"| {name} | 0 | {mm(rp)} | {mm(by)} | 1 | {p['d']} |")
    L += ["", "**Terms.** Agent messages go between agents; reports go to the aggregator. 'Pooled' is the mean over all "
          "answered faults (RCABENCH dominates), 'macro' the mean of the per-dataset means. Bytes are payload only "
          "(compact model: header 18 B, (pod, amount) entry 8 B, link entry 20 B, report entry (pod, score, zbar) 12 B). "
          "Delays count message delays d from the first window close to the final aggregator list.", ""]
    if "forward" in df:
        L += ["## Forward protocol: other measures (answered faults)", "",
              f"- The cause is in the first list of its own agent (before any message): {ans.fwd_cause_in_own_first_list.mean():.3f}.",
              f"- The aggregator's first pod is on the cause's host (verdict right): {ans.fwd_verdict_right.mean():.3f}.",
              f"- A woken agent later had its own alarm (one incident per agent): {(ans.fwd_restarts > 0).mean():.3f} of faults.",
              f"- Active agents per fault: {ans.fwd_active.mean():.2f}; starting agents: {ans.starters.mean():.2f}.", ""]
    pairs = [(x, y) for x, y in (("forward", "two_round"), ("forward", "aggregator_pagerank")) if x in df and y in df]
    if pairs:
        L += ["## Paired bootstrap, folds 1+2, all faults (Avg@5 difference, 95% interval)", "",
              "| dataset | " + " | ".join(f"{x} - {y}" for x, y in pairs) + " |", "|---|" + "---|" * len(pairs)]
        bs = [bootstrap_diff(rep, x, y, p["bootstrap"]) for x, y in pairs]
        for ds in bs[0]:
            L.append(f"| {ds} | " + " | ".join(f"{b[ds][0]:+.3f} [{b[ds][1]:+.3f}, {b[ds][2]:+.3f}]" for b in bs) + " |")
        L += ["", f"**Terms.** Faults are resampled with replacement within each dataset ({p['bootstrap']} draws); the macro "
              "interval averages the per-dataset draws.", ""]
    if "detected" in df:
        L += alarm_section(df, designs)
    if "ls_sev_mu0.25" in df:
        L += link_score_section(df, p)
    if "fe_forward" in df:
        L += fernando_section(df)
    L += ["## Placement flags (kept runs)", "",
          f"Placement flags: share of faults with a flagged node {df.flagged.mean():.3f}; flag of the cause's node: "
          + ", ".join(f"{k or 'none'} {v}" for k, v in df.root_flag.value_counts().items()) + "."]
    return "\n".join(L)


def run_saved(a, p):
    jobs, det_info = collect_jobs(a, p)
    print(f"{len(jobs)} faults")
    with Pool(a.workers) as pool:
        rows = pool.map(fault_rows, jobs, chunksize=4)
    df = pd.DataFrame(rows)
    designs = [c for c in ["anomaly", "central", "blame_at_aggregator", "aggregator_pagerank", "forward", "forward_gate2",
                           "forward_alpha0", "two_round"] if c in df]
    text = summarize_runs(df, designs, p)
    out = OUT / f"runs_{datetime.now():%Y%m%d_%H%M%S}{a.tag}"
    out.mkdir(parents=True)
    df.to_csv(out / "per_fault.csv", index=False)
    (out / "summary.md").write_text(text + "\n")
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    if det_info:
        (out / "link_detector_fits.json").write_text(json.dumps(det_info, indent=1))
    print(text)
    print(f"\nwritten to {out}")


def compare_apps(a):
    """Side by side: all applications as candidates (MICROCERL-<SYSTEM>-ALL) against one application, on the same faults,
    with the Fernando et al. evaluation. --per_fault: the ALL run; --per_fault_one: the one-application run (same mode)."""
    rd = lambda f: pd.read_csv(f, dtype={"run": str})
    all_, one = rd(a.per_fault), rd(a.per_fault_one)
    all_ = all_.assign(dataset=all_.dataset.str.removesuffix("-ALL"), root=all_.root.str.split("/", n=1).str[1])
    key = ["dataset", "fault_type", "run", "root"]
    m = one.merge(all_, on=key, suffixes=("_one", "_all"))
    L = [f"# One application against all applications as candidates ({len(m)} faults in both; one-application run "
         f"{len(one)}, all-applications run {len(all_)})", "",
         "| dataset | design | faults | candidates (one / all) | Acc@1 one / all | Acc@3 one / all | Acc@5 one / all | "
         "Acc@10 one / all | MAR one / all | MRR one / all |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ds, g in m.groupby("dataset"):
        for row in FERNANDO_ROWS:
            o, w = g[f"fe_{row}_one"].to_numpy(float), g[f"fe_{row}_all"].to_numpy(float)
            acc = lambda k: f"{(o <= k).mean():.3f} / {(w <= k).mean():.3f}"
            L.append(f"| {ds} | {row} | {len(g)} | {g.n_candidates_one.mean():.0f} / {g.n_candidates_all.mean():.0f} | "
                     f"{acc(1)} | {acc(3)} | {acc(5)} | {acc(10)} | {o.mean():.2f} / {w.mean():.2f} | "
                     f"{(1 / o).mean():.3f} / {(1 / w).mean():.3f} |")
    L += ["", "**Terms.** Same faults, matched by dataset, fault type, run and cause (namespace prefix removed). 'one': "
          "candidates are the services of the faulty application; 'all': the services of every application. Metrics as "
          "in the Fernando et al. evaluation (all folds, MicroCERCL match rule, every candidate ranked, no answer = last).",
          "", "| dataset | mean pods of other applications in forward's top 5 (all) | of them on the cause's host |",
          "|---|---|---|"]
    for ds, g in m.groupby("dataset"):
        L.append(f"| {ds} | {g.fe_top5_other_app_all.mean():.2f} | {g.fe_top5_other_app_same_host_all.mean():.2f} |")
    text = "\n".join(L)
    out = Path(a.per_fault).parent / f"compare_one_app_{Path(a.per_fault_one).parent.name}.md"
    out.write_text(text + "\n")
    print(text)
    print(f"\nwritten to {out}")


def resummarize(a, p):
    """Rebuild summary.md from a saved per_fault.csv (no recomputation)."""
    src = Path(a.per_fault)
    df = pd.read_csv(src, dtype={"run": str})
    df[["flags", "root_flag"]] = df[["flags", "root_flag"]].fillna("")
    if "copies_nodes" not in df:  # older per_fault.csv: services with copies read from the placement cache
        df["copies_nodes"] = [copies_from_cache(r) for r in df.itertuples()]
    designs = [c for c in ["anomaly", "central", "blame_at_aggregator", "aggregator_pagerank", "forward", "forward_gate2",
                           "forward_alpha0", "two_round"] if c in df]
    text = summarize_runs(df, designs, p)
    (src.parent / "summary.md").write_text(text + "\n")
    print(text)
    print(f"\nwritten to {src.parent / 'summary.md'}")


def copies_from_cache(r):
    if "copies" not in r._asdict()["flags"]:
        return ""
    paths = list((PLACEMENT_CACHE / r.dataset).glob(f"*{r.root}_{r.fault_type}__{r.run}.json")) if r.group.startswith("RE2") \
        else list((PLACEMENT_CACHE / r.dataset).glob(f"*__{r.run}.json"))
    if len(paths) != 1:
        raise ValueError(f"{r.dataset} {r.run}: expected one placement cache file, found {paths}")
    pl = json.loads(paths[0].read_text())
    return ";".join(n for n, (_, fl) in pl.items() if fl == "copies")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["reference", "forward_reference", "runs", "summarize", "compare_apps"])
    ap.add_argument("--run", nargs="+", default=[], metavar="GROUP=PATH",
                    help="add or replace a saved run of the config's 'runs' (e.g. MICROCERL-ALL=outputs/...)")
    ap.add_argument("--per_fault_one", default=None, help="compare_apps: per_fault.csv of the one-application run")
    ap.add_argument("--per_fault", default=None, help="summarize: a saved per_fault.csv")
    ap.add_argument("--reference_inputs", default="temp/pagerank_gating_study/results")
    ap.add_argument("--max_runs", type=int, default=None, help="faults per test file (smoke test)")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--protocol", nargs="+", default=["forward"], choices=["forward", "two_round"])
    ap.add_argument("--blame", default="severity", choices=["severity", "link_score"],
                    help="forward: blame mu x ln(weight) (default), or also run the link-score blame grid (spec 11.1)")
    ap.add_argument("--table", default="joined", choices=["joined", "local"], help="link table: joined or caller-only")
    ap.add_argument("--unnamed_blame", default="none", choices=["none", "caller"],
                    help="local table: unnamed calls give no blame (default) or caller-only blame")
    ap.add_argument("--mode", default="oracle", choices=["oracle", "alarm"], help="window at the true fault time, or at each agent's own alarm")
    ap.add_argument("--link_alarm", default="severity", choices=["severity", "none", "detector", "detector_quantile"],
                    help="alarm mode: rolling stand-in link alarm, node alarms only, or the spec 11.2 link detector "
                         "(SPOT as the node alarm, or the 0.99 quantile)")
    ap.add_argument("--link_baseline", default="warmup", choices=["warmup", "calibration"],
                    help="link detector: per-link baseline on the run's own warm-up, or pooled over the calibration runs")
    ap.add_argument("--detector_components", nargs="+", default=["lat", "err"], choices=["lat", "err", "drop"],
                    help="link detector: agent statistics with a threshold (spec 11.2 leaves drop out)")
    ap.add_argument("--link_lat", default="median", choices=["median", "mean"],
                    help="latency of a link window: median (spec 11.1) or mean")
    ap.add_argument("--folds", nargs="+", default=None, help="only these folds, e.g. fold0")
    ap.add_argument("--eval", default="ours", choices=["ours", "fernando"],
                    help="fernando: also rank every candidate and score as Fernando et al. / MicroCERCL (Acc@k, MAR, MRR)")
    ap.add_argument("--hops", type=int, default=None, help="forward: overrides the config")
    ap.add_argument("--blame_gate", type=float, default=None, help="forward: overrides the config")
    ap.add_argument("--d", type=float, default=None, help="message delay in seconds (default: config)")
    ap.add_argument("--d_step", action="store_true", help="message delay = the dataset's step")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    runs = cfg["runs"] | dict(x.split("=", 1) for x in a.run)
    p = cfg["protocol"] | {"runs": runs, "baselines": cfg["baselines"], "bootstrap": cfg["bootstrap"],
                           "link_score": cfg["link_score"] | {"lat_stat": a.link_lat}}
    if a.part == "reference":
        run_reference(a, p["two_round"] | {k: p[k] for k in ("eps_rel", "list_len")})
    elif a.part == "forward_reference":
        run_forward_reference(a, p)
    elif a.part == "summarize":
        resummarize(a, p)
    elif a.part == "compare_apps":
        compare_apps(a)
    else:
        run_saved(a, p)


if __name__ == "__main__":
    main()
