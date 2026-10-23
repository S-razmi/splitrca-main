"""One-hop edge alarms from call history, and what they add to the node-loss alarm.

Every caller->callee link of a run is tracked from raw spans on the score-step grid: caller-side
latency (median) and error rate over a trailing ROLL-second window, each z-scored with the link's mean
and std over the calibration runs' pre-fault steps (no per-run baseline: nothing is fitted on the
test run). A third component is the forecast-error score (node_loss_map) of the trace edge features
of the link's two ends: min(caller out-edge, callee in-edge).

Calibrations of the edge alarm, all on the calibration runs' normal steps:
  * link:   every (link, component) gets its own threshold (HOT_Q quantile) and persistence k, the
            per-node rule of scripts/local_threshold.py; alarm when any pair is persistently hot.
  * scoped: links are grouped by a scope (SCOPES: all links, or per node its in / out / all links);
            every (group, component) unit gets one threshold on the max over the group's links, the
            smallest whose alarm (K_GLOBAL consecutive steps) fires on at most its budget of the normal
            steps; alarm when any unit fires. Budget: FA target / n_units ('split', a system-wide
            budget) or, for the per-node scopes, the FA target itself ('each', every node on its own).
            Evaluated for every target in FA_TARGETS.
The combined alarm is node OR edge.

Test runs: at most --per_type per fault type and unit; edge fit: at most --n_calib calibration runs
per unit ('all' for every run); the node fit always uses the full calibration set.

    python scripts/edge_alarm.py --root outputs/v2.0 --per_type 1 --n_calib 2 --workers 2     # smoke test
    python scripts/edge_alarm.py --root outputs/v2.0 --per_type all --n_calib all --workers 16
"""

import argparse
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.scoring import first_true, longest_run, persistent_hot  # noqa: E402
from preprocess import microcerl, rcabench  # noqa: E402
from preprocess.misc import calibration_indices  # noqa: E402
from preprocess.trace_edges import DB_OP_RE, _load_spans, datastore_of, read_inject_time  # noqa: E402
from scripts.fault_signal_check import jobs_for  # noqa: E402
from scripts.local_threshold import (  # noqa: E402
    abs_error, calib_reference, fit_fold, load_runs, local_alarm, present_nodes, run_metrics, summarize,
)
from scripts.onset_perturbation import read_args  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

GROUPS = {  # run group -> run folder name under <root>
    "RE2-OB": "RE2-OB", "RE2-TT": "RE2-TT", "RCABENCH": "RCABENCH",
    "MICROCERL": "MICROCERL-BOOKINFO_MICROCERL-HIPSTER_MICROCERL-SOCKSHOP",
}
ROLL = 30.0  # seconds of call history per window
HOT_Q = 0.99  # per-link edge thresholds; the node alarm uses the run's ad_node_quantile
MIN_BASE = 4  # calibration windows a link needs for its z reference
MIN_FIT = 20  # normal calibration steps a (link, component) needs to be monitored
FLOORS = {"lat": 1e-3, "err": 0.01}  # minimum z scale per series
RAW = ["lat", "err"]
COMPONENTS = RAW + ["trace"]
FA_TARGETS = [0.005, 0.01, 0.02, 0.05]  # global calibration: share of normal steps allowed to alarm
K_GLOBAL = 3  # global calibration: consecutive steps above threshold to alarm
TAIL_SHARE = 0.1  # tail thresholds: exponential fit to the top TAIL_SHARE of a unit's normal values
NETWORK = {"delay", "loss", "network-bandwidth", "network-corrupt", "network-delay", "network-loss",
           "network-partition"}
SEED = 0  # subsample draw
SCOPES = {  # link (caller, callee) -> groups it belongs to
    "global": lambda u, v: ["all"],
    "node-both": lambda u, v: [u, v],
    "node-in": lambda u, v: [v],
    "node-out": lambda u, v: [u],
}
SCOPE_MODES = [("global", "split")] + [(s, m) for s in ("node-both", "node-in", "node-out") for m in ("split", "each")]
CACHE_DIR = Path("outputs/edge_alarm/cache_raw")  # raw link values per run, shared by every model run


# --- Calls from raw spans --------------------------------------------------------


def raw_spans(dataset, raw, nodes):
    """Spans [span, parent, service, t, dur, err] (t: s from injection, dur: ms, err: NaN if not
    recorded) and datastore calls [t, caller, callee, lat, err]."""
    if dataset.startswith("RE2"):
        df = _load_spans(raw / "traces.csv")
        status = df["statusCode"]
        spans = pd.DataFrame({
            "span": df["spanID"], "parent": df["parentSpanID"], "service": df["serviceName"],
            "t": df["startTimeMillis"] / 1e3 - read_inject_time(raw), "dur": df["duration"] / 1e3,
            "err": (status > 0).astype(float).where(status.notna()),
        })
        db = spans[df["operationName"].str.match(DB_OP_RE, na=False)]
        db = db.assign(caller=db["service"], callee=db["service"].map(lambda s: datastore_of(s, set(nodes))))
        db = db[db["callee"].notna()]
    elif dataset == "RCABENCH":
        case = rcabench.load_case(raw)
        cols = ["time", "span_id", "parent_span_id", "service_name", "duration", "attr.status_code",
                "attr.http.response.status_code", "span_name", "attr.span_kind"]
        df = rcabench._read_both(case, "traces", cols)
        spans = pd.DataFrame({
            "span": df["span_id"], "parent": df["parent_span_id"].replace("", np.nan),
            "service": df["service_name"], "t": df["time"].astype("int64") / 1e9 - case.inject_time,
            "dur": df["duration"].astype(float) / 1e6,
            "err": ((df["attr.status_code"] == "Error") | (df["attr.http.response.status_code"] >= 500)).astype(float),
        })
        # SQL client spans are calls into the untraced mysql node (preprocess/rcabench.py)
        sql = (df["attr.span_kind"] == "Client") & df["span_name"].str.match(rcabench.SQL_SPAN_RE, case=False, na=False)
        db = spans[sql].assign(caller=spans["service"], callee=rcabench.DATASTORE_NODE)
    else:
        case, case_nodes = raw
        df, _ = microcerl.load_spans(case, case_nodes)
        status = df["statusCode"]
        spans = pd.DataFrame({
            "span": df["spanID"], "parent": df["parentSpanID"], "service": df["serviceName"],
            "t": df["time"] - case.inject_time, "dur": df["duration"],
            "err": ((status >= 500) | (status == 0)).astype(float).where(status != -1),
        })
        db = spans.iloc[:0].assign(caller=[], callee=[])
    return spans, db.rename(columns={"dur": "lat"})[["t", "caller", "callee", "lat", "err"]]


def run_calls(spans, db, nodes):
    """One row per call between two of the run's nodes: [t, caller, callee, lat, err]. lat is
    caller-side (client span with one child) where traced, else callee-side."""
    by_id = spans.drop_duplicates("span").set_index("span")
    e = spans.assign(caller=spans["parent"].map(by_id["service"]), cdur=spans["parent"].map(by_id["dur"]))
    e = e[e["caller"].notna() & (e["caller"] != e["service"])]
    single = e.groupby("parent")["span"].transform("size") == 1
    e = e.assign(lat=e["cdur"].where(single).fillna(e["dur"])).rename(columns={"service": "callee"})
    calls = pd.concat([e[db.columns], db], ignore_index=True)
    return calls[calls["caller"].isin(nodes) & calls["callee"].isin(nodes)].sort_values("t", ignore_index=True)


def link_values(calls, onset, T, step):
    """[T, E, 2] raw (lat, err) per link and score step, and the link list (NaN: no calls in the
    window or outside the traced period). Window of step j: calls in [end_j - ROLL, end_j),
    end_j = (j - onset + 1) * step."""
    ends = (np.arange(T) - onset + 1) * step
    valid = (ends - ROLL >= calls["t"].min()) & (ends <= calls["t"].max())
    links, x = [], []
    for (u, v), c in calls.groupby(["caller", "callee"], sort=True):
        t, lat = c["t"].to_numpy(), c["lat"].to_numpy()
        lo, hi = np.searchsorted(t, ends - ROLL), np.searchsorted(t, ends)
        err = np.concatenate([[0.0], np.cumsum(c["err"].fillna(0.0))])
        err_n = np.concatenate([[0.0], np.cumsum(c["err"].notna())])
        with np.errstate(invalid="ignore", divide="ignore"):
            feats = {
                "lat": np.array([np.median(lat[a:b]) if b > a else np.nan for a, b in zip(lo, hi)]),
                "err": (err[hi] - err[lo]) / (err_n[hi] - err_n[lo]),
            }
        links.append((u, v))
        x.append(np.stack([np.where(valid, feats[k], np.nan) for k in RAW], axis=1))
    return links, np.stack(x, axis=1).astype(np.float32)


def cache_path(dataset, key):
    return CACHE_DIR / dataset / (key.replace("/", "__") + ".pkl")


def build_links(job):
    """Compute and cache one run's raw link values; returns an error string instead of raising."""
    dataset, key, seq_path, raw, onset, T, step = job
    try:
        with h5py.File(seq_path) as f:
            nodes = list(json.loads(f.attrs["node_info"]))
        calls = run_calls(*raw_spans(dataset, raw, nodes), nodes)
        if calls.empty:
            raise ValueError("no calls between model nodes")
        links, x = link_values(calls, onset, T, step)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        return f"{dataset}/{key}: {exc!r}"
    path = cache_path(dataset, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"links": links, "x": x, "components": RAW, "n_calls": len(calls),
                                   "grid": (onset, T, step)}))
    return None


# --- Saved samples ---------------------------------------------------------------


def seq_key(dataset, seq):
    if dataset == "RCABENCH":
        return seq.parent.name
    if dataset.startswith("RE2"):
        return f"{seq.parent.parent.name}/{seq.parent.name}"
    return f"{seq.parent.parent.name}_{seq.parent.name}"


def sample_key(dataset, g):
    run = str(g.attrs["run"])
    if dataset.startswith("RE2"):
        return f"{g.attrs['root_cause']}_{g.attrs['fault_type']}/{run}"
    return run


def run_of(root, folder):
    """Latest cv3 SplitRCA run under root/folder whose folds 0-2 all hold node_loss_map test files."""
    for run in sorted((root / folder / "trace_pagerank").glob("*_cv3_*"), reverse=True):
        done = {f.name.split("_")[-1] for f in run.iterdir() if f.is_dir() and any(f.glob("node_loss_map_*_test.h5"))}
        if {"fold0", "fold1", "fold2"} <= done:
            return run
    raise FileNotFoundError(f"no run with node_loss_map files for folds 0-2 under {root / folder}")


def units_of(run):
    """(fold, val_path, dataset name) for every client of a run (folds without node_loss_map files are skipped)."""
    out = []
    for fold in sorted(d for d in run.iterdir() if d.is_dir()):
        for val_path in sorted(fold.glob("node_loss_map_*_val.h5")):
            out.append((fold, val_path, val_path.name[len("node_loss_map_"):-len("_val.h5")]))
    return out


def subsample(val_path, test_path, args, cli):
    """(all calibration indices, edge-fit calibration indices, test indices), drawn with a fixed seed
    so the extraction and the evaluation use the same runs."""
    rng = np.random.default_rng(SEED)
    n_calib = None if cli.n_calib == "all" else int(cli.n_calib)
    per_type = None if cli.per_type == "all" else int(cli.per_type)
    with h5py.File(val_path, "r") as f:
        n_val = sum(len(f[ft]) for ft in f.keys())
    calib = list(calibration_indices(n_val, float(args.ad_calib_fraction), args.seed))
    edge_calib = sorted(rng.permutation(calib)[:n_calib].tolist())
    test = []
    with h5py.File(test_path, "r") as f:
        for ft in f:
            test += sorted(rng.permutation(sorted(int(k) for k in f[ft]))[:per_type].tolist())
    return calib, edge_calib, test


def sample_meta(path, dataset):
    """{sample_idx: (key, root_cause, onset, T)} of one node_loss_map file."""
    out = {}
    with h5py.File(path, "r") as f:
        for ft in f:
            for k in f[ft]:
                g = f[ft][k]
                out[int(k)] = (sample_key(dataset, g), str(g.attrs["root_cause"]), int(g.attrs["t_fault"]), len(g["labels"]))
    return out


def trace_component(path, args, ref_mean, idx, links):
    """[T, E] min(caller out-edge, callee in-edge) trace feature score of each link (NaN if neither end has one)."""
    with h5py.File(path, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        feat_idx = json.loads(f.attrs["node_feature_indices"])
        g = next(f[ft][str(idx)] for ft in f if str(idx) in f[ft])
        names = json.loads(g.attrs["feature_names"])
        err, mask = abs_error(g, args, registry, feat_idx, present_nodes(g, registry, feat_idx))
    scaled = (err - ref_mean.unsqueeze(0)).masked_fill(~mask.unsqueeze(0), float("nan")).numpy()
    side = {}
    for d in ("in", "out"):
        cols = [i for i, n in enumerate(names) if n.startswith(f"trace-{d}-edge")]
        if not cols:  # node models trained without edge trace features
            side[d] = np.full(scaled.shape[:2], np.nan)
            continue
        side[d] = np.fmax.reduce(scaled[:, :, cols], axis=2)  # NaN only if all are NaN
    reg = {n: i for i, n in enumerate(registry)}
    nan = np.full(scaled.shape[0], np.nan)
    return np.stack([np.fmin(side["out"][:, reg[u]] if u in reg else nan, side["in"][:, reg[v]] if v in reg else nan)
                     for u, v in links], axis=1)


def attach_links(runs, meta, path, args, ref_mean, dataset):
    """Add 'root', 'fault_type', 'links', 'X' [T, E, 2] (raw lat, err) and 'trace' [T, E] to each run."""
    W, step = int(args.window_size), freq_to_seconds(args.input_freq)
    for i, r in runs.items():
        key, root, t_fault, T = meta[i]
        p = cache_path(dataset, key)
        c = pickle.loads(p.read_bytes())
        if tuple(c["grid"]) != (t_fault - W, T, step) or c["components"] != RAW:
            raise ValueError(f"{p}: cached grid/components {c['grid']}, {c['components']} do not match this run")
        r.update(root=root, fault_type=r["id"].split("/")[0], links=c["links"], X=c["x"],
                 trace=trace_component(path, args, ref_mean, i, c["links"]))


def fit_link_reference(runs, stat):
    """{(link, raw component index): (centre, scale)} over the given runs' pre-fault steps [0, onset).
    stat 'meanstd': mean, std; 'robust': median, IQR / 1.349. scale = max(spread, 0.1 |centre|, floor).
    Links with fewer than MIN_BASE values get no reference."""
    if stat not in ("meanstd", "robust"):
        raise ValueError(f"stat must be 'meanstd' or 'robust', got {stat!r}")
    values = {}
    for r in runs:
        for e, link in enumerate(r["links"]):
            for c in range(len(RAW)):
                x = r["X"][:r["onset"], e, c]
                values.setdefault((link, c), []).append(x[np.isfinite(x)])
    ref = {}
    for (link, c), parts in values.items():
        x = np.concatenate(parts)
        if len(x) < MIN_BASE:
            continue
        if stat == "meanstd":
            centre, spread = x.mean(), x.std()
        else:
            q1, centre, q3 = np.percentile(x, [25, 50, 75])
            spread = (q3 - q1) / 1.349
        ref[(link, c)] = (centre, max(spread, 0.1 * abs(centre), FLOORS[RAW[c]]))
    return ref


def apply_link_reference(r, ref):
    """Set 'S' [T, E, 3]: (lat, err) z-scored with the calibration reference (NaN without one), and trace."""
    z = np.full(r["X"].shape, np.nan, dtype=np.float32)
    for e, link in enumerate(r["links"]):
        for c in range(len(RAW)):
            if (link, c) in ref:
                mean, scale = ref[(link, c)]
                z[:, e, c] = (r["X"][:, e, c] - mean) / scale
    r["S"] = np.concatenate([z, r["trace"][:, :, None]], axis=2)


# --- Edge alarm: per-link calibration --------------------------------------------


def fit_links(calib, warmup):
    """{(link, component index): (threshold, k)} from the calibration runs' normal steps."""
    normal = {}
    for r in calib:
        for e, link in enumerate(r["links"]):
            for c in range(len(COMPONENTS)):
                s = r["S"][warmup:r["onset"], e, c]
                normal.setdefault((link, c), []).append(torch.from_numpy(np.nan_to_num(s, nan=-np.inf)))
    fit = {}
    for lc, runs in normal.items():
        finite = torch.cat(runs)
        finite = finite[torch.isfinite(finite)]
        if len(finite) < MIN_FIT:
            continue
        t = float(torch.quantile(finite, HOT_Q))
        fit[lc] = (t, max(longest_run(x > t) for x in runs) + 1)
    return fit


def link_alarm(r, fit, warmup):
    """[T] alarm: some (link, component) pair persistently hot; [T, E] links with a hot pair."""
    T, E = r["S"].shape[:2]
    pairs = [(e, c) for e, link in enumerate(r["links"]) for c in range(len(COMPONENTS)) if (link, c) in fit]
    if not pairs:
        return torch.zeros(T, dtype=torch.bool), torch.zeros(T, E, dtype=torch.bool)
    s = torch.from_numpy(np.nan_to_num(np.stack([r["S"][:, e, c] for e, c in pairs], axis=1), nan=-np.inf))
    s[:warmup] = -float("inf")
    thr = torch.tensor([fit[(r["links"][e], c)][0] for e, c in pairs])
    k = torch.tensor([fit[(r["links"][e], c)][1] for e, c in pairs])
    hot = persistent_hot(s, thr, k)
    per_link = torch.zeros(T, E, dtype=torch.bool)
    for j, (e, _) in enumerate(pairs):
        per_link[:, e] |= hot[:, j]
    return hot.any(dim=1), per_link


# --- Edge alarm: scoped calibration ----------------------------------------------


def scope_rule(scope, mode, target):
    return f"global {target}" if scope == "global" else f"{scope}/{mode} {target}"


def group_series(r, scope, warmup):
    """({(group, component): [T] min over the last K_GLOBAL steps of the max over the group's links},
    {group: link indices}). A unit alarms at step t iff this series exceeds its threshold."""
    members = {}
    for e, (u, v) in enumerate(r["links"]):
        for g in SCOPES[scope](u, v):
            members.setdefault(g, []).append(e)
    series = {}
    for g, idx in members.items():
        for c in range(len(COMPONENTS)):
            m = np.nan_to_num(np.fmax.reduce(r["S"][:, idx, c], axis=1), nan=-np.inf)
            m[:warmup] = -np.inf
            rolled = np.lib.stride_tricks.sliding_window_view(m, K_GLOBAL).min(axis=1)
            series[(g, c)] = np.concatenate([np.full(K_GLOBAL - 1, -np.inf), rolled])
    return series, members


def fit_scope(calib, scope, warmup, target, mode, tail):
    """{(group, component): threshold}, each the smallest whose alarm fires on at most its budget
    (target / n_units for mode 'split', target for 'each') of the calibration normal steps (FA rate as in
    run_metrics: mean over runs; a run without the unit never alarms). tail: when the budget is below the
    share of the top TAIL_SHARE values, extrapolate with an exponential fit to their excess instead of
    stopping at the largest calibration value. Units with no value on any normal step are not monitored."""
    normal = {}
    for r in calib:
        for unit, x in r["G"][scope][0].items():
            x = x[warmup:r["onset"]]
            normal.setdefault(unit, []).append((x, np.full(len(x), 1.0 / (len(x) * len(calib)))))
    monitored = {u: v for u, v in normal.items() if any(np.isfinite(x).any() for x, _ in v)}
    budget = {"split": target / len(monitored), "each": target}[mode]
    thr = {}
    for unit, parts in monitored.items():
        x, w = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        x, w = x[np.isfinite(x)], w[np.isfinite(x)]
        vals, inv = np.unique(x, return_inverse=True)
        wv = np.bincount(inv, weights=w)
        above = wv[::-1].cumsum()[::-1] - wv  # FA rate with the threshold at each value
        if tail:
            i = int(np.argmax(above <= TAIL_SHARE * wv.sum()))
            u, p_u = vals[i], above[i]
            if budget < p_u:  # p_u > 0, so there are values above u
                beta = ((vals[i + 1:] - u) * wv[i + 1:]).sum() / wv[i + 1:].sum()
                thr[unit] = float(u + beta * np.log(p_u / budget))
                continue
        thr[unit] = float(vals[np.argmax(above <= budget)])  # the largest value always qualifies
    return thr


def scope_alarm(r, scope, thr):
    """[T] alarm: some monitored unit fires; and the nodes implicated at each step (ends of the links
    above their unit's threshold, in firing units), as a function of the step."""
    series, members = r["G"][scope]
    hot = {u: torch.from_numpy(x > thr[u]) for u, x in series.items() if u in thr}
    alarm = torch.zeros(r["S"].shape[0], dtype=torch.bool)
    for h in hot.values():
        alarm |= h

    def implicated(t):
        out = set()
        for (g, c), h in hot.items():
            if h[t]:
                out |= {n for e in members[g] if r["S"][t, e, c] > thr[(g, c)] for n in r["links"][e]}
        return out
    return alarm, implicated


# --- Evaluation ------------------------------------------------------------------


def root_on_alarm(r, alarm, implicated):
    """Whether the root cause is among the nodes implicated at the first alarm at/after onset."""
    t = first_true(alarm, r["onset"])
    if t is None:
        return None
    return r["root"] in implicated(t)


def rules_for(r, node, fit, scope_fits, warmup):
    """({rule name: [T] alarm}, {edge rule: root-cause hit}) for one test run."""
    edge, per_link = link_alarm(r, fit, warmup)
    rules = {"node": node, "edge[link]": edge, "node OR edge[link]": node | edge}
    roots = {"edge[link]": root_on_alarm(
        r, edge, lambda t: {n for e in torch.nonzero(per_link[t]).flatten().tolist() for n in r["links"][e]})}
    for name, (scope, thr) in scope_fits.items():
        edge, implicated = scope_alarm(r, scope, thr)
        rules[f"edge[{name}]"], rules[f"node OR edge[{name}]"] = edge, node | edge
        roots[f"edge[{name}]"] = root_on_alarm(r, edge, implicated)
    return rules, roots


def evaluate_unit(fold, val_path, dataset, cli):
    torch.set_num_threads(1)  # one unit per worker process
    args = read_args(fold / "training_log.txt")
    if int(args.node_alarm_count) != 1 or not args.ad_use_persistence:
        raise ValueError(f"{fold}: local_alarm assumes node_alarm_count=1 with persistence")
    warmup = int(args.warmup_steps)
    test_path = val_path.with_name(val_path.name.replace("_val.h5", "_test.h5"))
    calib_idx, edge_idx, test_idx = subsample(val_path, test_path, args, cli)
    ref_mean = calib_reference(val_path, args, calib_idx)
    registry, val = load_runs(val_path, args, ref_mean)
    _, test = load_runs(test_path, args, ref_mean)
    edge_calib = {i: val[i] for i in edge_idx}
    test = {i: test[i] for i in test_idx}
    attach_links(edge_calib, sample_meta(val_path, dataset), val_path, args, ref_mean, dataset)
    attach_links(test, sample_meta(test_path, dataset), test_path, args, ref_mean, dataset)

    if getattr(args, "ad_node_quantile", None) is None:
        raise ValueError(f"{fold}: training_log has no ad_node_quantile for the node alarm")
    node_thresh, node_k = fit_fold([val[i] for i in calib_idx], registry, warmup, float(args.ad_node_quantile))
    link_ref = fit_link_reference(edge_calib.values(), "meanstd")
    for r in list(edge_calib.values()) + list(test.values()):
        apply_link_reference(r, link_ref)
    fit = fit_links(edge_calib.values(), warmup)
    for r in list(edge_calib.values()) + list(test.values()):
        r["G"] = {scope: group_series(r, scope, warmup) for scope in SCOPES}
    calib = list(edge_calib.values())
    scope_fits = {scope_rule(scope, mode, a): (scope, fit_scope(calib, scope, warmup, a, mode, tail=False))
                  for scope, mode in SCOPE_MODES for a in FA_TARGETS}
    fit_info = {"dataset": dataset, "fold": fold.name, "link pairs": len(fit), "link references": len(link_ref),
                **{f"units {scope}": len(scope_fits[scope_rule(scope, "split", FA_TARGETS[0])][1]) for scope in SCOPES},
                **{f"thr global {a} {COMPONENTS[c]}": t for a in FA_TARGETS
                   for (_, c), t in scope_fits[scope_rule("global", "split", a)][1].items()}}
    rows, runs = {}, []
    for r in test.values():
        node = local_alarm(r, node_thresh, node_k, warmup)
        rules, roots = rules_for(r, node, fit, scope_fits, warmup)
        info = {"dataset": dataset, "fold": fold.name, "run": r["id"], "fault_type": r["fault_type"],
                "node matches stored": float((node[warmup:].numpy() == r["stored_pred"][warmup:].astype(bool)).mean()),
                "network": r["fault_type"] in NETWORK, "n_links": len(r["links"]),
                **{f"root[{k}]": v for k, v in roots.items()}}
        for name, alarm in rules.items():
            m = run_metrics(alarm, r, warmup)
            rows.setdefault(name, []).append({**m, **info})
            info[f"delay[{name}]"] = m["delay"]
        runs.append(info)
    return rows, runs, freq_to_seconds(args.input_freq), fit_info


# --- Report ----------------------------------------------------------------------


def summary_table(rows, freq_s, by):
    out = []
    for name, rs in rows.items():
        df = pd.DataFrame(rs)
        for keys, idx in df.groupby(by, sort=False).groups.items():
            keys = keys if isinstance(keys, tuple) else (keys,)
            out.append({**dict(zip(by, keys)), "rule": name, **summarize([rs[i] for i in idx], freq_s)})
    return pd.DataFrame(out)


def complementarity(runs, edge):
    """Per dataset and fault group: runs detected by node only / edge only / both (edge = the given
    edge rule), and how often and by how much node OR edge comes earlier than the node alarm."""
    out = []
    for (ds, net), r in runs.groupby(["dataset", "network"]):
        n_det, e_det = r["delay[node]"].notna(), r[f"delay[{edge}]"].notna()
        both = n_det & e_det
        gain = (r.loc[both, "delay[node]"] - r.loc[both, f"delay[node OR {edge}]"]) * r.loc[both, "step_s"]
        root = r[f"root[{edge}]"].dropna().astype(float)
        out.append({
            "edge rule": edge, "dataset": ds, "group": "network" if net else "other", "runs": len(r),
            "node only": int((n_det & ~e_det).sum()), "edge only": int((~n_det & e_det).sum()),
            "both": int(both.sum()), "neither": int((~n_det & ~e_det).sum()),
            "earlier with OR (% of both)": 100 * float((gain > 0).mean()) if both.any() else np.nan,
            "median gain s (both)": float(gain.median()) if both.any() else np.nan,
            "root on edge alarm %": 100 * float(root.mean()) if len(root) else np.nan,
        })
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="folder with the node-loss runs, e.g. outputs/v2.0")
    p.add_argument("--groups", nargs="+", default=list(GROUPS))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--per_type", required=True, help="test runs per fault type and unit, or 'all'")
    p.add_argument("--n_calib", required=True, help="calibration runs per unit for the edge fit, or 'all'")
    cli = p.parse_args()
    out_dir = cli.root / "edge_alarm" / "scoped_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_pt{cli.per_type}_nc{cli.n_calib}"
    run_dirs = {g: run_of(cli.root, GROUPS[g]) for g in cli.groups}
    for g, run in run_dirs.items():
        print(f"{g}: {run}", flush=True)

    # 1) link scores of every run needed (calibration + test), cached per run
    jobs, seen, seqs_of = [], set(), {}
    for group in cli.groups:
        for fold, val_path, dataset in units_of(run_dirs[group]):
            args = read_args(fold / "training_log.txt")
            W, step = int(args.window_size), freq_to_seconds(args.input_freq)
            if dataset not in seqs_of:
                seqs_of[dataset] = {seq_key(dataset, s): (s, raw) for _, s, raw in jobs_for(dataset, None)}
            seqs = seqs_of[dataset]
            test_path = val_path.with_name(val_path.name.replace("_val.h5", "_test.h5"))
            _, edge_idx, test_idx = subsample(val_path, test_path, args, cli)
            val_meta, test_meta = sample_meta(val_path, dataset), sample_meta(test_path, dataset)
            for key, _, t_fault, T in [val_meta[i] for i in edge_idx] + [test_meta[i] for i in test_idx]:
                if (dataset, key) in seen or cache_path(dataset, key).is_file():
                    continue
                seen.add((dataset, key))
                seq, raw = seqs[key]
                jobs.append((dataset, key, seq, raw, t_fault - W, T, step))
    print(f"{len(jobs)} runs to extract", flush=True)
    with Pool(cli.workers) as pool:
        errors = [e for e in pool.imap_unordered(build_links, jobs, chunksize=1) if e is not None]
    if errors:
        raise RuntimeError("link extraction failed:\n" + "\n".join(errors))

    # 2) fit on calibration runs, evaluate on test runs
    units = [(fold, val_path, dataset, cli) for group in cli.groups for fold, val_path, dataset in units_of(run_dirs[group])]
    print(f"{len(units)} units to evaluate", flush=True)
    with Pool(cli.workers) as pool:
        results = pool.starmap(evaluate_unit, units, chunksize=1)
    rows, runs, step_s, fits = {}, [], {}, []
    for (_, _, dataset, _), (r, info, freq_s, fit_info) in zip(units, results):
        step_s[dataset] = freq_s
        fits.append(fit_info)
        for name, rs in r.items():
            rows.setdefault(name, []).extend(rs)
        runs += [{**i, "step_s": freq_s} for i in info]
    runs = pd.DataFrame(runs)
    for rs in rows.values():  # delays in seconds: summarize() gets freq_s=1 on step-scaled delays
        for x in rs:
            x["delay"] = None if x["delay"] is None else x["delay"] * step_s[x["dataset"]]

    overall = summary_table(rows, 1.0, ["dataset"])
    grouped = summary_table(rows, 1.0, ["dataset", "network"])
    per_type = summary_table(rows, 1.0, ["dataset", "fault_type"])
    edge_rules = ["edge[link]"] + [f"edge[{scope_rule(s, m, a)}]" for s, m in SCOPE_MODES for a in FA_TARGETS]
    comp = pd.concat([complementarity(runs, e) for e in edge_rules], ignore_index=True)
    overall.to_csv(out_dir / f"overall{suffix}.csv", index=False)
    grouped.to_csv(out_dir / f"by_group{suffix}.csv", index=False)
    per_type.to_csv(out_dir / f"by_fault_type{suffix}.csv", index=False)
    comp.to_csv(out_dir / f"complementarity{suffix}.csv", index=False)
    runs.to_csv(out_dir / f"runs{suffix}.csv", index=False)
    pd.DataFrame(fits).to_csv(out_dir / f"fits{suffix}.csv", index=False)
    pd.set_option("display.width", 250)
    for title, df in (("overall", overall), ("network vs other", grouped)):
        print(f"\n### {title}\n{df.to_string(index=False, float_format='%.3f')}")


if __name__ == "__main__":
    main()
