"""Can simple thresholds detect fault onset, and can a trace-edge graph point at the faulty node?

Part 1 (onset): every per-node series (processed sequence.h5 features + raw-trace service series +
MicroCERL success_rate/latency/qps) is z-scored against the run's own early normal period; a family
alarms when any of its series stays above a threshold for PERSIST bins. The threshold is the 95th
percentile of the scores in the 2 minutes right before injection (5% of runs false-alarm there).

Part 2 (localisation): caller->callee edges from raw spans, scored on latency up, error rate up and
call-rate drop; nodes ranked from the scores of their incoming / outgoing edges.

    python scripts/fault_signal_check.py --limit 3          # smoke test
    python scripts/fault_signal_check.py --workers 8        # full run
"""

import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from preprocess import microcerl, rcabench
from preprocess.trace_edges import _load_spans, read_inject_time

BIN = 15  # seconds per bin
NORMAL_BINS = 8  # test-normal window: the 120 s before injection; earlier bins are the baseline
FAULT_BINS = 16  # fault window: the first 240 s after injection (shorter if the fault ends earlier)
PERSIST = 2  # a series must exceed the threshold in this many consecutive bins
FALSE_ALARM = 0.05
RATE_FLOOR = 0.01  # minimum scale for [0, 1] rates (error rate, 1 - success rate)
FAMILIES = ["latency", "traffic", "errors", "logs", "resource"]
OUT_DIR = Path("outputs/fault_signal_check")

DATASETS = {
    "RE2-TT": "processed_data/RE2/RE2-TT",
    "RE2-OB": "processed_data/RE2/RE2-OB",
    "RCABENCH": "processed_data/RCABENCH/RCABENCH",
    "MICROCERL-BOOKINFO": "processed_data/MICROCERL/MICROCERL-BOOKINFO",
    "MICROCERL-HIPSTER": "processed_data/MICROCERL/MICROCERL-HIPSTER",
    "MICROCERL-SOCKSHOP": "processed_data/MICROCERL/MICROCERL-SOCKSHOP",
    "MICROCERL-BOOKINFO-ALL": "processed_data/MICROCERL/MICROCERL-BOOKINFO-ALL",
    "MICROCERL-HIPSTER-ALL": "processed_data/MICROCERL/MICROCERL-HIPSTER-ALL",
    "MICROCERL-SOCKSHOP-ALL": "processed_data/MICROCERL/MICROCERL-SOCKSHOP-ALL",
}
MICROCERL_SYSTEM = {v[0]: k for k, v in microcerl.SYSTEMS.items()}


def family(feat: str) -> str:
    if any(k in feat for k in ("error", "errs", "drop", "restarts")):
        return "errors"
    if feat in ("log_volume", "template_entropy", "num_templates"):
        return "logs"
    if "reqcount" in feat or feat in ("istio-request-total", "qps") or feat.endswith("request.duration.rate"):
        return "traffic"
    if feat.startswith(("trace-", "istio-latency", "lat-")) or feat.endswith(
        ("request.duration.mean", "use_time.mean", "wait_time.mean")
    ):
        return "latency"
    return "resource"


# --- Loading -------------------------------------------------------------------


def load_sequence(path: Path):
    """Processed features binned to BIN seconds: (DataFrame bin x 'family|node|feat', meta)."""
    with h5py.File(path) as f:
        x, mask, label, ts = f["x"][:], f["node_feature_mask"][:], f["label"][:], f["timestamp"][:]
        feats = json.loads(f.attrs["feature_names"])
        node_info = json.loads(f.attrs["node_info"])
        meta = {"root": str(f.attrs["root_cause"]), "fault_type": str(f.attrs["fault_type"])}
    if not label.any():
        raise ValueError(f"{path}: no fault step")
    inject = ts[np.argmax(label)]
    last_fault_bin = int(np.floor((ts[label == 1].max() - inject) / BIN))
    nodes = sorted(node_info, key=lambda n: node_info[n][0])
    bins = np.floor((ts - inject) / BIN).astype(int)
    cols = {}
    for n, node in enumerate(nodes):
        for j, feat in enumerate(feats):
            if mask[n, j]:
                cols[f"{family(feat)}|{node}|{feat}"] = x[:, n, j]
    df = pd.DataFrame(cols).groupby(bins).mean()
    meta.update(
        inject=float(inject),
        first_bin=int(bins.min()),
        last_bin=min(last_fault_bin, FAULT_BINS - 1),
        services=sorted(n for n in nodes if node_info[n][1] == 1.0),
    )
    return df, meta


def re2_spans(raw_dir: Path) -> pd.DataFrame:
    df = _load_spans(raw_dir / "traces.csv")
    inject = read_inject_time(raw_dir)
    # gRPC status code: 0 ok, > 0 error, NaN not recorded (all of RE2-TT)
    err = (df["statusCode"] > 0).astype(float).where(df["statusCode"].notna())
    return pd.DataFrame({
        "span": df["spanID"], "parent": df["parentSpanID"], "service": df["serviceName"],
        "t": df["startTimeMillis"] / 1e3 - inject, "dur": df["duration"] / 1e3, "err": err,
    })


def rcabench_spans(raw_dir: Path) -> pd.DataFrame:
    case = rcabench.load_case(raw_dir)
    cols = ["time", "span_id", "parent_span_id", "service_name", "duration", "attr.status_code",
            "attr.http.response.status_code", "span_name", "attr.span_kind"]
    df = rcabench._read_both(case, "traces", cols)
    err = ((df["attr.status_code"] == "Error") | (df["attr.http.response.status_code"] >= 500)).astype(float)
    spans = pd.DataFrame({
        "span": df["span_id"], "parent": df["parent_span_id"].replace("", np.nan), "service": df["service_name"],
        "t": df["time"].astype("int64") / 1e9 - case.inject_time, "dur": df["duration"].astype(float) / 1e6, "err": err,
    })
    # SQL client spans are calls into the (untraced) mysql node, as in preprocess/rcabench.py
    sql = (df["attr.span_kind"] == "Client") & df["span_name"].str.match(rcabench.SQL_SPAN_RE, case=False, na=False)
    db_edges = spans[sql].assign(caller=spans["service"], callee=rcabench.DATASTORE_NODE, cdur=spans["dur"])
    return spans, db_edges[["t", "caller", "callee", "dur", "cdur", "err"]]


def microcerl_spans(case, nodes) -> pd.DataFrame:
    df, _ = microcerl.load_spans(case, nodes)
    status = df["statusCode"]
    # HTTP status: >= 500 or 0 (no response) is an error, -1 is not recorded
    err = ((status >= 500) | (status == 0)).astype(float).where(status != -1)
    return pd.DataFrame({
        "span": df["spanID"], "parent": df["parentSpanID"], "service": df["serviceName"],
        "t": df["time"] - case.inject_time, "dur": df["duration"], "err": err,
    })


def microcerl_metrics(case) -> pd.DataFrame:
    """success_rate.csv, latency.csv, svc_qps.csv as 'family|node|feat' columns, binned."""
    out = {}
    for name, feat_of in (("success_rate", lambda c: "1-success"), ("latency", lambda c: "lat-" + c.split("&")[1]),
                          ("svc_qps", lambda c: "qps")):
        df = pd.read_csv(case.run_dir / case.namespace / "metrics" / f"{name}.csv", dtype=str)
        df = df[df["timestamp"] != "timestamp"]  # header rows repeated in concatenated files
        t = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S", utc=True).astype("int64") / 1e9
        bins = np.floor((t - case.inject_time) / BIN).astype(int).to_numpy()
        for c in df.columns:
            if c == "timestamp":
                continue
            node = microcerl.metric_node(c.split("&")[0], case.system)
            v = pd.to_numeric(df[c]).to_numpy()
            feat = feat_of(c)
            if feat == "1-success":
                v = 1.0 - v
            fam = "errors" if feat == "1-success" else family(feat)
            out[f"{fam}|{node}|{feat}"] = pd.Series(v).groupby(bins).mean()
    return pd.DataFrame(out)


def call_edges(spans: pd.DataFrame) -> pd.DataFrame:
    """A span whose parent belongs to another service is a call parent-service -> span-service.
    A span whose parent is absent (untraced client, e.g. the load generator) is called by 'external'.
    dur = callee (server) side; cdur = caller (client) side, only when the parent span has one child."""
    by_id = spans.drop_duplicates("span").set_index("span")
    e = spans.assign(caller=spans["parent"].map(by_id["service"]).where(lambda s: s.notna(), "external"),
                     cdur=spans["parent"].map(by_id["dur"]))
    e = e[e["caller"] != e["service"]]
    single = e.groupby("parent")["span"].transform("size") == 1
    e["cdur"] = e["cdur"].where(single & (e["caller"] != "external"))
    return e.rename(columns={"service": "callee"})[["t", "caller", "callee", "dur", "cdur", "err"]]


def binned(df: pd.DataFrame, keys: list[str], bins: np.ndarray) -> dict:
    """{key tuple: {calls, dur, err[, cdur]}} as arrays over `bins`; no calls -> NaN means."""
    df = df.assign(bin=np.floor(df["t"] / BIN).astype(int))
    df = df[(df["bin"] >= bins[0]) & (df["bin"] <= bins[-1])]
    means = [c for c in ("dur", "cdur", "err") if c in df.columns]
    g = df.groupby(keys + ["bin"]).agg(calls=("dur", "size"), **{c: (c, "mean") for c in means})
    out = {}
    for key, sub in g.groupby(level=list(range(len(keys)))):
        sub = sub.droplevel(list(range(len(keys)))).reindex(bins)
        sub["calls"] = sub["calls"].fillna(0.0)
        out[key if isinstance(key, tuple) else (key,)] = {c: sub[c].to_numpy(dtype=float) for c in sub.columns}
    return out


# --- Scoring -------------------------------------------------------------------


def zscore(v: np.ndarray, base: np.ndarray, rate: bool) -> np.ndarray | None:
    """z against the baseline bins; a [0, 1] rate gets scale >= RATE_FLOOR, any other series
    with a constant baseline has no usable scale and is skipped (None)."""
    b = v[base]
    b = b[np.isfinite(b)]
    if len(b) < 4 or (not rate and b.std() == 0):
        return None
    return (v - b.mean()) / max(b.std(), 0.1 * abs(b.mean()), RATE_FLOOR if rate else 0.0)


def add_error_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Replace error counts by bounded rates: istio errors / requests, error logs / all logs."""
    for col in [c for c in df.columns if c.startswith("errors|")]:
        _, node, feat = col.split("|")
        denom = {"istio-error-total": f"traffic|{node}|istio-request-total",
                 "error_count": f"logs|{node}|log_volume", "log_volume_error": f"logs|{node}|log_volume"}.get(feat)
        if denom is None:
            continue
        if denom in df.columns:
            d = df[denom].where(df[denom] > 0)
            df[f"errors|{node}|{feat}-errrate"] = (df[col] / d).clip(upper=1.0)
        df = df.drop(columns=col)
    return df


def persistent(z: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Per bin of `window`: min of z over the PERSIST bins ending there, all inside the window; NaN -> -inf."""
    z = np.where(np.isfinite(z), z, -np.inf)[window]
    out = np.full(len(z), -np.inf)
    for i in range(PERSIST - 1, len(z)):
        out[i] = z[i - PERSIST + 1 : i + 1].min()
    return out


def run_one(job):
    dataset, seq_path, raw = job
    df, meta = load_sequence(seq_path)
    bins = np.arange(meta["first_bin"], meta["last_bin"] + 1)
    if dataset.startswith("RE2"):
        spans, extra_edges = re2_spans(raw), None
    elif dataset == "RCABENCH":
        spans, extra_edges = rcabench_spans(raw)
    else:
        case, nodes = raw
        spans, extra_edges = microcerl_spans(case, nodes), None
        df = df.join(microcerl_metrics(case), how="outer")
    df = add_error_rates(df.reindex(bins))
    for (svc,), s in binned(spans, ["service"], bins).items():
        df[f"traffic|{svc}|rawtrace-calls"] = s["calls"]
        df[f"latency|{svc}|rawtrace-lat"] = s["dur"]
        if np.isfinite(s["err"]).any():
            df[f"errors|{svc}|rawtrace-errrate"] = s["err"]

    base, normal, fault = bins < -NORMAL_BINS, (bins >= -NORMAL_BINS) & (bins < 0), bins >= 0
    if base.sum() < 4 or fault.sum() < PERSIST:
        raise ValueError(f"{seq_path}: too few baseline/fault bins ({base.sum()}, {fault.sum()})")

    # Part 1: per family, max over its series of the two-sided persistent |z|, per window bin
    onset = []
    for fam in FAMILIES:
        p_norm, p_fault = np.full(normal.sum(), -np.inf), np.full(fault.sum(), -np.inf)
        for col in [c for c in df.columns if c.startswith(fam + "|")]:
            v = df[col].to_numpy(dtype=float)
            z = zscore(v, base, rate=col.endswith(("errrate", "1-success")))
            if z is not None:
                p_norm = np.maximum(p_norm, persistent(np.abs(z), normal))
                p_fault = np.maximum(p_fault, persistent(np.abs(z), fault))
        onset.append({"family": fam, "normal": p_norm, "fault": p_fault})

    # Part 2: edge scores (latency up, error rate up, call drop) -> node scores, per window
    edges = call_edges(spans)
    if extra_edges is not None:
        edges = pd.concat([edges, extra_edges], ignore_index=True)
    edge_rows = []
    for (u, v), s in binned(edges, ["caller", "callee"], bins).items():
        z_calls = zscore(s["calls"], base, False)
        zs = {"lat": zscore(s["dur"], base, False), "clat": zscore(s["cdur"], base, False),
              "err": zscore(s["err"], base, True), "drop": None if z_calls is None else -z_calls}
        for wname, w in (("normal", normal), ("fault", fault)):
            sc = {k: (persistent(z, w).max() if z is not None else -np.inf) for k, z in zs.items()}
            edge_rows.append({"caller": u, "callee": v, "window": wname, **sc})
    e = pd.DataFrame(edge_rows)
    e[["lat", "clat", "err", "drop"]] = e[["lat", "clat", "err", "drop"]].clip(lower=0.0)
    e["deg"] = e[["lat", "clat", "err"]].max(axis=1)
    node_rows = []
    for wname in ("normal", "fault"):
        ew = e[e["window"] == wname]
        for node in meta["services"]:
            inc, out = ew[ew["callee"] == node], ew[ew["caller"] == node]
            if inc.empty and out.empty:
                continue
            node_rows.append({
                "node": node, "window": wname, "in_deg": inc["deg"].max() if len(inc) else 0.0,
                "out_deg": out["deg"].max() if len(out) else 0.0, "in_drop": inc["drop"].max() if len(inc) else 0.0,
                "out_drop": out["drop"].max() if len(out) else 0.0,
            })
    run = {"dataset": dataset, "run": str(seq_path.parent), "fault_type": meta["fault_type"], "root": meta["root"],
           "n_services": len(meta["services"]), "fault_bins": int(fault.sum())}
    return run, onset, node_rows


# --- Jobs and report -------------------------------------------------------------


def jobs_for(dataset: str, limit: int | None):
    seqs = sorted(Path(DATASETS[dataset]).glob("*/*/sequence.h5"))
    if limit is not None:
        seqs = seqs[:: max(1, len(seqs) // limit)][:limit]
    if dataset.startswith("RE2"):
        return [(dataset, s, Path("data") / dataset / s.parent.parent.name / s.parent.name) for s in seqs]
    if dataset == "RCABENCH":
        return [(dataset, s, Path("data/rcabench") / s.parent.name) for s in seqs]
    all_apps = dataset.endswith(microcerl.ALL_SUFFIX)
    system = MICROCERL_SYSTEM[dataset.removesuffix(microcerl.ALL_SUFFIX)]
    cases = microcerl.find_cases(Path("data/microcerl") / system, [])
    nodes = microcerl.find_nodes_all(cases) if all_apps else microcerl.find_nodes(cases)
    by_id = {c.case_id: c for c in cases}
    return [(dataset, s, (by_id[f"{s.parent.parent.name}_{s.parent.name}"], nodes)) for s in seqs]


def safe_run(job):
    try:
        return run_one(job)
    except ValueError as exc:  # reported, not hidden: counted as skipped in the summary
        return str(exc)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def report(runs: pd.DataFrame, onset: pd.DataFrame, nodes: pd.DataFrame):
    pd.set_option("display.width", 200)
    for ds, r in runs.groupby("dataset", sort=False):
        print(f"\n######## {ds}: {len(r)} runs")
        o = onset[onset["dataset"] == ds]
        o = pd.concat([o, o.groupby("run").agg(  # 'any' = max over all families
            dataset=("dataset", "first"), normal=("normal", lambda s: np.max(np.stack(s.tolist()), 0)),
            fault=("fault", lambda s: np.max(np.stack(s.tolist()), 0))).reset_index().assign(family="any")])
        o = o.merge(r[["run", "fault_type"]], on="run")
        rows, per_type = [], {}
        for fam, of in o.groupby("family", sort=False):
            norm_max = np.array([a.max() for a in of["normal"]])
            fault_max_eq = np.array([a[:NORMAL_BINS].max() for a in of["fault"]])  # same length as normal
            thr = np.quantile(norm_max, 1 - FALSE_ALARM)
            hit = [np.flatnonzero(a > thr) for a in of["fault"]]
            delay = np.array([(h[0] + 1) * BIN if len(h) else np.nan for h in hit])
            rows.append({"family": fam, "AUC(120s)": auc(fault_max_eq, norm_max), "threshold": thr,
                         "detect%": 100 * np.isfinite(delay).mean(), "median_delay_s": np.nanmedian(delay)
                         if np.isfinite(delay).any() else np.nan})
            per_type[fam] = pd.Series(np.isfinite(delay), index=of["fault_type"].values).groupby(level=0).mean() * 100
        print(f"-- onset detection (threshold = {100 * (1 - FALSE_ALARM):.0f}th pct of pre-fault scores, "
              f"fault window <= {FAULT_BINS * BIN}s, persist {PERSIST}x{BIN}s)")
        print(pd.DataFrame(rows).round(2).to_string(index=False))
        counts = r["fault_type"].value_counts().rename("runs")
        print("-- detect% by fault type")
        print(pd.DataFrame(per_type).join(counts).round(0).to_string())

        n = nodes[nodes["dataset"] == ds]
        thr = np.quantile(n.loc[n["window"] == "normal", ["in_deg", "out_drop"]].max(axis=1), 1 - FALSE_ALARM)
        res = []
        for run_id, nf in n[n["window"] == "fault"].groupby("run"):
            root = r.loc[r["run"] == run_id, "root"].iloc[0]
            scores = {"in_deg": nf["in_deg"], "frontier": nf["in_deg"] - nf["out_deg"],
                      "frontier+drop": np.maximum(nf["in_deg"] - nf["out_deg"], nf["out_drop"] - nf["in_drop"])}
            row = {"run": run_id, "in_graph": root in set(nf["node"]), "graph_size": len(nf)}
            flagged = nf[np.maximum(nf["in_deg"], nf["out_drop"]) > thr]["node"]
            row["n_flagged"], row["root_flagged"] = len(flagged), root in set(flagged)
            for name, s in scores.items():
                if row["in_graph"]:
                    rs = s[nf["node"] == root].iloc[0]
                    row[name] = 1 + (s > rs).sum() + 0.5 * ((s == rs).sum() - 1)  # average rank on ties
                else:
                    row[name] = np.inf
            res.append(row)
        res = pd.DataFrame(res).merge(r[["run", "fault_type"]], on="run")
        print(f"-- trace-graph localisation: root cause in graph {100 * res['in_graph'].mean():.0f}%, "
              f"mean graph size {res['graph_size'].mean():.1f} services")
        print(f"   flagged (max(in_deg, out_drop) > {thr:.2f}, 95th pct of pre-fault node scores): root flagged "
              f"{100 * res['root_flagged'].mean():.0f}%, mean flagged {res['n_flagged'].mean():.1f}")
        acc = {name: {f"AC@{k}": 100 * (res[name] <= k).mean() for k in (1, 3, 5)} for name in scores}
        print(pd.DataFrame(acc).T.round(0).to_string())
        print("-- AC@3 (frontier+drop) / root flagged % by fault type")
        print(res.groupby("fault_type").agg(runs=("run", "size"), ac3=("frontier+drop", lambda s: 100 * (s <= 3).mean()),
                                            flagged=("root_flagged", lambda s: 100 * s.mean())).round(0).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--limit", type=int, default=None, help="runs per dataset (smoke test)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--report_only", action="store_true", help="re-print the report from saved results")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / ("results.pkl" if args.limit is None else "results_smoke.pkl")
    if args.report_only:
        report(*pickle.loads(out.read_bytes()))
        return

    jobs = [j for ds in args.datasets for j in jobs_for(ds, args.limit)]
    with Pool(args.workers) as pool:
        results = pool.map(safe_run, jobs, chunksize=1)
    runs, onset, nodes, skipped = [], [], [], []
    for job, res in zip(jobs, results):
        if isinstance(res, str):
            skipped.append(res)
            continue
        run, on, nd = res
        runs.append(run)
        onset += [{"dataset": run["dataset"], "run": run["run"], **o} for o in on]
        nodes += [{"dataset": run["dataset"], "run": run["run"], **n} for n in nd]
    print(f"{len(runs)} runs done, {len(skipped)} skipped")
    for s in skipped:
        print("  skipped:", s)
    runs, onset, nodes = pd.DataFrame(runs), pd.DataFrame(onset), pd.DataFrame(nodes)
    out.write_bytes(pickle.dumps((runs, onset, nodes)))
    report(runs, onset, nodes)


if __name__ == "__main__":
    main()
