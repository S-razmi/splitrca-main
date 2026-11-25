"""Spec 11.0.1: do client spans name their callee from the caller's own data?

For every run, each client span of a caller is checked for a destination field (gRPC service in the
operation name, URL host, SQL statement, MicroCERL call_instance). The callee found by the joined loader
(the service of the child span) is the reference. Also measured: how often one (caller, span name) group
points to one callee only (can a warm-up identity map name the calls?), destination names that match no
node, and the calls left out (non-node callers or targets).

    python scripts/link_table_check.py destination --max_runs 2            # smoke test
    python scripts/link_table_check.py destination --workers 8             # all runs
"""

import argparse
import json
import pickle
import re
import sys
from collections import Counter
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess import microcerl, rcabench  # noqa: E402
from preprocess.local_edges import dest_from_name  # noqa: E402
from preprocess.trace_edges import DB_OP_RE, _load_spans, datastore_of  # noqa: E402
from scripts.fault_signal_check import DATASETS, jobs_for  # noqa: E402

OUT = Path("outputs/link_table_check")


def joined_callee(df, span, parent, service):
    """{parent span id: callee} for parents with exactly one child span in another service (the joined rule)."""
    svc = df.set_index(span)[service]
    child = df[df[parent].isin(svc.index)]
    child = child[child[service] != child[parent].map(svc)]
    n = child.groupby(parent)[service].transform("size")
    return child[n == 1].set_index(parent)[service], set(child[parent])


def re2_calls(raw, nodes):
    df = _load_spans(raw / "traces.csv")
    services = set(df["serviceName"]) | set(nodes)  # callees may be untraced model nodes (RE2-OB cartservice)
    unmatched = Counter()
    single, parents = joined_callee(df, "spanID", "parentSpanID", "serviceName")
    db = df["operationName"].str.match(DB_OP_RE, na=False)
    dest = df["operationName"].map(lambda n: dest_from_name(n, services, unmatched))
    dest = dest.where(dest != df["serviceName"])  # server spans name their own service
    has_child = df["spanID"].isin(parents)
    is_client = has_child | dest.notna() | db
    store = df["serviceName"].map(lambda s: datastore_of(s, set(nodes)))
    calls = pd.DataFrame({
        "caller": df["serviceName"], "kind": np.where(db, "db", "call"), "name": df["operationName"],
        "dest": np.where(db, store, dest), "joined": np.where(db, store, df["spanID"].map(single)),
        "child_only": has_child & dest.isna() & ~db,  # client span only through the join
    })[is_client.to_numpy()]
    return calls, unmatched, 0


def rcabench_calls(raw):
    case = rcabench.load_case(raw)
    df = rcabench._read_both(case, "traces", ["span_id", "parent_span_id", "service_name", "span_name", "attr.span_kind"])
    df = df.drop_duplicates("span_id")
    unmatched = Counter()
    single, _ = joined_callee(df, "span_id", "parent_span_id", "service_name")
    client = df["attr.span_kind"] == "Client"
    left_out = int((client & ~df["service_name"].isin(rcabench.NODES)).sum())  # loadgenerator: not a model node
    cl = df[client & df["service_name"].isin(rcabench.NODES)]
    sql = cl["span_name"].str.match(rcabench.SQL_SPAN_RE, case=False, na=False) & (cl["service_name"] != rcabench.DATASTORE_NODE)
    dest = cl["span_name"].map(lambda n: dest_from_name(n, set(rcabench.NODES), unmatched))
    calls = pd.DataFrame({
        "caller": cl["service_name"], "kind": np.where(sql, "db", "call"), "name": cl["span_name"],
        "dest": np.where(sql, rcabench.DATASTORE_NODE, dest),
        "joined": np.where(sql, rcabench.DATASTORE_NODE, cl["span_id"].map(single)), "child_only": False,
    })
    return calls, unmatched, left_out


def microcerl_calls(case, nodes):
    rows, left_out = [], 0
    for name in ("normal.pkl", "abnormal.pkl"):
        with open(case.run_dir / case.namespace / "trace" / name, "rb") as f:
            for r in pickle.load(f):
                for i, (src, dst) in enumerate(r["call_instance"]):
                    caller = microcerl.instance_node(src, case, set(nodes))
                    if caller is None or r["timestamp"][2 * i] <= 0:
                        continue
                    callee = microcerl.instance_node(dst, case, set(nodes))
                    if callee is None:  # external target or another namespace, not a model node
                        left_out += 1
                        continue
                    rows.append((caller, "call", r["call"][i] if "call" in r else None, callee, callee, False))
    calls = pd.DataFrame(rows, columns=["caller", "kind", "name", "dest", "joined", "child_only"])
    return calls, Counter(), left_out


def run_one(job):
    dataset, seq, raw = job
    with h5py.File(seq) as f:
        nodes = list(json.loads(f.attrs["node_info"]))
    if dataset.startswith("RE2"):
        (calls, unmatched, left_out), run = re2_calls(raw, nodes), f"{raw.parent.name}/{raw.name}"
    elif dataset == "RCABENCH":
        (calls, unmatched, left_out), run = rcabench_calls(raw), raw.name
    else:
        (calls, unmatched, left_out), run = microcerl_calls(*raw), raw[0].case_id
    calls = calls.replace({np.nan: None})
    c = calls.assign(
        has_dest=calls["dest"].notna(), has_join=calls["joined"].notna(),
        agree=calls["dest"].notna() & (calls["dest"] == calls["joined"]),
        dest_only=calls["dest"].notna() & calls["joined"].isna(),
        no_name=calls["dest"].isna() & calls["joined"].isna(),
    )
    counts = c.groupby(["caller", "kind"]).agg(
        client=("has_dest", "size"), dest=("has_dest", "sum"), joined=("has_join", "sum"), agree=("agree", "sum"),
        dest_only=("dest_only", "sum"), child_only=("child_only", "sum"), no_name=("no_name", "sum"),
    ).reset_index().assign(dataset=dataset, run=run)
    # (caller, span name) groups of joined calls: does one group point to one callee only?
    j = c[(c["kind"] == "call") & c["has_join"]]
    groups = j.groupby(["caller", "name"])["joined"].agg(
        calls="size", callees="nunique", top=lambda s: s.value_counts().iloc[0] / len(s),
    ).reset_index().assign(dataset=dataset, run=run)
    unmatched = pd.DataFrame(list(unmatched.items()), columns=["name", "count"]).assign(dataset=dataset, run=run)
    return counts, groups, unmatched, pd.DataFrame([{"dataset": dataset, "run": run, "left_out": left_out}])


def summarize(counts, groups, unmatched, left_out):
    cols = ["client", "dest", "joined", "agree", "dest_only", "child_only", "no_name"]
    lines = []
    for title, keys in (("Per dataset and kind", ["dataset", "kind"]), ("Per dataset and caller (calls only)", ["dataset", "caller"])):
        d = counts if keys[1] == "kind" else counts[counts["kind"] == "call"]
        t = d.groupby(keys)[cols].sum().reset_index()
        t["share_dest"] = t["dest"] / t["client"]
        t["share_joined"] = t["joined"] / t["client"]
        t["agree_of_joined"] = (t["agree"] / t["joined"]).where(t["joined"] > 0)
        lines += [f"## {title}", "", t.to_markdown(index=False, floatfmt=".3f"), ""]
    g = groups.assign(single=groups["callees"] == 1, top95=groups["top"] >= 0.95)
    amb = g.groupby("dataset").apply(lambda x: pd.Series({
        "groups": len(x), "share_groups_single": x["single"].mean(), "share_groups_top95": x["top95"].mean(),
        "share_calls_single": x.loc[x["single"], "calls"].sum() / x["calls"].sum(),
        "share_calls_top95": x.loc[x["top95"], "calls"].sum() / x["calls"].sum(),
    })).reset_index()
    lines += ["## Ambiguity of (caller, span name) groups (calls between services with a joined callee, per run)", "",
              amb.to_markdown(index=False, floatfmt=".3f"), ""]
    lo = left_out.groupby("dataset")["left_out"].sum().reset_index()
    lines += ["## Calls left out (caller or target not a model node)", "", lo.to_markdown(index=False), ""]
    um = unmatched.groupby(["dataset", "name"])["count"].sum().reset_index().sort_values("count", ascending=False)
    lines += ["## Destination names that match no service or node", "",
              um.to_markdown(index=False) if len(um) else "None.", ""]
    lines += [
        "**Terms.** `client` is the number of client spans of the caller, summed over runs. `dest` is the number of client "
        "spans that carry a destination field (gRPC service in the operation name, URL host, SQL statement for database "
        "calls, MicroCERL call_instance). `joined` is the number of client spans whose callee the joined loader finds (one "
        "child span in another service). `agree` is the number of spans where the destination field names the same callee "
        "as the join. `dest_only` is the number of spans with a destination field but no child span (a call into an "
        "untraced service). `child_only` is the number of spans that count as client spans only because they have a child "
        "in another service, which needs the join (RE2 only). `no_name` is the number of client spans named by neither "
        "the destination field nor the join. `share_dest` = dest / client, `share_joined` = joined / client, "
        "`agree_of_joined` = agree / joined.",
        "",
        "In the ambiguity table, a group is one (caller, span name) pair within one run, over calls whose callee the join "
        "finds. `share_groups_single` is the share of groups whose calls all go to one callee. `share_groups_top95` is the "
        "share of groups whose most frequent callee takes at least 95% of the calls. The two `share_calls_*` columns are "
        "the same shares weighted by the number of calls.",
        "",
        "Client spans: RE2 has no span kind, so a client span is a span with a child in another service, a span whose "
        "operation name names another service, or a database span (DB_OP_RE). RCABench uses attr.span_kind == Client. "
        "MicroCERL uses the observed client side of each call record; its destination is the reference itself. "
        "Left out: RCABench loadgenerator client spans, and MicroCERL calls to targets outside the model nodes.",
    ]
    return "\n".join(lines)


# --- 11.0.3: joined against caller-only (local) table ------------------------------------------------------------------

WINDOW_SEC = {"RE2-OB": 300, "RE2-TT": 300, "RCABENCH": 225, "MICROCERL-BOOKINFO": 180, "MICROCERL-HIPSTER": 180,
              "MICROCERL-SOCKSHOP": 180}  # rca_window x step of the saved runs


def severity(e, L):
    """Severity per (caller, callee): mean latency in [0, L) over the p95 in [-L, 0), the largest over kinds."""
    pre, post = e[(e.t >= -L) & (e.t < 0)], e[(e.t >= 0) & (e.t < L)]
    p95 = pre.groupby(["caller", "callee", "kind"])["lat"].quantile(0.95)
    mean = post.groupby(["caller", "callee", "kind"])["lat"].mean()
    sev = (mean / p95[p95 > 0]).dropna()
    return sev.groupby(level=[0, 1]).max()


def compare_one(job):
    dataset, seq = job
    with h5py.File(seq) as f:
        root = str(f.attrs["root_cause"])
        fault = str(f.attrs["fault_type"])
    j = pd.read_parquet(seq.parent / "trace_edges.parquet")
    l = pd.read_parquet(seq.parent / "trace_edges_local.parquet")
    L = WINDOW_SEC[dataset]
    named = l[l["named"]]
    pj, pl = set(zip(j.caller, j.callee)), set(zip(named.caller, named.callee))
    touch = lambda pairs: {x for x in pairs if root in x}
    sj, sl = severity(j, L), severity(named, L)
    both = sj.index.intersection(sl.index)
    diff = (sl[both] - sj[both]).abs()
    inc = l[(l.t >= 0) & (l.t < L)]
    return dict(dataset=dataset, run=str(seq.parent), fault_type=fault, root=root,
                links_joined=len(pj), links_local=len(pl), links_kept=len(pj & pl), links_only_local=len(pl - pj),
                cause_links_joined=len(touch(pj)), cause_links_kept=len(touch(pj) & touch(pl)),
                calls_joined=len(j), calls_local_named=len(named), unnamed=int((~l["named"]).sum()), client_spans=len(l),
                unnamed_incident=int((~inc["named"]).sum()), client_incident=len(inc),
                sev_links_compared=len(both), sev_abs_diff_median=float(diff.median()) if len(diff) else np.nan,
                sev_abs_diff_max=float(diff.max()) if len(diff) else np.nan,
                sev_degraded_agree=float(((sl[both] > 1) == (sj[both] > 1)).mean()) if len(both) else np.nan)


def compare_summary(df):
    g = df.groupby("dataset")
    t = pd.DataFrame({
        "runs": g.size(),
        "joined links found locally": g.links_kept.sum() / g.links_joined.sum(),
        "links only in the local table (per run)": g.links_only_local.mean(),
        "cause links found locally": g.cause_links_kept.sum() / g.cause_links_joined.sum(),
        "local named calls / joined calls": g.calls_local_named.sum() / g.calls_joined.sum(),
        "unnamed client spans": g.unnamed.sum() / g.client_spans.sum(),
        "severity |diff|, median": g.sev_abs_diff_median.median(),
        "same degraded (> 1) decision": g.sev_degraded_agree.mean(),
    }).reset_index()
    ft = df.groupby(["dataset", "fault_type"]).apply(lambda x: x.unnamed_incident.sum() / max(x.client_incident.sum(), 1))
    ft = ft[ft > 0].rename("unnamed share in the incident window").reset_index()
    lines = ["# Joined against caller-only (local) link table (spec 11.0.3)", "", t.to_markdown(index=False, floatfmt=".3f"), "",
             "**Terms.** A link is a (caller, callee) pair seen in the run. 'Joined links found locally' is the share of the "
             "joined table's links that the local table also names; 'cause links' are those that touch the cause. 'Local "
             "named calls / joined calls' compares row counts (one row per call). 'Unnamed client spans' are client spans "
             "whose callee could not be named (RCABENCH: no child span). Severity is the mean latency in the incident "
             "window [0, L) over the p95 in [-L, 0) at the true fault time, compared on links in both tables; 'same "
             "degraded decision' is the share of those links where both tables agree on severity > 1. RE2-OB and MicroCERL "
             "take the destination recorded in the caller's span; RE2-TT and RCABENCH have no such field and recover it "
             "from the joined traces, so on RE2-TT the local table equals the joined table by construction and its rows "
             "are not informative.", "",
             "## Unnamed client spans in the incident window, by fault type (only types with any)", "",
             ft.to_markdown(index=False, floatfmt=".4f") if len(ft) else "None.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["destination", "compare"])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--max_runs", type=int, default=None, help="runs per dataset (smoke test)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="", help="suffix of the output folder")
    a = ap.parse_args()
    if a.part == "compare":
        jobs = [(ds, seq) for ds in a.datasets for _, seq, _ in jobs_for(ds, a.max_runs)
                if (seq.parent / "trace_edges_local.parquet").is_file()]
        with Pool(a.workers) as pool:
            df = pd.DataFrame(pool.map(compare_one, jobs, chunksize=4))
        out = OUT / f"compare_{datetime.now():%Y%m%d_%H%M%S}{a.tag}"
        out.mkdir(parents=True)
        df.to_csv(out / "per_run.csv", index=False)
        text = compare_summary(df)
        (out / "summary.md").write_text(text + "\n")
        print(text)
        print(f"\nwritten to {out}")
        return
    jobs = [j for ds in a.datasets for j in jobs_for(ds, a.max_runs)]
    with Pool(a.workers) as pool:
        parts = pool.map(run_one, jobs, chunksize=1)
    counts, groups, unmatched, left_out = (pd.concat([p[i] for p in parts], ignore_index=True) for i in range(4))
    out = OUT / f"destination_{datetime.now():%Y%m%d_%H%M%S}{a.tag}"
    out.mkdir(parents=True)
    for name, df in (("counts", counts), ("groups", groups), ("unmatched", unmatched), ("left_out", left_out)):
        df.to_csv(out / f"{name}.csv", index=False)
    text = summarize(counts, groups, unmatched, left_out)
    (out / "summary.md").write_text(text + "\n")
    print(text)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
