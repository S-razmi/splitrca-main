"""Link evidence and backward edges for RCA, on the saved per-fault graphs of the pagerank_gating_study (Nov 9 runs).
Every test fault at the true fault time, one central computation, every pod with a positive score restarts with its score.
Settings are chosen on fold 0 (macro Avg@5) and reported on folds 1 and 2, with paired bootstrap intervals.

    python temp/edge_evidence_study/edge_evidence_study.py [results_dir]

results_dir defaults to temp/pagerank_gating_study/results and must hold stage_a/graphs.pkl, stage_d/edges.pkl and
alarm_concentration/alarms_per_fault.csv.

Methods
  local            rank by the mean anomaly score z
  walk             forward push on degraded links (severity > 1), share alpha = 0.6       (the v3 walk)
  walk+back        the same plus callee -> caller edges with weight beta * severity
  link evidence    restart = (1 - lam) * e + lam * sum(e) * q / sum(q), where q[v] = sum of log(severity) over the
                   links with severity > tau that touch v (as caller, callee or both); no walk when alpha = 0
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

K = ["dataset", "fault_type", "run", "root_cause", "fold"]
NETWORK = {"delay", "loss", "network-bandwidth", "network-corrupt", "network-delay", "network-loss", "network-partition"}


def load(res):
    graphs = pickle.load(open(res / "stage_a/graphs.pkl", "rb"))
    edges = pickle.load(open(res / "stage_d/edges.pkl", "rb"))
    alarms = pd.read_csv(res / "alarm_concentration/alarms_per_fault.csv", dtype={"run": str})
    detected = {tuple(r[k] for k in K): bool(r["detected"]) for r in alarms.to_dict("records")}
    out = []
    for g in graphs:
        key = tuple(g[k] for k in K)
        ix = {n: i for i, n in enumerate(g["names"])}
        out.append(dict(dataset=g["dataset"], ft=g["fault_type"], fold=g["fold"], net=g["fault_type"] in NETWORK, detected=detected[key],
                        e=np.asarray(g["evidence"], float), z=np.asarray(g["z"], float), root=ix[g["root_cause"]], n=len(ix),
                        edges=[(ix[c], ix[v], float(w)) for c, v, w in edges[key] if c in ix and v in ix and c != v]))
    return out


def rank_of(score, tie, root):
    order = np.lexsort((np.arange(len(score)), -tie, -score))
    return int(np.where(order == root)[0][0]) + 1


def method(s, lam=0.0, ends="both", tau=2.0, alpha=0.6, beta=0.0):
    n, e, ed = s["n"], s["e"], s["edges"]
    restart = e.copy()
    if lam > 0:
        q = np.zeros(n)
        for c, v, sv in ed:
            if sv > tau:
                if ends in ("both", "callee"):
                    q[v] += np.log(sv)
                if ends in ("both", "caller"):
                    q[c] += np.log(sv)
        if q.sum() > 0:
            restart = (1 - lam) * e + lam * (e.sum() if e.sum() > 0 else 1.0) * q / q.sum()
    if alpha == 0:
        return rank_of(restart, s["z"], s["root"])
    w = {}
    for c, v, sv in ed:
        if sv > 1.0:
            w[(c, v)] = w.get((c, v), 0.0) + sv
            if beta > 0:
                w[(v, c)] = w.get((v, c), 0.0) + beta * sv
    tot = np.zeros(n)
    for (c, v), x in w.items():
        tot[c] += x
    M = np.eye(n)
    for (c, v), x in w.items():
        M[v, c] -= alpha * x / tot[c]
    return rank_of(np.linalg.solve(M, restart), s["z"], s["root"])  # dangling mass only rescales, so it is left out


def avg5(x):
    return np.mean([(np.asarray(x) <= k) for k in range(1, 6)], axis=0)


def ac1(x):
    return (np.asarray(x) <= 1).astype(float)


def macro(d, col, f):
    return float(np.mean([f(g[col]).mean() for _, g in d.groupby("dataset")]))


def boot(d, a, b, f, n=2000):
    rng = np.random.default_rng(0)
    parts = [(f(g[a]) - f(g[b])) for _, g in d.groupby("dataset")]
    draws = [np.mean([p[rng.integers(0, len(p), len(p))].mean() for p in parts]) for _ in range(n)]
    return float(np.mean([p.mean() for p in parts])), np.percentile(draws, [2.5, 97.5])


def main():
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("temp/pagerank_gating_study/results")
    S = load(res)
    grid = {"local": dict(alpha=0.0), "walk (v3)": dict(), "walk+back 0.3": dict(beta=0.3)}
    for lam in (0.2, 0.3, 0.4, 0.5):
        for tau in (1.0, 1.5, 2.0):
            grid[f"link evidence only lam={lam} tau={tau}"] = dict(lam=lam, tau=tau, alpha=0.0)
    for lam in (0.1, 0.2, 0.3):
        for tau in (1.0, 1.5, 2.0):
            for beta in (0.0, 0.3):
                grid[f"link evidence + walk lam={lam} tau={tau} beta={beta}"] = dict(lam=lam, tau=tau, beta=beta)
    rows = []
    for s in S:
        r = {k: s[k] for k in ("dataset", "ft", "fold", "net", "detected")}
        r.update({name: method(s, **kw) for name, kw in grid.items()})
        rows.append(r)
    df = pd.DataFrame(rows)
    sel, rep = df[df.fold == "fold0"], df[df.fold != "fold0"]
    pick = lambda prefix: max((c for c in grid if c.startswith(prefix)), key=lambda c: macro(sel, c, avg5))
    only, both = pick("link evidence only"), pick("link evidence + walk")
    cols = ["local", "walk (v3)", "walk+back 0.3", only, both]
    pd.set_option("display.width", 220)
    print(f"{len(S)} faults; chosen on fold 0 ({len(sel)}), reported on folds 1+2 ({len(rep)})\n")
    print(pd.DataFrame({c: {f"{t} {m}": macro(d, c, f) for t, d in (("all", rep), ("network", rep[rep.net]), ("other", rep[~rep.net]))
                            for m, f in (("Avg@5", avg5), ("AC@1", ac1))} for c in cols}).T.round(3).to_string())
    print("\npaired differences, macro over datasets, 95% interval")
    for a, b in ((both, "local"), (both, "walk (v3)"), (both, only), (only, "local"), ("walk+back 0.3", "walk (v3)"), ("walk (v3)", "local")):
        (m5, c5), (m1, c1) = boot(rep, a, b, avg5), boot(rep, a, b, ac1)
        print(f"  {a}  minus  {b}:  Avg@5 {m5:+.3f} [{c5[0]:+.3f}, {c5[1]:+.3f}]   AC@1 {m1:+.3f} [{c1[0]:+.3f}, {c1[1]:+.3f}]")
    print("\nper dataset, Avg@5 / AC@1 (folds 1+2)")
    print(rep.groupby("dataset").apply(lambda g: pd.Series({c: f"{avg5(g[c]).mean():.3f} / {ac1(g[c]).mean():.3f}" for c in cols})).to_string())
    print("\ndetected and undetected faults (all folds), macro Avg@5 / AC@1")
    for tag, d in (("detected", df[df.detected]), ("undetected", df[~df.detected])):
        print(f"  {tag} ({len(d)}): " + "; ".join(f"{c}: {macro(d, c, avg5):.3f} / {macro(d, c, ac1):.3f}" for c in cols))
    print("\nRCABENCH by fault type (all folds, n >= 20), Avg@5")
    t = df[df.dataset == "RCABENCH"].groupby("ft").apply(lambda g: pd.Series({"n": len(g), **{c: avg5(g[c]).mean() for c in cols}}))
    print(t[t.n >= 20].round(3).to_string())


if __name__ == "__main__":
    main()
