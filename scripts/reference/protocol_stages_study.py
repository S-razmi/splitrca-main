import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np, pandas as pd
import agent_protocol_study as P
RES = Path(sys.argv[1] if len(sys.argv) > 1 else "temp/pagerank_gating_study/results")
S = P.load(RES)
HDR, ENTRY, LINK = P.HDR, P.ENTRY, P.LINK

def central(s, alpha=0.6, beta=0.3, tau=2.0, mu=0.25, e=None, edges=None):
    n = s["n"]; e = s["e"] if e is None else e; edges = s["edges"] if edges is None else edges
    w = {}
    for c, v, sv in edges:
        if sv > 1.0:
            w[(c, v)] = w.get((c, v), 0.0) + sv
            if beta > 0: w[(v, c)] = w.get((v, c), 0.0) + beta * sv
    tot = np.zeros(n)
    for (c, v), x in w.items(): tot[c] += x
    M = np.eye(n)
    for (c, v), x in w.items(): M[v, c] -= alpha * x / tot[c]
    start = e.copy()
    for c, v, sv in edges:
        if sv > tau:
            start[c] += mu * np.log(sv); start[v] += mu * np.log(sv)
    return np.linalg.solve(M, start)

def starters(s):
    host = s["host"]
    return sorted({host[i] for i in P.alarmed_pods(s)} | {host[c] for c, v, sv in s["edges"] if sv > P.TAU})

def merged_rank(s, score, listed):
    """rank of the root among the pods the aggregator knows about (listed), by score then z"""
    order = sorted(listed, key=lambda i: (-score[i], -s["z"][i]))
    return order.index(s["root"]) + 1 if s["root"] in order else 99

def stage(s, st, kind):
    host, n, e, z = s["host"], s["n"], s["e"], s["z"]
    act = set(st); mine = [i for i in range(n) if host[i] in act]
    msgs = len(st)
    if kind == "A":  # own anomaly lists only
        listed = [i for g in st for i in sorted([i for i in range(n) if host[i] == g], key=lambda i: (-e[i], -z[i]))[:5]]
        return merged_rank(s, e, listed), msgs, HDR * msgs + 20 * len(listed)
    own_edges = [(c, v, sv) for c, v, sv in s["edges"] if host[c] in act]
    if kind in ("B0", "B1"):  # blame summed at the aggregator; B1 adds a push on each agent's own pods and own links
        y = np.zeros(n); extra = np.zeros(n); n_extra = 0
        for g in st:
            pods = [i for i in range(n) if host[i] == g]
            loc = np.zeros(n); loc[pods] = e[pods]
            for c, v, sv in own_edges:
                if host[c] == g and sv > P.TAU:
                    b = P.MU * np.log(sv); loc[c] += b
                    if host[v] == g: loc[v] += b
                    else: extra[v] += b; n_extra += 1
            if kind == "B1":
                sub = [(c, v, sv) for c, v, sv in own_edges if host[c] == g and host[v] == g]
                zero = dict(s, edges=sub)
                loc2 = central(zero, e=loc, edges=sub, tau=1e9)  # start scores already hold the blame
                loc = np.where(np.isin(np.arange(n), pods), loc2, 0.0)
            top = sorted(pods, key=lambda i: (-loc[i], -z[i]))[:5]
            y[top] = loc[top]
        listed = sorted(set(np.nonzero(y)[0]) | set(np.nonzero(extra)[0]) | {i for g in st for i in sorted([i for i in range(n) if host[i] == g], key=lambda i: (-(y[i]), -z[i]))[:5]})
        return merged_rank(s, y + extra, listed), msgs, HDR * msgs + 20 * 5 * msgs + ENTRY * n_extra
    if kind == "C":  # started agents send pod scores and own degraded links; the aggregator solves
        em = np.zeros(n); em[mine] = e[mine]
        y = central(s, e=em, edges=own_edges)
        listed = sorted(set(mine) | {v for c, v, sv in own_edges})
        nb = HDR * msgs + ENTRY * int((em > 0).sum()) + LINK * sum(sv > 1 for c, v, sv in own_edges)
        return merged_rank(s, y, listed), msgs, nb

rows = []
for s in S:
    st = starters(s)
    r = dict(dataset=s["dataset"], fold=s["fold"], net=s["net"], answered=bool(st), local=P.rank_of(s["z"], s["z"], s["root"]), central=P.rank_of(P.central(s), s["z"], s["root"]))
    if st:
        for k in ("A", "B0", "B1", "C"):
            r[k], r[k + " msgs"], r[k + " bytes"] = stage(s, st, k)
        for name, cap in (("D1", 1), ("D2", 2)):
            rank, c, _ = P.simulate(s, st, max_rounds=cap)
            r[name], r[name + " msgs"], r[name + " bytes"] = rank, c["msgs"], c["bytes"]
    rows.append(r)
df = pd.DataFrame(rows); ans = df[df.answered]
show = lambda d, c: f"{P.macro(d, c, P.avg5):.3f} / {P.macro(d, c, P.ac1):.3f}"
print(f"answered {df.answered.mean():.3f}")
print("design                  | folds 1+2 all | network | other | fold 0 | msgs | KB")
for k in ("local", "A", "B0", "B1", "C", "D1", "D2", "central"):
    rep, f0 = ans[ans.fold != "fold0"], ans[ans.fold == "fold0"]
    cost = f"{ans[k + ' msgs'].mean():5.1f} | {ans[k + ' bytes'].mean() / 1e3:5.2f}" if k + " msgs" in ans else "  -   |   -  "
    print(f"{k:23s} | {show(rep, k)} | {show(rep[rep.net], k)} | {show(rep[~rep.net], k)} | {show(f0, k)} | {cost}")


print("\ncentral, all faults: parameter checks (folds 1+2 | fold 0)")
def row(tag, **kw):
    d = pd.DataFrame([dict(dataset=s["dataset"], fold=s["fold"], net=s["net"], r=P.rank_of(central(s, **kw), s["z"], s["root"])) for s in S])
    a, b = d[d.fold != "fold0"], d[d.fold == "fold0"]
    print(f"{tag:42s} {show(a, 'r')} net {show(a[a.net], 'r')} | {show(b, 'r')}")
row("base (a .6, b .3, tau 2, mu .25)")
row("no gate: tau 1", tau=1.0)
row("beta 1 (links two-way, equal)", beta=1.0)
row("beta 0 (forward only)", beta=0.0)
row("beta 1 and tau 1", beta=1.0, tau=1.0)
row("alpha 0.4", alpha=0.4); row("alpha 0.8", alpha=0.8); row("alpha 0.85, beta 1, tau 1", alpha=0.85, beta=1.0, tau=1.0)
row("no PageRank (alpha 0): blame only", alpha=0.0)
row("no PageRank, tau 1", alpha=0.0, tau=1.0)
row("mu 0.1", mu=0.1); row("mu 0.5", mu=0.5); row("mu 1.0", mu=1.0); row("mu 1.0, tau 1, beta 1", mu=1.0, tau=1.0, beta=1.0)
row("no blame (mu 0), walk only", mu=0.0)
