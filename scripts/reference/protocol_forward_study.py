import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np, pandas as pd
import agent_protocol_study as P
RES = Path(sys.argv[1] if len(sys.argv) > 1 else "temp/pagerank_gating_study/results")
S = P.load(RES)
HDR, ENTRY = P.HDR, P.ENTRY

def starters(s):
    host = s["host"]
    return sorted({host[i] for i in P.alarmed_pods(s)} | {host[c] for c, v, sv in s["edges"] if sv > P.TAU})

def fwd(s, start, hops, alpha=0.6, tau=2.0, mu=0.25, eps_rel=1e-3):
    """Forward-only agents, no waiting: an agent pushes when it starts. A message holds (pod, amount) pairs only."""
    n, e, host, z = s["n"], s["e"], s["host"], s["z"]
    out, pods = {}, {}
    for c, v, sv in s["edges"]:
        if sv > 1.0: out.setdefault(c, {})[v] = out.get(c, {}).get(v, 0.0) + sv
    for i in range(n): pods.setdefault(host[i], []).append(i)
    p, res = np.zeros(n), np.zeros(n); active, eps, box = set(), {}, {}
    def send(g, v, x): box.setdefault((g, host[v]), {}); box[(g, host[v])][v] = box[(g, host[v])].get(v, 0.0) + x
    def activate(g):
        active.add(g); inj = 0.0
        for u in pods[g]:
            res[u] += e[u]; inj += e[u]
            for v, sv in out.get(u, {}).items():
                if sv > tau:
                    b = mu * np.log(sv); res[u] += b; inj += b
                    if host[v] == g: res[v] += b; inj += b
                    else: send(g, v, b)
        eps[g] = eps_rel * inj if inj > 0 else None
    def work(g):
        if eps[g] is None: return
        while True:
            u = max(pods[g], key=lambda i: res[i])
            if res[u] <= eps[g]: return
            m, res[u] = res[u], 0.0; p[u] += m
            t = out.get(u, {}); tot = sum(t.values())
            for v, w in t.items():
                a = alpha * m * w / tot
                if host[v] == g: res[v] += a
                else: send(g, v, a)
    for g in start: activate(g)
    for g in start: work(g)
    msgs = nbytes = 0
    for h in range(1, hops + 1):
        cur = dict(box); box.clear(); got = set()
        for (g, t), items in cur.items():
            msgs += 1; nbytes += HDR + ENTRY * len(items); got.add(t)
            if t not in active:
                activate(t)
                if eps[t] is None: eps[t] = eps[g]
            for v, x in items.items(): res[v] += x
        for t in sorted(got): work(t)
        if h == hops: box.clear()
    y = p + res
    rep = [i for g in active for i in sorted(pods[g], key=lambda i: (-y[i], -z[i]))[:5]]
    order = sorted(rep, key=lambda i: (-y[i], -z[i]))
    return (order.index(s["root"]) + 1 if s["root"] in order else 99), msgs + len(active), nbytes + (HDR + 100) * len(active), len(active)

rows = []
for s in S:
    st = starters(s)
    if not st: continue
    r = dict(dataset=s["dataset"], fold=s["fold"], net=s["net"])
    for name, kw in {"F0 (0 hops)": dict(hops=0), "F1 (1 hop)": dict(hops=1), "F2 (2 hops)": dict(hops=2), "F3 (3 hops)": dict(hops=3), "F1 no gate": dict(hops=1, tau=1.0), "F2 no gate": dict(hops=2, tau=1.0),
                     "F1 alpha 0 (blame only)": dict(hops=1, alpha=0.0), "F1 alpha 0 no gate": dict(hops=1, alpha=0.0, tau=1.0), "F1 alpha .4": dict(hops=1, alpha=0.4), "F2 alpha .4": dict(hops=2, alpha=0.4)}.items():
        r[name], r[name + " msgs"], r[name + " bytes"], r[name + " act"] = fwd(s, st, **kw)
    rk, c, _ = P.simulate(s, st, max_rounds=2); r["D2 reference"], r["D2 reference msgs"], r["D2 reference bytes"], r["D2 reference act"] = rk, c["msgs"], c["bytes"], c["active"]
    rows.append(r)
d = pd.DataFrame(rows)
show = lambda x, c: f"{P.macro(x, c, P.avg5):.3f} / {P.macro(x, c, P.ac1):.3f}"
rep, f0 = d[d.fold != "fold0"], d[d.fold == "fold0"]
print("design | folds 1+2 | network | other | fold 0 | msgs | KB | active agents")
for k in [c for c in d.columns if c + " msgs" in d.columns]:
    print(f"{k:26s} | {show(rep, k)} | {show(rep[rep.net], k)} | {show(rep[~rep.net], k)} | {show(f0, k)} | {d[k + ' msgs'].mean():5.1f} | {d[k + ' bytes'].mean() / 1e3:5.2f} | {d[k + ' act'].mean():.1f}")
print("per dataset Avg@5, F1 vs D2 vs F1 alpha 0:")
print(rep.groupby("dataset").apply(lambda g: pd.Series({k: P.avg5(g[k]).mean() for k in ("F1 (1 hop)", "F2 (2 hops)", "D2 reference", "F1 alpha 0 (blame only)")})).round(3).to_string())
