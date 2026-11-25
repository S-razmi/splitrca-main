"""Distributed link-evidence RCA: one agent per host, no coordinator in the loop, an aggregator only merges the reports.
Same data as edge_evidence_study.py (Nov 9 runs, every test fault at the true fault time).

    python temp/edge_evidence_study/agent_protocol_study.py [results_dir]

Central reference (fixed link weight, no global sum):
    start[v] = e[v] + MU * sum of log(severity) over links with severity > TAU that touch v
    y = start + ALPHA * (share-weighted inflow over links with severity > 1, backward weight BETA * severity)
Agent protocol, simulated in exchange rounds (a stand-in for asynchronous messages):
    1. An agent starts on its own alarm (node alarm proxy, or an own outgoing link with severity > TAU) or when a message arrives.
    2. It adds e and the link evidence of its own links to its own pods, and reports each degraded link that crosses
       hosts to the callee's agent (severity, and the callee's share of the link evidence).
    3. One round later it pushes on its own pods; mass for a pod on another host is sent to that host's agent.
    4. It stops after MAX_ROUNDS exchange rounds (None: until every residual is below EPS_REL of its own start mass).
    5. It reports its five best pods; the aggregator sorts all reported pods by score.
Alarm proxy: the per-pod SPOT alarms are not saved, so the alarmed pods are taken as the n highest scores, with n and the
root's flag from alarms_per_fault.csv. The link alarm has no false-alarm accounting here.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

K = ["dataset", "fault_type", "run", "root_cause", "fold"]
NETWORK = {"delay", "loss", "network-bandwidth", "network-corrupt", "network-delay", "network-loss", "network-partition"}
ALPHA, BETA, TAU, MU, EPS_REL = 0.6, 0.3, 2.0, 0.25, 1e-3
HDR, ENTRY, LINK, REPORT = 64, 12, 20, 64 + 5 * 20  # bytes, as in GUARDIAN_STUDY.md


def load(res):
    graphs = pickle.load(open(res / "stage_a/graphs.pkl", "rb"))
    edges = pickle.load(open(res / "stage_d/edges.pkl", "rb"))
    alarms = pd.read_csv(res / "alarm_concentration/alarms_per_fault.csv", dtype={"run": str}).set_index(K)
    out = []
    for g in graphs:
        key = tuple(g[k] for k in K)
        ix = {n: i for i, n in enumerate(g["names"])}
        a = alarms.loc[key]
        out.append(dict(dataset=g["dataset"], ft=g["fault_type"], fold=g["fold"], net=g["fault_type"] in NETWORK, n=len(ix),
                        e=np.asarray(g["evidence"], float), z=np.asarray(g["z"], float), root=ix[g["root_cause"]],
                        host=[g["split_of"].get(n, "unknown") for n in g["names"]],
                        edges=[(ix[c], ix[v], float(w)) for c, v, w in edges[key] if c in ix and v in ix and c != v],
                        detected=bool(a.detected), n_alarmed=int(a.alarmed_services), root_alarmed=bool(a.root_alarmed)))
    return out


def rank_of(score, tie, root):
    order = np.lexsort((np.arange(len(score)), -tie, -score))
    return int(np.where(order == root)[0][0]) + 1


def central(s):
    n, w = s["n"], {}
    for c, v, sv in s["edges"]:
        if sv > 1.0:
            w[(c, v)] = w.get((c, v), 0.0) + sv
            w[(v, c)] = w.get((v, c), 0.0) + BETA * sv
    tot = np.zeros(n)
    for (c, v), x in w.items():
        tot[c] += x
    M = np.eye(n)
    for (c, v), x in w.items():
        M[v, c] -= ALPHA * x / tot[c]
    start = s["e"].copy()
    for c, v, sv in s["edges"]:
        if sv > TAU:
            start[c] += MU * np.log(sv)
            start[v] += MU * np.log(sv)
    return np.linalg.solve(M, start)


def alarmed_pods(s):
    if not s["detected"]:
        return set()
    n = max(s["n_alarmed"], 1)
    rest = [int(i) for i in np.argsort(-s["z"], kind="stable") if i != s["root"]]
    return set([s["root"]] + rest[:n - 1]) if s["root_alarmed"] else set(rest[:n])


def simulate(s, start, max_rounds=None, eps_rel=EPS_REL):
    """(rank of the root, cost counters, {agent: claims the cause}) for the agents in `start` alarming on their own."""
    n, e, host = s["n"], s["e"], s["host"]
    out_links, pods = {}, {}
    for c, v, sv in s["edges"]:
        if sv > 1.0:
            out_links.setdefault(c, {})[v] = out_links.get(c, {}).get(v, 0.0) + sv
    for i in range(n):
        pods.setdefault(host[i], []).append(i)
    p, res = np.zeros(n), np.zeros(n)
    known_in = {i: {} for i in range(n)}  # degraded links into a pod that its agent knows (own host, or reported)
    active, eps, outbox, fresh = set(), {}, {}, set()
    st = dict(pushes=0, edge_ops=0, msgs=0, bytes=0, rounds=0)
    heard = {g: set() for g in pods}

    def activate(g):
        active.add(g)
        fresh.add(g)
        inj = 0.0
        for u in pods[g]:
            res[u] += e[u]
            inj += e[u]
            for v, sv in out_links.get(u, {}).items():
                blame = MU * np.log(sv) if sv > TAU else 0.0
                res[u] += blame
                inj += blame
                if host[v] == g:
                    known_in[v][u] = sv
                    res[v] += blame
                    inj += blame
                else:
                    outbox.setdefault((g, host[v]), []).append(("link", (u, v), sv))
                    if blame > 0:
                        outbox[(g, host[v])].append(("blame", v, blame))
        eps[g] = eps_rel * inj if inj > 0 else None

    def work(g):
        if eps[g] is None:
            return
        while True:
            u = max(pods[g], key=lambda i: res[i])
            if res[u] <= eps[g]:
                return
            m, res[u] = res[u], 0.0
            p[u] += m
            targets = dict(out_links.get(u, {}))
            for c, sv in known_in[u].items():
                targets[c] = targets.get(c, 0.0) + BETA * sv
            total = sum(targets.values())
            st["pushes"] += 1
            st["edge_ops"] += len(targets)
            for t, w in targets.items():
                amount = ALPHA * m * w / total
                if host[t] == g:
                    res[t] += amount
                else:
                    outbox.setdefault((g, host[t]), []).append(("mass", t, amount))

    for g in start:
        activate(g)
    while True:
        wait = set(fresh)  # a new agent first exchanges its link reports, then pushes one round later
        fresh.clear()
        for g in sorted(active):
            if g not in wait:
                work(g)
        if (not outbox and not wait) or (max_rounds is not None and st["rounds"] >= max_rounds):
            break
        st["rounds"] += 1
        box = dict(outbox)
        outbox.clear()
        for (g, h), items in box.items():
            st["msgs"] += 1
            heard[h].add(g)
            st["bytes"] += HDR + 16 + ENTRY * len({v for k, v, x in items if k != "link"}) + LINK * sum(k == "link" for k, v, x in items)
            if h not in active:
                activate(h)
            if eps[h] is None:
                eps[h] = eps[g]
            for k, v, x in items:
                if k == "link":
                    known_in[v[1]][v[0]] = x
                else:
                    res[v] += x
        if st["rounds"] > 500:
            raise RuntimeError("the agents did not stop")
    y = p + res
    best = {g: max(y[i] for i in pods[g]) for g in active}
    reported = [i for g in active for i in sorted(pods[g], key=lambda i: (-y[i], -s["z"][i]))[:5]]
    order = sorted(reported, key=lambda i: (-y[i], -s["z"][i]))
    st.update(active=len(active), msgs=st["msgs"] + len(active), bytes=st["bytes"] + REPORT * len(active))
    claims = {g: all(best[g] >= best[h] for h in heard[g] if h in best) for g in active}
    return (order.index(s["root"]) + 1 if s["root"] in order else 99), st, claims


def avg5(x):
    return np.mean([(np.asarray(x) <= k) for k in range(1, 6)], axis=0)


def ac1(x):
    return (np.asarray(x) <= 1).astype(float)


def macro(d, c, f):
    return float(np.mean([f(g[c]).mean() for _, g in d.groupby("dataset")]))


def main():
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("temp/pagerank_gating_study/results")
    caps = {"1 round": 1, "2 rounds": 2, "3 rounds": 3, "5 rounds": 5, "until quiet": None}
    rows = []
    for s in load(res):
        host = s["host"]
        agents = sorted(set(host))
        root_agent = host[s["root"]]
        r = dict(dataset=s["dataset"], fold=s["fold"], net=s["net"], detected=s["detected"], agents=len(agents),
                 local=rank_of(s["z"], s["z"], s["root"]), central=rank_of(central(s), s["z"], s["root"]),
                 central_kb=(HDR * len(agents) + ENTRY * s["n"] + LINK * len(s["edges"])) / 1e3,
                 central_ops=28 * (s["n"] + 2 * sum(sv > 1 for _, _, sv in s["edges"])))
        r["all agents"] = simulate(s, agents)[0]
        start = sorted({host[i] for i in alarmed_pods(s)} | {host[c] for c, v, sv in s["edges"] if sv > TAU})
        r["answered"] = bool(start)
        for name, cap in caps.items():
            if not start:
                r[name] = 99
                continue
            rank, st, claims = simulate(s, start, max_rounds=cap)
            r[name] = rank
            r.update({f"{name} {k}": v for k, v in st.items()})
            r[f"{name} one right claim"] = sum(claims.values()) == 1 and claims.get(root_agent, False)
            r[f"{name} claims right"] = np.mean([v == (g == root_agent) for g, v in claims.items()])
        if len(start) > 1:
            if root_agent in start:
                r["first: cause's agent"] = simulate(s, [root_agent], max_rounds=2)[0]
            others = [g for g in start if g != root_agent]
            if others:
                r["first: other agent"] = simulate(s, [max(others, key=lambda g: max(s["z"][i] for i in range(s["n"]) if host[i] == g))], max_rounds=2)[0]
        rows.append(r)
    df = pd.DataFrame(rows)
    ans = df[df.answered]
    sel, rep = ans[ans.fold == "fold0"], ans[ans.fold != "fold0"]
    chosen = max(caps, key=lambda c: macro(sel, c, avg5))
    pd.set_option("display.width", 220)
    print(f"{len(df)} faults, answered {df.answered.mean():.3f}; round cap chosen on fold 0: {chosen}")
    print(f"all agents start, until quiet: same top-5 hit as central in {((df['all agents'] <= 5) == (df.central <= 5)).mean():.3f} of faults")
    show = lambda d, c: f"{macro(d, c, avg5):.3f} / {macro(d, c, ac1):.3f}"
    print("\nAvg@5 / AC@1, macro over datasets")
    for c in ["local", "central"] + list(caps):
        print(f"  {c:12s} answered faults, folds 1+2: {show(rep, c)} | all faults, folds 1+2 (no answer = miss): {show(df[df.fold != 'fold0'], c)} | stored-detected faults: {show(df[df.detected], c)}")
    print("\ncost per answered fault (messages and bytes include the final reports)")
    cost = pd.DataFrame({c: {"rounds": ans[f"{c} rounds"].mean(), "pushes": ans[f"{c} pushes"].mean(), "edge ops": ans[f"{c} edge_ops"].mean(),
                             "messages": ans[f"{c} msgs"].mean(), "KB": ans[f"{c} bytes"].mean() / 1e3, "active agents": ans[f"{c} active"].mean()} for c in caps}).T
    print(cost.round(2).to_string())
    print(f"  central with score and link summaries: {ans.agents.mean():.1f} messages, {ans.central_kb.mean():.2f} KB, at most {ans.central_ops.mean():.0f} operations")
    print(f"\nper dataset, {chosen}")
    print(ans.groupby("dataset").apply(lambda g: pd.Series({"agents": g.agents.mean(), "active": g[f"{chosen} active"].mean(), "pushes": g[f"{chosen} pushes"].mean(),
          "messages": g[f"{chosen} msgs"].mean(), "KB": g[f"{chosen} bytes"].mean() / 1e3, "central KB": g.central_kb.mean(),
          "Avg@5": avg5(g[chosen]).mean(), "AC@1": ac1(g[chosen]).mean(), "central Avg@5": avg5(g.central).mean(), "central AC@1": ac1(g.central).mean()})).round(2).to_string())
    print(f"\nclaim 'the cause is on my host' ({chosen}): right per agent {ans[f'{chosen} claims right'].mean():.3f}; exactly one agent claims it and it is the right one in {ans[f'{chosen} one right claim'].mean():.3f} of faults")
    for c in ("first: cause's agent", "first: other agent"):
        x = ans.dropna(subset=[c])
        print(f"{c} (n={len(x)}): first answer {show(x, c)}, final {show(x, chosen)}")


if __name__ == "__main__":
    main()
