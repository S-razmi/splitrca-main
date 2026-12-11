"""Studies on recorded faults, rebuilt from the saved forecaster output of one fold (as agent_stress_test.py real).

scoped  The scoped protocol of the method (model/agent_protocol.py simulate_scoped) for each scope setting: rank of
        the faulty pod in the merged ranking of the active scopes, costs, and the answer of each scope (study 'answer').
scopes  A simulator without times of one RCL agent per scope (a set of hosts). Hosts send a summary (pod evidence,
        slowed links) to the RCL agent of their scope, which runs the push and exchanges score messages with the other
        scopes. Three rules for who sends: 'all' = every host of a scope with an alarm (the scoped protocol); 'demand'
        = the hosts with an alarm, and a host whose pod gets an amount; 'none' = the hosts with an alarm only.
alpha   Method v5 (one agent per host, no send limit) with other values of agent_alpha.

All use the true fault time as window onset and the natural alarms (pod alarm or host monitor) inside the window.

    python scripts/scope_study.py run --method_config configs/rcabench.yaml --dataset RCABENCH --saved_run <fold dir> \\
        --data_dir processed_data/RCABENCH/RCABENCH --scopes host pairs one --out <folder> --workers 8
    python scripts/scope_study.py table --out <folder>
"""

import argparse
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.agent_protocol import HEADER, LINK_ENTRY, MASS_ENTRY, agent_rca, link_slowdowns, scope_map  # noqa: E402
from scripts import stress_real as real  # noqa: E402
from scripts.agent_stress_test import method_settings  # noqa: E402

ALPHAS = [0.2, 0.4, 0.6, 0.8, 0.9]
SENDERS = ["all", "demand", "none"]
WAKE_BYTES = HEADER + 8  # a request for a summary, as a wake message of the harness
G = {}


def scope_of(setting, hosts, edge_hosts):
    """{host: scope} of one run. host: every host its own scope; one: one scope; pairs: the sorted hosts of the run two
    by two; site: 'edge' for the hosts in edge_hosts and for a pod without recorded host whose name contains 'edge',
    else 'cloud'; a .yaml file: {scope: [host name patterns]} as agent_scopes of the method (scope_map)."""
    if setting.endswith(".yaml"):
        return scope_map(yaml.safe_load(Path(setting).read_text()), hosts)
    if setting == "host":
        return {h: h for h in hosts}
    if setting == "one":
        return {h: "all" for h in hosts}
    if setting == "pairs":
        return {h: f"scope{i // 2}" for i, h in enumerate(sorted(hosts))}
    if setting == "site":
        if not edge_hosts:
            raise ValueError("scopes 'site' needs --edge_hosts")
        edge = lambda h: h in edge_hosts or (h.startswith("unknown:") and "edge" in h)
        return {h: "edge" if edge(h) else "cloud" for h in hosts}
    raise ValueError(f"scope setting {setting!r} is not known (host, one, pairs, site or a .yaml file)")


def simulate_scopes(host, scope, zbar, links, starters, alpha, eps_rel, senders, list_len):
    """Scores and cost with one RCL agent per scope. host [n]: host of each pod; scope {host: scope}; links: slowed
    links (caller, callee, weight > 1); starters: hosts with an own alarm. Returns (ranking of pods, cost dict)."""
    n = len(host)
    sc = [scope[h] for h in host]
    pods_of, hosts_of, out = {}, {}, {}
    for i, h in enumerate(host):
        pods_of.setdefault(h, []).append(i)
        hosts_of.setdefault(scope[h], set()).add(h)
    for c, v, w in links:
        out.setdefault(c, {})[v] = w
    pending, settled = np.zeros(n), np.zeros(n)
    awake, to_join, outbox = set(), set(), {}
    injected, eps, active = {}, {}, set()
    cost = dict(summaries=0, summary_bytes=0, requests=0, scope_messages=0, scope_entries=0, pushes=0)

    def give(s, v, x):
        """Scope s has the amount x for pod v."""
        if sc[v] != s:
            box = outbox.setdefault((s, sc[v]), {})
            box[v] = box.get(v, 0.0) + x
            return
        pending[v] += x
        if host[v] not in awake and senders == "demand":
            to_join.add(host[v])

    def join(h):
        """Host h sends its summary; its start scores go into the push of its scope."""
        s = scope[h]
        awake.add(h)
        active.add(s)
        n_links = sum(len(out.get(u, {})) for u in pods_of[h])
        cost["summaries"] += 1
        cost["summary_bytes"] += HEADER + MASS_ENTRY * len(pods_of[h]) + LINK_ENTRY * n_links
        cost["requests"] += h not in starters
        for u in pods_of[h]:
            start = max(zbar[u], 0.0) + sum(math.log(w) for w in out.get(u, {}).values())
            pending[u] += start
            injected[s] = injected.get(s, 0.0) + start
            for v, w in out.get(u, {}).items():  # blame to the callee as well
                injected[s] += math.log(w)
                give(s, v, math.log(w))

    def push(s):
        # a pod of a host that is asked for its summary waits for it; 'none': no summary comes, the pod keeps the amount
        mine = [i for i in range(n) if sc[i] == s and (host[i] in awake or senders == "none")]
        if not mine:
            return
        stop = eps_rel * injected[s] if injected.get(s, 0.0) > 0 else eps.get(s, 0.0)
        while True:
            u = max(mine, key=lambda i: pending[i])
            if pending[u] <= stop:
                return
            m, pending[u] = pending[u], 0.0
            settled[u] += m
            cost["pushes"] += 1
            targets = out[u] if host[u] in awake and u in out else {}  # links of a sleeping host are not known
            total = sum(targets.values())
            for v, w in targets.items():
                give(s, v, alpha * m * w / total)

    for h in starters:
        to_join |= hosts_of[scope[h]] if senders == "all" else {h}
    sent = True
    while sent:  # one round: summaries and pushes, then the messages between scopes
        while True:  # summaries arrive, the scopes push; a push can ask further hosts of the scope ('demand')
            for h in sorted(to_join - awake):
                join(h)
            to_join.clear()
            for s in sorted(active):
                push(s)
            if not to_join:
                break
        sent, outbox = outbox, {}
        for (s, t), box in sorted(sent.items()):
            cost["scope_messages"] += 1
            cost["scope_entries"] += len(box)
            if t not in eps:
                eps[t] = eps_rel * injected[s] if injected.get(s, 0.0) > 0 else eps[s]
            if t not in active and senders == "all":
                to_join |= hosts_of[t]
            active.add(t)
            for v, x in box.items():
                give(t, v, x)

    y = settled + pending
    listed = []
    for s in sorted(active):  # each scope reports its list_len best pods; the lists are merged
        cand = [i for i in range(n) if sc[i] == s and (host[i] in awake or y[i] > 0)]
        listed += sorted(cand, key=lambda i: (-y[i], -zbar[i], i))[:list_len]
    ranking = sorted(listed, key=lambda i: (-y[i], -zbar[i], i))
    cost.update(hosts=len(awake), scopes=len(active), n_scopes=len(hosts_of))
    cost["bytes"] = (cost["summary_bytes"] + WAKE_BYTES * cost["requests"]
                     + HEADER * cost["scope_messages"] + MASS_ENTRY * cost["scope_entries"])
    return ranking, cost


def job(key):
    """All rows of one recorded fault."""
    dcfg, st, a = G["dcfg"], G["st"], G["a"]
    r = real.load_run(G["test"], *key, a.data_dir, dcfg)
    names, root, onset, sec, L = r["names"], r["root"], r["onset"], r["sec"], st["L"]
    base = dict(dataset=a.dataset, trial=int(key[1]), root=root)
    if root not in names:
        return [dict(base, study="flag", outcome="root not a candidate")]
    if r["copies"]:  # a service with pods on several hosts at once: left out and reported, as in the saved tables
        return [dict(base, study="flag", outcome="copies on several hosts")]
    hostd = r["recorded"]
    host = [hostd[n] for n in names]
    pod_alarm = real.pod_alarms(r, G["pod_fits"], dcfg)
    host_alarm = {}  # host monitor: any of its signals
    for by_agent in real.host_alarms(r, hostd, G["fits"]["host"], dcfg).values():
        for h, x in by_agent.items():
            host_alarm[h] = host_alarm.get(h, False) | x
    rows, top = [], {}

    # alpha: the protocol of the method, one agent per host
    for alpha in ALPHAS:
        out = agent_rca(names, host, r["z"], pod_alarm, host_alarm, onset, L=L, lead=st["lead"], warmup=st["warmup"],
                        table=r["table"], sec=sec, mode="oracle", alpha=alpha, eps_rel=st["eps_rel"], hops=st["hops"],
                        d=st["d"], list_len=st["list_len"], protocol="threshold", theta=0.0, theta_default=None,
                        earliest=st["earliest"], wake=None, errors=True, blame="log", shares="weight", all_links=False,
                        drop=None, link_z=None)
        row = dict(base, study="alpha", value=alpha, rank=np.nan)
        if out is not None:
            c = out["cost"]
            top[alpha] = out["ranking"][0]
            row.update(rank=out["ranking"].index(root) + 1 if root in out["ranking"] else np.nan,
                       hosts=out["active"], messages=c["agent_messages"], entries=c["agent_entries"],
                       bytes=HEADER * c["agent_messages"] + MASS_ENTRY * c["agent_entries"], pushes=c["pushes"],
                       reports=c["report_messages"], time=out["time_to_answer"])
        rows.append(row)

    # scopes: one RCL agent per scope
    own = {}
    for i, h in enumerate(host):
        own.setdefault(h, []).append(i)
    after = slice(onset, onset + L)
    starters = {h for h, cols in own.items()
                if pod_alarm[after][:, cols].any() or np.any(host_alarm.get(h, np.zeros(1, bool))[after])}
    zbar = r["z"][after].mean(axis=0)
    idx = {n: i for i, n in enumerate(names)}
    slow = link_slowdowns(r["table"], sec(onset), sec(onset + L) - sec(onset), True, None)
    links = [(idx[c], idx[v], s) for (c, v), s in slow.items() if s > 1.0]
    reach = {root}  # pods with a call path to the faulty pod (links with calls in both windows, slowed or not)
    while True:
        more = {c for c, v in slow if v in reach} - reach
        if not more:
            break
        reach |= more
    for setting in a.scopes:
        scope = scope_of(setting, set(host), a.edge_hosts)
        # scoped: the protocol of the method, and the answer of each scope
        out = agent_rca(names, host, r["z"], pod_alarm, host_alarm, onset, L=L, lead=st["lead"], warmup=st["warmup"],
                        table=r["table"], sec=sec, mode="oracle", alpha=st["alpha"], eps_rel=st["eps_rel"],
                        hops=st["hops"], d=st["d"], list_len=st["list_len"], protocol="scoped", theta=0.0,
                        earliest=True, errors=True, scope=scope)
        row = dict(base, study="scoped", value=setting, rank=np.nan)
        if out is not None:
            top[setting] = out["ranking"][0]
            row.update(out["cost"], rank=out["ranking"].index(root) + 1 if root in out["ranking"] else np.nan,
                       hosts=out["hosts"], scopes=out["active"], n_scopes=len(set(scope.values())),
                       time=out["time_to_answer"], from_alarm=out["t_last"] - out["t_alarm"])
        for s in sorted(set(scope.values())):  # the answer of every scope; 'silent': the scope never started
            inside = [n for n in names if scope[hostd[n]] == s]
            kind, pod = out["reports"][s]["verdict"] if out is not None and s in out["reports"] else ("silent", None)
            if root in inside:
                truth, ok = "fault inside", kind == "own" and pod == root
            elif any(c in inside and v not in inside and v in reach for c, v in slow):
                truth, ok = "fault behind a dependency", kind == "behind" and pod in reach
            else:
                truth, ok = "no call path to the fault", kind in ("nothing", "silent")
            rows.append(dict(base, study="answer", value=f"{setting}/{truth}", ok=float(ok),
                             **{k: float(kind == k) for k in ("own", "behind", "nothing", "silent")}))
        rows.append(row)
        for senders in SENDERS:
            row = dict(base, study="scopes", value=f"{setting}/{senders}", rank=np.nan)
            if starters:
                ranking, cost = simulate_scopes(host, scope, zbar, links, starters, st["alpha"], st["eps_rel"], senders,
                                                st["list_len"])
                i = names.index(root)
                # the first place of 'all' is compared with the scoped protocol, of the others with Method v5
                row.update(cost, rank=ranking.index(i) + 1 if i in ranking else np.nan,
                           same_top=float(names[ranking[0]] == top[setting if senders == "all" else st["alpha"]]))
            rows.append(row)
    return rows


def run(a):
    dcfg = yaml.safe_load(Path(a.method_config).read_text())
    saved = Path(a.saved_run)
    val, test = saved / f"node_loss_map_{a.dataset}_val.h5", saved / f"node_loss_map_{a.dataset}_test.h5"
    index = real.run_index(val)
    calib = [real.load_run(val, *index[i], a.data_dir, dcfg)
             for i in real.calibration_indices(len(index), float(dcfg["ad_calib_fraction"]), dcfg["seed"])]
    G.update(dcfg=dcfg, st=method_settings(a.method_config, 0.0), a=a, test=test,
             pod_fits=real.fit_pod_limits(calib, dcfg), fits=real.fit_agent_limits(calib, None, dcfg))
    index = real.run_index(test)
    jobs = [index[i] for i in sorted(index)][:a.trials]
    if a.workers > 1:
        with Pool(a.workers) as pool:
            parts = pool.map(job, jobs, chunksize=1)
    else:
        parts = [job(j) for j in jobs]
    df = pd.DataFrame([x for part in parts for x in part])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / f"{a.dataset}_{saved.name}.csv"
    df.to_csv(path, index=False)
    print(f"{len(jobs)} faults, {len(df)} rows written to {path}")


def table(a):
    df = pd.concat([pd.read_csv(p) for p in sorted(Path(a.out).glob("*.csv"))], ignore_index=True)
    df["group"] = np.where(df["dataset"].str.startswith("MICROCERL"), "MicroCERL", df["dataset"])
    flagged = df[df["study"] == "flag"]
    if len(flagged):
        print(f"faults left out: {flagged.groupby(['group', 'outcome']).size().to_dict()}")
    g = df[df["study"] == "answer"].groupby(["group", "value"], sort=False)
    t = g[["ok", "own", "behind", "nothing", "silent"]].mean().assign(pairs=g.size())  # shares of the (fault, scope) pairs
    print(f"\n== answer (scope setting / where the fault is for the scope) ==\n{t.round(3).to_string()}")
    for study, cols in (("alpha", ["hosts", "messages", "entries", "bytes", "pushes", "reports", "time"]),
                        ("scoped", ["n_scopes", "scopes", "hosts", "alarm_messages", "requests", "summaries",
                                    "scope_messages", "ask_messages", "first_answers", "answer_messages", "late_onsets",
                                    "bytes", "pushes", "time", "from_alarm"]),
                        ("scopes", ["n_scopes", "scopes", "hosts", "summaries", "requests", "scope_messages", "bytes",
                                    "summary_bytes", "same_top"])):
        d = df[df["study"] == study]
        g = d.groupby(["group", "value"], sort=False)
        t = pd.DataFrame({"faults": g.size(), "first": g["rank"].apply(lambda x: (x == 1).mean() * 100),
                          "top5": g["rank"].apply(lambda x: (x <= 5).mean() * 100)})
        t = t.join(g[cols].mean())  # means over the faults with an answer
        print(f"\n== {study} ==\n{t.round(2).to_string()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "table"])
    ap.add_argument("--method_config")
    ap.add_argument("--dataset")
    ap.add_argument("--saved_run")
    ap.add_argument("--data_dir")
    ap.add_argument("--scopes", nargs="+", help="scope settings: host, one, pairs, site, or a scope file (.yaml)")
    ap.add_argument("--edge_hosts", nargs="*", default=[], help="site: the recorded hosts of the edge site")
    ap.add_argument("--trials", type=int, default=None, help="the first faults only")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.part == "table":
        return table(a)
    if None in (a.method_config, a.dataset, a.saved_run, a.data_dir, a.scopes):
        raise ValueError("run needs --method_config, --dataset, --saved_run, --data_dir and --scopes")
    run(a)


if __name__ == "__main__":
    main()
