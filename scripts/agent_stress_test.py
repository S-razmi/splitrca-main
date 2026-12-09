"""Stress test of the agent method (the protocol of the dataset config, Method v5 by default): more pods, more agents, related pods on several agents, missed alarms.

synthetic   Part A: generated faults (scripts/stress_synth.py), the sweeps of configs/agent_stress.yaml.
real        Part B: recorded faults of one dataset (scripts/stress_real.py), rebuilt from the saved forecaster output of
            one fold, under the placements, forced failures and send limits of the `real` block of the config.
summarize   the tables of a saved per_trial.csv.

    python scripts/agent_stress_test.py synthetic --method_config configs/rcabench.yaml --sweep S3 --workers 8
    python scripts/agent_stress_test.py synthetic --method_config configs/rcabench.yaml --pods 50 --agents 5 --trials 5
    python scripts/agent_stress_test.py real --method_config configs/rcabench.yaml --dataset RCABENCH --workers 8 \\
        --saved_run outputs/RCABENCH/agents/<run>/<fold dir> --data_dir processed_data/RCABENCH/RCABENCH
    python scripts/agent_stress_test.py summarize --per_trial outputs/agent_stress/<run>/per_trial.csv
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.agent_protocol import HEADER, MASS_ENTRY, agent_rca, link_slowdowns, merged_order, pair_weights  # noqa: E402
from scripts.agent_protocol_study import ac1, avg5  # noqa: E402
from scripts import stress_real as real  # noqa: E402
from scripts.stress_synth import evidence, link_table, make_world, place, slowdowns  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

CONFIG = Path("configs/agent_stress.yaml")
OUT = Path("outputs/agent_stress")
ALL_HOPS = 50  # more hops than any chain is long
GROWTH = ["apps", "one_app"]
ROWS = ["method, oracle", "method, triggered", "2 hops", "all hops", "central, active", "central, all"]
OUTCOMES = ["no answer", "agent never active", "not listed", "rank above 5", "rank 2 to 5", "rank 1"]
KEYS = ["sweep", "pods", "agents", "growth", "vary", "value", "failure", "placement"]  # one cell of a sweep


def method_settings(path, theta):
    """Method settings of a dataset config, as model/client.py _agent_rca passes them to agent_rca. theta: the send
    limit of every agent, from the stress config (the dataset config's limit is fitted on calibration runs)."""
    cfg = yaml.safe_load(Path(path).read_text())
    step = freq_to_seconds(cfg["input_freq"])
    return dict(
        L=int(cfg["rca_window"]), lead=int(math.ceil(float(cfg["rca_pre_trigger_sec"]) / step)),
        warmup=int(cfg["warmup_steps"]), alpha=float(cfg["agent_alpha"]), eps_rel=float(cfg["agent_eps_rel"]),
        hops=int(cfg["agent_hops"]), d=float(cfg["agent_msg_delay"]), list_len=int(cfg["agent_list_len"]), step=step,
        protocol=cfg["agent_protocol"], theta=float(theta), theta_default=None,
        earliest=bool(cfg["agent_earliest_timestamp"]), wake=None, errors=False, blame="log", shares="weight", all_links=False, drop=None,
        link_z=None,
    )


# --- One fault: the method and its comparison rows --------------------------------------------------------------------


def central_scores(e, rows, alpha, blame="log", shares="weight", all_links=False, link_ev=None):
    """Exact scores of the forward push without agent boundaries: y = start + alpha * P^T y, with the blame ln(slowdown)
    of every slowed link added to both its ends. rows: (caller, callee, slowdown). blame, shares: the study options of
    simulate_threshold; blame 'forecast': the blame of a link is link_ev [n] of its caller in place of ln(slowdown)."""
    w = pair_weights(rows, all_links)
    if shares == "equal":
        w = {c: {v: 1.0 for v in out} for c, out in w.items()}
    start = np.array(e, dtype=float)
    for c, out in pair_weights(rows, all_links).items():
        for v, s in out.items():
            if blame == "forecast":
                b = link_ev[c] if s > 1.0 else 0.0
            else:
                b = {"log": math.log(s), "one": 1.0, "none": 0.0}[blame] if s > 1.0 else 0.0
            start[c] += b
            start[v] += b
    pods = sorted(set(w) | {v for out in w.values() for v in out})  # only pods on a slowed link pass or get score
    pos = {p: i for i, p in enumerate(pods)}
    m = np.eye(len(pods))
    for c, out in w.items():
        total = sum(out.values())
        for v, s in out.items():
            m[pos[v], pos[c]] -= alpha * s / total
    y = start.copy()
    if pods:
        y[pods] = np.linalg.solve(m, start[pods])
    return y


def outcome_of(rank):
    return "not listed" if rank is None else ("rank 1" if rank == 1 else "rank 2 to 5" if rank <= 5 else "rank above 5")


def run_trial(names, host, z, pod_alarm, link_alarm, table, sec, onset, root, st, onehop_rows=True):
    """The six rows of one fault (ROWS; without '2 hops' and 'all hops' when onehop_rows is False). Inputs as agent_rca;
    host: [n] agent of each pod; root: the faulty pod's name. Returns (one dict per row, {row: agent_rca output})."""
    n, L, r = len(names), st["L"], names.index(root)
    kw = dict(L=L, lead=st["lead"], warmup=st["warmup"], table=table, sec=sec, alpha=st["alpha"], eps_rel=st["eps_rel"],
              d=st["d"], list_len=st["list_len"], errors=st["errors"], drop=st["drop"])
    rows, outs = [], {}
    method = dict(hops=st["hops"], protocol=st["protocol"], theta=st["theta"], theta_default=st["theta_default"],
                  earliest=st["earliest"], wake=st["wake"], blame=st["blame"], shares=st["shares"],
                  all_links=st["all_links"], link_z=st["link_z"])  # as configured
    runs = [("method, oracle", "oracle", method), ("method, triggered", "triggered", method)]
    if onehop_rows:
        runs += [("2 hops", "oracle", dict(hops=2, protocol="onehop")),
                 ("all hops", "oracle", dict(hops=ALL_HOPS, protocol="onehop"))]
    for name, mode, how in runs:
        t0 = time.perf_counter()
        out = agent_rca(names, host, z, pod_alarm, link_alarm, onset, mode=mode, **how, **kw)
        row = dict(row=name, wall_ms=1000 * (time.perf_counter() - t0))
        outs[name] = out
        if out is None:  # no agent started
            rows.append(dict(row, rank=np.nan, outcome="no answer", root_agent="silent"))
            continue
        rank = out["ranking"].index(root) + 1 if root in out["ranking"] else None
        g, c = host[r], out["cost"]
        state = "silent" if g not in out["starter_of"] else ("own alarm" if out["starter_of"][g] else "woken")
        rows.append(dict(
            row, rank=rank, outcome="agent never active" if state == "silent" else outcome_of(rank), root_agent=state,
            root_score=out["scores"][r], top_score=out["scores"].max(), starters=out["starters"], active=out["active"],
            agent_messages=c["agent_messages"], agent_entries=c["agent_entries"], report_messages=c["report_messages"],
            wake_messages=c.get("wake_messages", 0),  # the one-hop rule has no such messages
            bytes=HEADER * c["agent_messages"] + MASS_ENTRY * c["agent_entries"]
            + (HEADER + 12 * st["list_len"] + 4) * c["report_messages"] + (HEADER + 8) * c.get("wake_messages", 0),
            pushes=c["pushes"], restarts=c["restarts"], time_to_answer=out["time_to_answer"],
        ))

    # central rows, on the oracle window: one computation over all pods at once
    zbar = z[onset:onset + L].mean(axis=0)
    idx = {name: i for i, name in enumerate(names)}
    slow = link_slowdowns(table, sec(onset), sec(onset + L) - sec(onset), st["errors"], st["drop"])
    link_rows = [(idx[c], idx[v], s) for (c, v), s in slow.items()]
    into_root = [s for c, v, s in link_rows if v == r]
    oracle = outs["method, oracle"]
    active = set(oracle["starter_of"]) if oracle is not None else set()  # agents that started or were woken
    for name, agents in (("central, active", active), ("central, all", set(host))):
        mine = [i for i in range(n) if host[i] in agents]
        e, link_ev = np.zeros(n), np.zeros(n)
        e[mine] = np.maximum(zbar[mine], 0.0)
        if st["blame"] == "forecast":  # link evidence of the pods, as the agents compute it
            link_ev[mine] = np.maximum(st["link_z"][onset:onset + L].mean(axis=0)[mine], 0.0)
        own = [x for x in link_rows if host[x[0]] in agents]
        y = central_scores(e, own, st["alpha"], st["blame"], st["shares"], st["all_links"], link_ev)
        order = merged_order(y, zbar, set(mine) | {v for _, v, s in own if s > 1.0 or st["all_links"]})
        rank = order.index(r) + 1 if r in order else None
        rows.append(dict(row=name, rank=rank, outcome="no answer" if not agents else outcome_of(rank),
                         root_score=y[r], top_score=y.max()))
    for row in rows:
        row["rank"] = np.nan if row["rank"] is None else row["rank"]
        row["root_in_slowdown"] = max(into_root) if into_root else np.nan  # largest slowdown of a link into the faulty pod
        row["central_root_score"] = rows[-1]["root_score"]
    return rows, outs


# --- Part A: synthetic ------------------------------------------------------------------------------------------------


def placement_names(m):
    return ["same"] + [f"blocks{k}" for k in range(2, m)] + [f"alt{k}" for k in range(2, m)] + ["each"]


def parse_placement(name, m):
    """(kind, agents holding the chain) of a placement name for a chain of m pods."""
    if name == "same":
        return "blocks", 1
    if name == "each":
        return "blocks", m
    kind = "blocks" if name.startswith("blocks") else "alt" if name.startswith("alt") else None
    if kind is None or not 2 <= int(name[len(kind):]) < m:
        raise ValueError(f"placement {name!r} is not valid for a chain of {m} pods (see configs/agent_stress.yaml)")
    return kind, int(name[len(kind):])


FAILURES = (["anchor", "F0", "F1a", "F1b"] + [f"F2{x}_{y}" for x in "abcd" for y in ("root", "mid")]
            + ["F3", "F4", "F5", "F6", "F7_root", "F7_mid"])


def failure(code, m, alarms):
    """What a failure code forces. Chain positions: 0 is the entry pod, m - 1 the faulty pod; link i is chain[i] ->
    chain[i + 1]. p: probabilities replacing those of the config; silence: positions whose agents raise no alarm at all;
    no_link_alarm: positions whose agents raise no link alarm; flat / no_calls: a link without slowdown / without calls
    during the fault (it raises no link alarm either); no_root: the faulty pod has no evidence and no pod alarm;
    ordered: alarms in chain order, entry pod first."""
    f = dict(p={}, silence=[], no_link_alarm=[], flat=None, no_calls=None, no_root=False, ordered=False)
    if code == "anchor":
        return f
    if code not in FAILURES:
        raise ValueError(f"unknown failure code {code!r}; known: {FAILURES}")
    f["p"] = dict(p_detect_root=1.0, p_detect_caller=1.0, p_detect_link=1.0, p_detect_link_up=1.0)
    if code.startswith("F2"):
        link = m - 2 if code.endswith("_root") else (m - 2) // 2
        key = {"a": "no_link_alarm", "b": "silence", "c": "flat", "d": "no_calls"}[code[2]]
        f[key] = [link] if code[2] in "ab" else link
    elif code == "F1a":
        f["silence"] = [m - 1]
    elif code == "F1b":
        f["silence"] = [m - 1, m - 2]
    elif code == "F3":
        f["silence"], f["no_link_alarm"] = [m - 1], [m - 2]
    elif code == "F4":
        f["no_root"] = True
    elif code == "F5":
        f["ordered"] = True
    elif code == "F6":
        f["p"].update(alarms["F6"])
    elif code.startswith("F7"):  # the faulty pod's agent is silent and one link has no slowdown
        f["silence"], f["flat"] = [m - 1], m - 2 if code.endswith("_root") else (m - 2) // 2
    return f


def make_alarms(world, host, agent_draws, f, alarms, warmup):
    """(pod_alarm [T, n], link_alarm {agent: [T]}) by rule. A related pod alarms from the fault plus its delay to the
    end with its detection probability; so does the agent of a chain link's caller, as a link alarm. An unrelated pod
    and an agent have one false alarm of false_alarm_len steps, after the warm-up, with the false-alarm probabilities.
    Then the removals of the failure code."""
    p = dict(alarms, **f["p"])
    T, onset, chain, n = world["T"], world["onset"], world["chain"], world["n"]
    m, span = len(chain), int(p["false_alarm_len"])
    delay = lambda draw, i: i * int(p["order_gap"]) if f["ordered"] else int(draw) % (int(p["alarm_delay_max"]) + 1)
    false_at = lambda u: int(warmup + u * (T - span - warmup))  # start step of a false alarm

    pod_alarm = np.zeros((T, n), dtype=bool)
    unrelated = np.ones(n, dtype=bool)
    unrelated[chain] = False
    for pod in np.nonzero(unrelated & (world["u_pod"] < p["p_false_pod"]))[0]:
        s = false_at(world["false_start"][pod])
        pod_alarm[s:s + span, pod] = True
    for i, pod in enumerate(chain):
        prob = p["p_detect_root"] if i == m - 1 else p["p_detect_caller"]
        if world["u_pod"][pod] < prob and not (f["no_root"] and i == m - 1):
            pod_alarm[onset + delay(world["delay_pod"][pod], i):, pod] = True

    link_alarm = {}
    u_false, start_false = agent_draws
    for g in np.nonzero(u_false < p["p_false_link"])[0]:
        s = false_at(start_false[g])
        link_alarm.setdefault(int(g), np.zeros(T, dtype=bool))[s:s + span] = True
    for i in range(m - 1):
        prob = p["p_detect_link"] if i == m - 2 else p["p_detect_link_up"]
        if world["u_link"][i] < prob and i not in (f["flat"], f["no_calls"]):
            g = int(host[chain[i]])
            link_alarm.setdefault(g, np.zeros(T, dtype=bool))[onset + delay(world["delay_link"][i], i):] = True

    for i in f["silence"]:
        pod_alarm[:, host == host[chain[i]]] = False
    for i in f["silence"] + f["no_link_alarm"]:
        link_alarm.pop(int(host[chain[i]]), None)
    return pod_alarm, link_alarm


def window_starts(pod_alarm, link_alarm, onset, lead, warmup):
    """Every window start an agent can take in this fault: the fault step (oracle), and `lead` steps before each step
    at or after the fault at which a pod or link alarm is on for the first time or switches on (triggered). An agent's
    first alarm after the fault is always one of these steps."""
    signals = np.column_stack([pod_alarm] + [x[:, None] for x in link_alarm.values()])
    begins = signals[onset:].copy()
    begins[1:] &= ~signals[onset:-1]
    steps = onset + np.nonzero(begins.any(axis=1))[0]
    return np.unique(np.concatenate([[onset], np.maximum(warmup, steps - lead)]))


def synthetic_job(job):
    """Every placement and failure code of one world (one size, growth, varied value and trial). The world, and so the
    fault, is the same for every agent count, placement and failure code. Returns the per-trial rows."""
    st, w, alarms = job["st"], job["world"], job["alarms"]
    L, m = st["L"], int(w["chain_len"])
    seed = [job["seed"], job["pods"], GROWTH.index(job["growth"]), job["trial"]]
    world = make_world(job["pods"], job["growth"], w, L, np.random.default_rng(seed))
    T, onset, chain, root = world["T"], world["onset"], world["chain"], world["root"]
    sec = lambda j: (j - onset) * st["step"]  # seconds from the fault to the start of step j
    names = list(range(world["n"]))

    # Links that cannot count are left out of the table: the protocol ignores a link with slowdown <= 1, so a link
    # whose slowdown stays below 0.99 for every window start used in the fault changes nothing (--no_prefilter: all).
    first = onset - st["lead"]
    ratio = slowdowns(world["lat"], L, first, T - 1) if job["prefilter"] else None
    z_by_root = {True: evidence(world, w, 0.0), False: evidence(world, w, w["root_evidence"])}

    rows = []
    for name in job["placements"]:
        kind, k = parse_placement(name, m)
        prng = np.random.default_rng(seed + [job["agents"], k, int(kind == "alt")])
        host = place(world["n"], job["agents"], chain, kind, k, prng)
        agent_draws = (prng.random(job["agents"]), prng.random(job["agents"]))
        for code in job["failures"]:
            f = failure(code, m, alarms)
            flat = None if f["flat"] is None else world["chain_links"][f["flat"]]
            no_calls = None if f["no_calls"] is None else world["chain_links"][f["no_calls"]]
            pod_alarm, link_alarm = make_alarms(world, host, agent_draws, f, alarms, st["warmup"])
            if job["prefilter"]:
                starts = window_starts(pod_alarm, link_alarm, onset, st["lead"], st["warmup"])
                links = sorted(set(np.nonzero((ratio[:, starts - first] > 0.99).any(axis=1))[0].tolist())
                               | set(world["chain_links"]))
            else:
                links = list(range(len(world["callee"])))
            table = link_table(world, links, sec, flat, no_calls)
            trial, _ = run_trial(names, host.tolist(), z_by_root[f["no_root"]], pod_alarm, link_alarm, table, sec, onset,
                                 root, st)
            common = dict(
                sweep=job["sweep"], pods=job["pods"], agents=job["agents"], growth=job["growth"], vary=job["vary"],
                value=job["value"], failure=code, placement=name, trial=job["trial"], chain_len=m,
                cross_links=int(sum(host[a] != host[b] for a, b in zip(chain[:-1], chain[1:]))),
                root_agent_pods=int((host == host[root]).sum()), table_links=len(links),
            )
            rows += [dict(common, **x) for x in trial]
    return rows


def build_jobs(cfg, st, a):
    """One job per world of the chosen sweep (or of the single cell --pods / --agents)."""
    if a.sweep is not None:
        spec = cfg["sweeps"][a.sweep]
    else:
        spec = dict(sizes=[[a.pods, a.agents]], growth=[a.growth], placements="all", failures="all")
    variants = [(k, v) for k, values in spec["vary"].items() for v in values] if "vary" in spec else [("", "")]
    jobs, skipped = [], set()
    for pods, agents in spec["sizes"]:
        trials = a.trials if a.trials is not None else cfg["trials_large" if pods >= cfg["large_pods"] else "trials"]
        for growth in spec["growth"]:
            for vary, value in variants:
                world, alarms = dict(cfg["world"], **spec.get("world", {})), dict(cfg["alarms"])
                if vary:
                    block = world if vary in world else alarms if vary in alarms else None
                    if block is None:
                        raise ValueError(f"vary: {vary!r} is neither a world nor an alarms setting")
                    block[vary] = value
                m = int(world["chain_len"])
                if world["normal_steps"] < st["L"] + st["lead"] or world["normal_steps"] <= st["warmup"]:
                    raise ValueError(f"normal_steps {world['normal_steps']} must be at least rca_window + pre-trigger "
                                     f"steps ({st['L']} + {st['lead']}) and above warmup_steps {st['warmup']}")
                if world["tail_steps"] < max(alarms["alarm_delay_max"], (m - 1) * alarms["order_gap"]):
                    raise ValueError(f"tail_steps {world['tail_steps']} is shorter than the longest alarm delay")
                names = placement_names(m) if spec["placements"] == "all" else spec["placements"]
                fits = [p for p in names if parse_placement(p, m)[1] <= agents]
                skipped |= {(pods, agents, p) for p in names if p not in fits}
                failures = FAILURES if spec["failures"] == "all" else spec["failures"]
                for trial in range(trials):
                    jobs.append(dict(
                        sweep=a.sweep or "cell", pods=pods, agents=agents, growth=growth, vary=vary, value=value,
                        trial=trial, world=world, alarms=alarms, placements=fits, failures=failures, st=st,
                        seed=cfg["seed"], prefilter=not a.no_prefilter,
                    ))
    for pods, agents, p in sorted(skipped):
        print(f"not possible, left out: placement {p} with {agents} agent(s) ({pods} pods)")
    return jobs


def run_synthetic(a):
    cfg = yaml.safe_load(CONFIG.read_text())
    st = method_settings(a.method_config, cfg["send_threshold"])
    jobs = build_jobs(cfg, st, a)
    print(f"{len(jobs)} worlds, method settings {st}")
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            parts = pool.map(synthetic_job, jobs, chunksize=1)
    else:
        parts = [synthetic_job(j) for j in jobs]
    df = pd.DataFrame([r for part in parts for r in part])
    out = OUT / f"{datetime.now():%Y%m%d_%H%M%S}_{a.sweep or 'cell'}{'_' + a.tag if a.tag else ''}"
    out.mkdir(parents=True)
    df.to_csv(out / "per_trial.csv", index=False)
    (out / "settings.json").write_text(json.dumps(dict(method_config=a.method_config, method=st, config=cfg), indent=1))
    print(f"{len(df)} rows in {time.time() - t0:.0f} s, written to {out}")
    summarize(df, out)


# --- Part B: real faults ----------------------------------------------------------------------------------------------

G = {}  # set by prepare_real, read by the workers (fork)


def prepare_real(a, cfg, st):
    """Fits everything that comes from the calibration runs (pod-alarm limits; per placement the link-alarm limits and
    the send limits) and returns the test faults as jobs (fault type, key)."""
    dcfg = yaml.safe_load(Path(a.method_config).read_text())
    saved = Path(a.saved_run)
    val, test = saved / f"node_loss_map_{a.dataset}_val.h5", saved / f"node_loss_map_{a.dataset}_test.h5"
    index = real.run_index(val)
    calib = [real.load_run(val, *index[i], a.data_dir, dcfg)
             for i in real.calibration_indices(len(index), float(dcfg["ad_calib_fraction"]), dcfg["seed"])]
    registry = calib[0]["registry"]
    placements = real.make_placements(registry, cfg["real"]["placements"], cfg["real"]["placement_seed"])
    fits = {name: real.fit_agent_limits(calib, mapping, dcfg) for name, mapping in placements.items()}
    for name, fit in fits.items():
        for rule, (limits, other) in fit["send"].items():
            x = np.array(list(limits.values()))
            print(f"placement {name}, edges {rule}: {len(x)} agents with a fitted send limit, median {np.median(x):.2f}, "
                  f"largest {x.max():.2f}, {int((x == 0).sum())} at 0; other agents take {other:.2f}")
    G.update(dcfg=dcfg, st=st, test=test, data_dir=a.data_dir, pod_fits=real.fit_pod_limits(calib, dcfg),
             placements=placements, fits=fits, failures=cfg["real"]["failures"], variants=cfg["real"]["variants"],
             pods=len(registry),
             # agents of a placement, for the tables; recorded: the hosts seen in the calibration runs
             agents={name: len({h for r in calib for h in r["recorded"].values()} if m is None else set(m.values()))
                     for name, m in placements.items()})
    index = real.run_index(test)
    return [index[i] for i in sorted(index)][:a.trials], len(calib)


def silent_reason(out, names, host, root, table, sec, onset, L, errors, all_links, drop):
    """Why the faulty pod's agent neither alarmed nor got a message, from the links between other agents' pods and its
    pods. A link counts for an active agent in the window that agent scored with, for the others in the true window."""
    g, idx = host[names.index(root)], {n: i for i, n in enumerate(names)}
    span = sec(onset + L) - sec(onset)
    slow = {o: link_slowdowns(table, sec(o), span, errors, drop) for o in set(out["onset_of"].values()) | {onset}}
    active, into = [], 0
    for a in set(host) - {g}:
        rows = slow[out["onset_of"].get(a, onset)]
        mine = [s for (c, v), s in rows.items() if host[idx[c]] == a and host[idx[v]] == g]
        into += len(mine)
        if a in out["starter_of"]:
            active += mine
    if not into:
        return "no calls into its agent"
    if not active:
        return "no caller's agent is active"
    if all_links:
        return "link used, nothing sent over it"
    return "link slowed, amount under the send limit" if max(active) > 1.0 else "link not counted as slowed"


def real_job(job):
    """Every placement, forced failure and variant of one recorded fault. Returns the per-trial rows."""
    dcfg, st = G["dcfg"], G["st"]
    r = real.load_run(G["test"], *job, G["data_dir"], dcfg)
    names, root, onset, sec, L = r["names"], r["root"], r["onset"], r["sec"], st["L"]
    base = dict(sweep="real", pods=G["pods"], growth="", vary="variant", trial=int(job[1]), fault_type=r["ft"],
                run=r["run"], root=root, n_pods=len(names), copies=len(r["copies"]))
    if root not in names:  # the method cannot rank a pod that is not a candidate: kept and flagged
        return [dict(base, row="method, oracle", outcome="root not a candidate", rank=np.nan)]
    pod_alarm = real.pod_alarms(r, G["pod_fits"], dcfg)
    span = sec(onset + L) - sec(onset)
    rows = []
    for placement, mapping in G["placements"].items():
        hostd = real.host_of(r, mapping)
        host = [hostd[n] for n in names]
        fits = G["fits"][placement]
        monitor = real.host_alarms(r, hostd, fits["host"], dcfg)  # {signal: {agent: [T]}}, from all calls of the run
        for code in G["failures"]:
            z, pa, table, silent = real.force(code, r, pod_alarm, hostd)
            link_alarm = {h: x for h, x in real.link_alarms(r, table, hostd, fits["link"], dcfg).items() if h not in silent}
            host_alarm, host_no_calls = {}, {}  # an agent's host-monitor alarm: any of its signals; without 'stop'
            for s, by_agent in monitor.items():
                for h, x in by_agent.items():
                    if h not in silent:
                        host_alarm[h] = host_alarm.get(h, False) | x
                        if s != "stop":
                            host_no_calls[h] = host_no_calls.get(h, False) | x
            forecast = {how: {h: x for h, x in by_agent.items() if h not in silent}
                        for how, by_agent in real.forecast_alarms(r, hostd, fits["forecast"], dcfg).items()}
            callers = set(table.loc[table["callee"] == root, "caller"])
            for variant in G["variants"]:
                limit, wake = variant["send_limit"], variant["wake"]
                if variant["edges"] != "none" and variant["edges"] not in real.EDGE_RULES:
                    raise ValueError(f"variant edges {variant['edges']!r} is not known (none, {', '.join(real.EDGE_RULES)})")
                rule = "latency" if variant["edges"] == "none" else variant["edges"]  # edges: what makes a link count
                errors, drop = real.EDGE_RULES[rule]
                if variant["link_filter"] not in (True, False):
                    raise ValueError(f"variant link_filter {variant['link_filter']!r} must be true or false")
                links = table.iloc[:0] if variant["edges"] == "none" else table  # none: no link is used, pod evidence only
                la = {"link": link_alarm, "host": host_alarm, "host_no_calls": host_no_calls,
                      "forecast_sum": forecast.get("sum"), "forecast_max": forecast.get("max")}[variant["alarm"]]  # next to the pod alarm
                if la is None:
                    raise ValueError(f"alarm {variant['alarm']!r} needs a saved run with link z-scores (z_link_hist, use_traces)")
                slow = link_slowdowns(links, sec(onset), span, errors, drop)
                into_root = [s for (c, v), s in slow.items() if v == root]
                limits, other = fits["send"][rule]
                theta = (dict(theta=limits, theta_default=other) if limit == "fitted" else dict(theta="list") if limit == "list"
                         else dict(theta=float(limit)))
                if variant["blame"] == "forecast" and r["z_link"] is None:
                    raise ValueError("blame 'forecast' needs a saved run with link z-scores (z_link_hist, use_traces)")
                how = dict(st, wake=None if wake == "none" else wake, errors=errors, blame=variant["blame"],
                           shares=variant["shares"], alpha=st["alpha"] if variant["push"] else 0.0,
                           all_links=not variant["link_filter"], drop=drop,
                           link_z=r["z_link"] if variant["blame"] == "forecast" else None, **theta)
                trial, outs = run_trial(names, host, z, pa, la, links, sec, onset, root, how, onehop_rows=False)
                after, before = slice(onset, onset + L), slice(st["warmup"], onset)
                any_alarm = pa.any(axis=1) | np.logical_or.reduce([x for x in la.values()] + [np.zeros(len(pa), bool)])
                hit = np.nonzero(any_alarm[onset:])[0]  # first alarm of any agent at or after the fault, in steps
                signs = dict(alarm_delay=int(hit[0]) if len(hit) else np.nan,
                             alarm_pod=bool(pa[after].any()), alarm_pod_before=bool(pa[before].any()),
                             alarm_other=any(x[after].any() for x in la.values()),
                             alarm_other_before=any(x[before].any() for x in la.values()),
                             **{f"alarm_{s}": any(x[after].any() for h, x in by_agent.items() if h not in silent)
                                for s, by_agent in monitor.items()},
                             **{f"alarm_{s}_before": any(x[before].any() for h, x in by_agent.items() if h not in silent)
                                for s, by_agent in monitor.items()})
                for x in trial:
                    out = outs.get(x["row"])
                    if out is not None:
                        top = out["ranking"][0]
                        x["top"], x["top_calls_root"] = top, top in callers
                        if x["outcome"] == "agent never active":
                            x["silent_reason"] = silent_reason(out, names, host, root, links, sec, onset, L, errors,
                                                               not variant["link_filter"], drop)
                        if (placement == "recorded" and code == "natural" and limit == "fitted" and wake == "none"
                                and variant["alarm"] == "link" and variant["edges"] == "latency" and variant["blame"] == "log"
                                and variant["shares"] == "weight" and variant["push"] and variant["link_filter"]):  # the main code's setup
                            saved = r["saved_oracle"] if x["row"] == "method, oracle" else r["saved_trig"]
                            x["same_as_saved"] = np.nan if saved is None else float(out["ranking"] == saved)
                rows += [dict(base, placement=placement, failure=code, value=variant["name"], agents=G["agents"][placement],
                              n_agents=len(set(host)), links_seen=len(slow), links_counted=sum(s > 1.0 for s in slow.values()),
                              root_links=len(into_root), root_links_slowed=sum(s > 1.0 for s in into_root),
                              root_pod_alarm=bool(pa[onset:onset + L, names.index(root)].any()),
                              root_evidence=float(max(z[onset:onset + L, names.index(root)].mean(), 0.0)), **signs, **x)
                         for x in trial]
    return rows


def run_real(a):
    cfg = yaml.safe_load(CONFIG.read_text())
    st = method_settings(a.method_config, 0.0)  # the send limit and the wake-up rule are set per trial (cfg real.variants)
    t0 = time.time()
    jobs, n_calib = prepare_real(a, cfg, st)
    print(f"{len(jobs)} faults, {n_calib} calibration runs, prepared in {time.time() - t0:.0f} s, method settings {st}")
    if a.workers > 1:
        with Pool(a.workers) as pool:
            parts = pool.map(real_job, jobs, chunksize=1)
    else:
        parts = [real_job(j) for j in jobs]
    df = pd.DataFrame([r for part in parts for r in part])
    out = OUT / f"{datetime.now():%Y%m%d_%H%M%S}_real_{a.dataset}{'_' + a.tag if a.tag else ''}"
    out.mkdir(parents=True)
    df.to_csv(out / "per_trial.csv", index=False)
    (out / "settings.json").write_text(json.dumps(dict(
        method_config=a.method_config, method=st, saved_run=a.saved_run, data_dir=a.data_dir, config=cfg), indent=1))
    print(f"{len(df)} rows in {time.time() - t0:.0f} s, written to {out}")
    if "same_as_saved" not in df:  # no variant of this run is the main code's setup
        df["same_as_saved"] = np.nan
    same = df[df["same_as_saved"].notna()].groupby("row")["same_as_saved"].agg(["sum", "size"])
    print(f"rankings equal to the saved run of the main code (recorded hosts, nothing forced, fitted limits):\n{same}")
    flagged = df[df["outcome"] == "root not a candidate"]
    print(f"{len(flagged)} fault(s) whose faulty pod is not a candidate; {df[df['copies'] > 0]['trial'].nunique()} "
          "fault(s) with a service on several hosts at the same time (kept, column copies)")
    summarize(df[df["outcome"] != "root not a candidate"], out, REAL_TERMS)


# --- Tables -----------------------------------------------------------------------------------------------------------


def md_table(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return lines + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]


SYNTH_TERMS = (
    "placement: 'same' puts all related pods on one agent, 'blocks k' cuts the chain into k blocks on k agents, "
    "'alt k' deals the chain's pods out in turn to k agents, 'each' puts every related pod on its own agent. "
    "failure: the code of the forced failure (configs/agent_stress.yaml); 'anchor' uses the config's probabilities.")
REAL_TERMS = (
    "placement: 'recorded' uses the hosts recorded in each run, 'random k' deals the pods of the dataset at random to k "
    "agents, 'each' puts every pod on its own agent. value: the variant (configs/agent_stress.yaml real.variants), a "
    "send limit ('fitted' per agent on the calibration runs, or a number) with a wake-up rule, the alarm next to the "
    "pod alarm ('link': the method's link alarm; 'host': the host monitor over all calls of an agent) and what makes a "
    "link count ('latency': slowdown; 'errors': slowdown or a rise of the failed share; 'none': no link is used, so "
    "the pods are ranked by their anomaly score only). failure: 'natural' changes nothing; 'root_agent_silent': the faulty pod's agent raises no alarm; "
    "'root_and_callers_silent': nor do the agents of the pods that call it; 'root_links_flat': the links into the "
    "faulty pod are taken out of the link table; 'root_agent_silent_links_flat': both; 'root_no_evidence': the faulty "
    "pod has no pod evidence and no pod alarm.")


def summarize(df, out, terms=SYNTH_TERMS):
    """summary.md next to per_trial.csv: accuracy of every row, outcomes of the method, and its cost, per cell.
    terms: what the placement and failure names mean."""
    df = df.copy()
    df[["vary", "value"]] = df[["vary", "value"]].fillna("").astype(str)
    keys = [k for k in KEYS if df[k].nunique() > 1 or k in ("pods", "agents")]
    lines = [f"# Agent stress test: {', '.join(df['sweep'].unique())}", "",
             f"{df.groupby(KEYS + ['trial']).ngroups} faults, {len(df)} rows.", ""]

    acc = df.groupby(keys + ["row"], sort=False)["rank"].agg(
        lambda r: f"{avg5(r).mean():.2f} / {ac1(r).mean():.2f}").unstack("row")[[r for r in ROWS if r in set(df["row"])]]
    faults = df[df["row"] == ROWS[0]].groupby(keys, sort=False).size().rename("faults")
    lines += ["## Accuracy", ""] + md_table(pd.concat([faults, acc], axis=1).reset_index()) + ["", (
        "**Terms.** Each cell is Avg@5 / AC@1 of the faulty pod over the faults of the line. AC@1 is the share of faults "
        "where the faulty pod is ranked first. Avg@5 is the mean of the shares ranked in the top 1, 2, 3, 4 and 5. "
        "A fault without an answer, or whose faulty pod is not in the list, counts as a miss. "
        "'method, oracle' is the method as configured with every alarmed agent's window at the true fault time. "
        "'method, triggered' is the method with each agent's window at its own first alarm. "
        + ("'2 hops' and 'all hops' are the earlier one-hop rule with more message hops, oracle windows; they are not "
           "the method. " if "2 hops" in set(df["row"]) else "") +
        "'central, active' is one computation over all pods with the evidence and links of the agents that were active "
        "(started or woken) in 'method, oracle', so it has the method's information without the agent boundaries. "
        "'central, all' is one computation over all pods with all evidence and all links. " + terms), ""]

    for row in ROWS[:2]:
        d = df[df["row"] == row]
        share = d.groupby(keys, sort=False)["outcome"].value_counts(normalize=True).unstack(fill_value=0.0)
        share = share.reindex(columns=OUTCOMES, fill_value=0.0).round(2)
        state = d.groupby(keys, sort=False)["root_agent"].value_counts(normalize=True).unstack(fill_value=0.0)
        state = state.reindex(columns=["own alarm", "woken", "silent"], fill_value=0.0).round(2)
        state.columns = [f"agent: {c}" for c in state.columns]
        lines += [f"## Outcomes of '{row}'", ""] + md_table(pd.concat([share, state], axis=1).reset_index()) + ["", (
            "**Terms.** Shares of the faults of the line; the six outcomes add up to 1. 'no answer': no agent started. "
            "'agent never active': the faulty pod's agent neither alarmed nor received a message. 'not listed': its agent "
            "was active but the faulty pod was not among the pods it reported. 'rank above 5', 'rank 2 to 5' and 'rank 1' "
            "are the faulty pod's place in the aggregator's list. 'agent: own alarm' is the share where the faulty pod's "
            "agent started on its own alarm, 'agent: woken' where a message started it, 'agent: silent' where it never "
            "became active."), ""]

    cost_cols = ["starters", "active", "agent_messages", "agent_entries", "report_messages", "wake_messages", "bytes", "pushes",
                 "restarts", "time_to_answer", "wall_ms"]
    size_keys = [k for k in keys if k != "placement"]
    for row in ROWS[:2]:
        cost = df[df["row"] == row].groupby(size_keys, sort=False)[cost_cols].mean().round(2)
        lines += [f"## Cost of '{row}' (mean per fault, all placements of the line together)", ""]
        lines += md_table(cost.reset_index()) + ["", (
            "**Terms.** 'starters': agents that started on their own alarm. 'active': agents that started or were woken "
            "by a message. 'agent_messages' and 'agent_entries': messages between agents and the (pod, amount) pairs in "
            "them. 'report_messages': reports to the aggregator. 'wake_messages': onset-only messages of a wake-up "
            "variant. 'bytes': 18 per message header, 8 per entry, 26 per wake message and "
            "18 + 12 x list length + 4 per report (the byte constants of model/agent_protocol.py). 'pushes': push steps "
            "of all agents. 'restarts': agents whose own window closed after a message had already started them. "
            "'time_to_answer': seconds from the first agent start to the aggregator's last update, with the configured "
            "message delay. 'wall_ms': time of the simulation on this machine; it is not a measure of a deployed agent."), ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"summary written to {out / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["synthetic", "real", "summarize"])
    ap.add_argument("--method_config", help="dataset config with the method settings, e.g. configs/rcabench.yaml")
    ap.add_argument("--sweep", default=None, help="a sweep of configs/agent_stress.yaml")
    ap.add_argument("--pods", type=int, default=None, help="single cell instead of a sweep: every placement and failure")
    ap.add_argument("--agents", type=int, default=None)
    ap.add_argument("--growth", default="apps", choices=GROWTH, help="single cell: how the pods are grouped")
    ap.add_argument("--trials", type=int, default=None, help="faults per cell (default: the config); real: the first "
                    "faults only (default: all)")
    ap.add_argument("--dataset", default=None, help="real: dataset name in the saved files, e.g. RCABENCH")
    ap.add_argument("--saved_run", default=None, help="real: fold folder of a saved run with node_loss_map_*.h5")
    ap.add_argument("--data_dir", default=None, help="real: folder with <fault type>/<run>/ of the dataset")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no_prefilter", action="store_true", help="keep every link in the table (slow; a check)")
    ap.add_argument("--per_trial", default=None, help="summarize: a saved per_trial.csv")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.part == "summarize":
        if a.per_trial is None:
            raise ValueError("summarize needs --per_trial")
        df = pd.read_csv(a.per_trial)
        return summarize(df, Path(a.per_trial).parent, REAL_TERMS if (df["sweep"] == "real").all() else SYNTH_TERMS)
    if a.method_config is None:
        raise ValueError(f"{a.part} needs --method_config")
    if a.part == "real":
        if None in (a.dataset, a.saved_run, a.data_dir):
            raise ValueError("real needs --dataset, --saved_run and --data_dir")
        return run_real(a)
    if (a.sweep is None) == (a.pods is None) or (a.pods is None) != (a.agents is None):
        raise ValueError("give either --sweep, or --pods and --agents")
    run_synthetic(a)


if __name__ == "__main__":
    main()
