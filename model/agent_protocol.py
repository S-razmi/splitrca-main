"""SplitRCA v3 agent protocol (method spec Sections 5.3 to 6).

Pods are integers 0..n-1 and host[i] is the agent that owns pod i. A link is a tuple (caller, callee, severity, blame):
callee None means the caller could not name it (blame to the caller only, no PageRank), severity None means it has
no latency severity (blame only, no PageRank). The caller of this module decides the blame (gate and amount).
"""

import heapq
import math

import numpy as np

HEADER, LINK_ENTRY, MASS_ENTRY, REPORT = 18, 20, 8, 5 * 12 + 4  # bytes, payload only; report entry (pod, y, zbar)
TOL = 1e-9  # event times closer than this are the same instant


def degraded(link):
    c, v, sev, _ = link
    return v is not None and sev is not None and sev > 1.0


def start_scores(e, links):
    """Evidence plus the blame of every link, given to both ends (caller only when the callee is unnamed)."""
    start = np.array(e, dtype=float)
    for c, v, _, blame in links:
        start[c] += blame
        if v is not None:
            start[v] += blame
    return start


def pagerank_weights(links, beta):
    """{(source, target): weight}: caller -> callee with the severity, callee -> caller with beta * severity."""
    w = {}
    for c, v, sev, _ in filter(degraded, links):
        w[(c, v)] = w.get((c, v), 0.0) + sev
        w[(v, c)] = w.get((v, c), 0.0) + beta * sev
    return w


def central_solve(e, links, alpha, beta):
    """Exact central scores y = start + alpha * P^T y (P: weights normalised per source pod)."""
    n = len(e)
    w = pagerank_weights(links, beta)
    total = np.zeros(n)
    for (c, _), x in w.items():
        total[c] += x
    m = np.eye(n)
    for (c, v), x in w.items():
        m[v, c] -= alpha * x / total[c]
    return np.linalg.solve(m, start_scores(e, links))


def central_push(e, links, alpha, beta, eps_rel):
    """The same scores with the push loop of Section 5.4 on one machine, stop value eps_rel * total start."""
    pending = start_scores(e, links)
    settled = np.zeros_like(pending)
    eps = eps_rel * pending.sum()
    targets = {}
    for (c, v), x in pagerank_weights(links, beta).items():
        targets.setdefault(c, {})[v] = x
    pushes = 0
    while pending.max() > eps:
        u = int(np.argmax(pending))
        m, pending[u] = pending[u], 0.0
        settled[u] += m
        pushes += 1
        out = targets.get(u, {})
        total = sum(out.values())
        for t, x in out.items():
            pending[t] += alpha * m * x / total
    return settled + pending, pushes


def rank_of(score, tie, root):
    """1-based rank of root; ties by `tie`, then by pod index (as the reference)."""
    order = np.lexsort((np.arange(len(score)), -np.asarray(tie), -np.asarray(score)))
    return int(np.where(order == root)[0][0]) + 1


def simulate(host, tie, view, starts, alpha, beta, eps_rel, rounds, cap, d, list_len=5):
    """Event-driven agent protocol (Section 6). Returns the aggregator output, first lists, verdicts and costs.

    starts: {agent: (start time, window onset)} of the agents that start on their own (window close).
    view(agent, onset) -> ({own pod: evidence}, [own outgoing links]) for the agent's window at that onset.
    rounds: exchange rounds an agent may send in (None: no cap). cap 'agent' counts them from each agent's own start;
    'incident' counts them from the first start and stops the incident after `rounds` delays (the reference).
    """
    n = len(host)
    pods = {}
    for i, g in enumerate(host):
        pods.setdefault(g, []).append(i)
    pending, settled = np.zeros(n), np.zeros(n)
    out_links = {}  # caller pod -> {callee: severity}, degraded and named, known to the caller's agent
    known_in = {i: {} for i in range(n)}  # callee pod -> {caller: severity}, known to the callee's agent
    agent = {}  # agent -> dict(start, onset, eps, heard {neighbour: best score}, report, first)
    queue, seq = [], [0]
    cost = dict(messages=0, report_messages=0, bytes=0, pushes=0)
    t_first = min(t for t, _ in starts.values())
    t_end = t_first + rounds * d if (cap == "incident" and rounds is not None) else math.inf
    aggregator, last_update = {}, t_first

    def event(t, kind, *payload):
        seq[0] += 1
        heapq.heappush(queue, (t, {"start": 0, "deliver": 1, "push": 2}[kind], seq[0], kind, payload))

    def may_send(g, t):
        if rounds is None:
            return True
        t0 = agent[g]["start"] if cap == "agent" else t_first
        return t <= t0 + (rounds - 1) * d + TOL

    def best(g):
        return max(settled[i] + pending[i] for i in pods[g])

    def activate(g, t, onset, outbox):
        agent[g] = dict(start=t, onset=onset, eps=None, heard={}, report=None, first=None)
        evidence, own_links = view(g, onset)
        injected = 0.0
        for i in pods[g]:
            pending[i] += evidence[i]
            injected += evidence[i]
        for link in own_links:
            c, v, sev, blame = link
            pending[c] += blame
            injected += blame
            if v is None:
                continue
            if degraded(link):
                out_links.setdefault(c, {})[v] = out_links.get(c, {}).get(v, 0.0) + sev
            if host[v] == g:
                pending[v] += blame
                injected += blame
                if degraded(link):
                    known_in[v][c] = sev
            elif (degraded(link) or blame > 0) and may_send(g, t):
                outbox.setdefault((g, host[v]), {"links": [], "mass": {}})["links"].append(link)
        agent[g]["eps"] = eps_rel * injected if injected > 0 else None
        event(t + d, "push", g)

    def push(g, t, outbox):
        if agent[g]["eps"] is None:
            return
        send = may_send(g, t)
        while True:
            u = max(pods[g], key=lambda i: pending[i])
            if pending[u] <= agent[g]["eps"]:
                return
            m, pending[u] = pending[u], 0.0
            settled[u] += m
            cost["pushes"] += 1
            targets = dict(out_links.get(u, {}))
            for c, sev in known_in[u].items():
                targets[c] = targets.get(c, 0.0) + beta * sev
            total = sum(targets.values())
            for x, w in targets.items():
                amount = alpha * m * w / total
                if host[x] == g:
                    pending[x] += amount
                elif send:  # after the round cap, score for other hosts is not sent
                    mass = outbox.setdefault((g, host[x]), {"links": [], "mass": {}})["mass"]
                    mass[x] = mass.get(x, 0.0) + amount

    for g, (t, onset) in starts.items():
        event(t, "start", g, onset)
    while queue and queue[0][0] <= t_end + TOL:
        t = queue[0][0]
        batch = []
        while queue and queue[0][0] <= t + TOL:
            batch.append(heapq.heappop(queue))
        outbox, to_push = {}, set()
        for _, _, _, kind, payload in batch:  # starts, then deliveries in send order, then scheduled pushes
            if kind == "start":
                g, onset = payload
                if g not in agent:  # one incident per agent: a later own window close does not restart it
                    activate(g, t, onset, outbox)
            elif kind == "deliver":
                g, h, msg = payload
                if h not in agent:  # wake-up: the window onset comes from the message
                    activate(h, t, msg["onset"], outbox)
                if agent[h]["eps"] is None:
                    agent[h]["eps"] = msg["eps"]
                agent[h]["heard"][g] = msg["best"]
                for c, v, sev, blame in msg["links"]:
                    pending[v] += blame
                    if sev is not None and sev > 1.0:
                        known_in[v][c] = sev
                for x, amount in msg["mass"].items():
                    pending[x] += amount
                if t >= agent[h]["start"] + d - TOL:  # its own push round has passed: push again now
                    to_push.add(h)
            else:
                to_push.add(payload[0])
        for g in sorted(to_push):
            push(g, t, outbox)
        for (g, h), body in outbox.items():
            if not body["links"] and not body["mass"]:
                continue
            msg = dict(body, onset=agent[g]["onset"], eps=agent[g]["eps"], best=best(g))
            cost["messages"] += 1
            cost["bytes"] += HEADER + LINK_ENTRY * len(body["links"]) + MASS_ENTRY * len(body["mass"])
            event(t + d, "deliver", g, h, msg)
        for g in sorted(agent):  # report to the aggregator when the own list changed
            y = {i: settled[i] + pending[i] for i in pods[g]}
            top = tuple(sorted(pods[g], key=lambda i: (-y[i], -tie[i], i))[:list_len])
            report = tuple((i, y[i]) for i in top)
            if report != agent[g]["report"]:
                agent[g]["report"] = report
                if agent[g]["first"] is None:
                    agent[g]["first"] = report
                aggregator[g] = report
                last_update = t + d
                cost["report_messages"] += 1
                cost["bytes"] += HEADER + REPORT

    def merged(reports):
        items = [x for r in reports for x in r]
        return [i for i, _ in sorted(items, key=lambda x: (-x[1], -tie[x[0]], x[0]))]

    verdict = {}
    for g, a in agent.items():
        own = best(g)
        louder = {h: b for h, b in a["heard"].items() if b > own}
        verdict[g] = "mine" if not louder else max(louder, key=louder.get)
    return dict(
        ranking=merged(aggregator.values()), first_ranking=merged(a["first"] for a in agent.values()),
        verdict=verdict, active=len(agent), time_to_answer=last_update - t_first, cost=cost,
        scores=settled + pending,
    )


# --- Forward protocol (forward-only plan, Sections 2.3 to 2.5) ----------------------------------------------------------


def pair_weights(rows):
    """{caller: {callee: weight}}: rows (caller, callee, severity) of one pair with severity above 1 are summed."""
    w = {}
    for c, v, sev in rows:
        if v is not None and sev is not None and sev > 1.0:
            w.setdefault(c, {})[v] = w.get(c, {}).get(v, 0.0) + sev
    return w


def simulate_forward(host, zbar, view, starts, alpha, mu, blame_gate, eps_rel, hops, d, list_len=5):
    """Forward-only agent protocol. An agent that starts on its own alarm runs activate and work and sends one message
    to each host in its outbox; an agent woken by a message, or receiving one later, adds the amounts and works without
    sending (hops 1). hops 0 sends nothing; hops >= 2 (reference checks only) lets every send happen before
    first start + hops * d, as the reference's hop loop.

    starts: {agent: (start time, window onset)}; view(agent, onset) -> ({own pod: evidence}, [(caller, callee, severity)]
    for the agent's own outgoing links). Returns the aggregator list and the costs.
    """
    n = len(host)
    pods = {}
    for i, g in enumerate(host):
        pods.setdefault(g, []).append(i)
    pending, settled = np.zeros(n), np.zeros(n)
    out = {}  # own pod -> {callee: weight}, known to the pod's agent
    agent, queue, seq = {}, [], [0]
    cost = dict(agent_messages=0, agent_entries=0, report_messages=0, pushes=0, restarts=0)
    t_first = min(t for t, _ in starts.values())
    aggregator, last_update = {}, t_first

    def event(t, kind, *payload):
        seq[0] += 1
        heapq.heappush(queue, (t, {"start": 0, "deliver": 1}[kind], seq[0], kind, payload))

    def send(outbox, g, v, x):
        box = outbox.setdefault((g, host[v]), {})
        box[v] = box.get(v, 0.0) + x

    def activate(g, t, onset, starter, outbox):
        agent[g] = dict(start=t, onset=onset, eps=None, starter=starter, report=None, first=None)
        seen = view(g, onset)
        evidence, own_rows = seen[0], seen[1]
        out.update(pair_weights(own_rows))
        if len(seen) > 2:  # blame given by the caller (link score): {(caller, callee or None): amount}
            blame = {(c, v): b for (c, v), b in seen[2].items() if b > 0}
        else:  # mu * ln(weight) on links above the gate; unnamed calls (callee None) blame the caller only
            blame = {(c, v): mu * math.log(sev) for c, v, sev in own_rows
                     if v is None and sev is not None and sev > max(blame_gate, 1.0)}
            blame.update({(u, v): mu * math.log(w) for u in pods[g] for v, w in out.get(u, {}).items() if w > blame_gate})
        injected = 0.0
        for u in pods[g]:
            pending[u] += evidence[u]
            injected += evidence[u]
        for (c, v), b in blame.items():
            pending[c] += b
            injected += b
            if v is None:
                continue
            if host[v] == g:
                pending[v] += b
                injected += b
            else:
                send(outbox, g, v, b)
        agent[g]["eps"] = eps_rel * injected if injected > 0 else None

    def work(g, outbox):
        if agent[g]["eps"] is None:
            return
        while True:
            u = max(pods[g], key=lambda i: pending[i])
            if pending[u] <= agent[g]["eps"]:
                return
            m, pending[u] = pending[u], 0.0
            settled[u] += m
            cost["pushes"] += 1
            targets = out.get(u, {})
            total = sum(targets.values())
            for v, w in targets.items():
                amount = alpha * m * w / total
                if host[v] == g:
                    pending[v] += amount
                else:
                    send(outbox, g, v, amount)

    def flush(outbox, t):
        for (g, h), items in outbox.items():
            cost["agent_messages"] += 1
            cost["agent_entries"] += len(items)
            event(t + d, "deliver", g, h, items)

    for g, (t, onset) in starts.items():
        event(t, "start", g, onset)
    while queue:
        t = queue[0][0]
        batch = []
        while queue and queue[0][0] <= t + TOL:
            batch.append(heapq.heappop(queue))
        own_start, other, to_work, started_now = {}, {}, set(), set()
        for _, _, _, kind, payload in batch:  # own starts first, then deliveries in send order
            if kind == "start":
                g, onset = payload
                if g in agent:  # one incident per agent: woken earlier, its own window close does not restart it
                    cost["restarts"] += 1
                    continue
                activate(g, t, onset, True, own_start)
                to_work.add(g)
                started_now.add(g)
            else:
                g, h, items = payload
                if h not in agent:  # wake-up: onset from the message; what it would send is kept apart (dropped)
                    activate(h, t, agent[g]["onset"], False, other)
                if agent[h]["eps"] is None:
                    agent[h]["eps"] = agent[g]["eps"]
                for v, x in items.items():
                    pending[v] += x
                to_work.add(h)
        for g in sorted(to_work):
            work(g, own_start if g in started_now else other)  # only an own start sends (hops 1)
        if hops >= 1:
            flush(own_start, t)
        if t < t_first + hops * d - TOL:  # hops >= 2 only: later sends as in the reference hop loop
            flush(other, t)
        for g in sorted(agent):  # report when the own list changed
            y = {i: settled[i] + pending[i] for i in pods[g]}
            report = tuple((i, y[i]) for i in sorted(pods[g], key=lambda i: (-y[i], -zbar[i], i))[:list_len])
            if report != agent[g]["report"]:
                agent[g]["report"] = report
                if agent[g]["first"] is None:
                    agent[g]["first"] = report
                aggregator[g] = report
                last_update = t + d
                cost["report_messages"] += 1
    items = [x for r in aggregator.values() for x in r]
    ranking = [i for i, _ in sorted(items, key=lambda x: (-x[1], -zbar[x[0]], x[0]))]
    return dict(ranking=ranking, verdict=host[ranking[0]] if ranking else None, active=len(agent),
                starters=sum(a["starter"] for a in agent.values()), first={g: [i for i, _ in a["first"]] for g, a in agent.items()},
                starter_of={g: a["starter"] for g, a in agent.items()}, time_to_answer=last_update - t_first,
                cost=cost, scores=settled + pending)


# --- Baselines without agent-to-agent messages (reference protocol_stages_study.py, designs B0 and C) --------------------


def merged_order(score, zbar, listed):
    """Pods the aggregator knows (listed), sorted by score, then zbar, then pod index."""
    return sorted(listed, key=lambda i: (-score[i], -zbar[i], i))


def blame_at_aggregator(e, zbar, host, rows, starters, mu, blame_gate, list_len=5):
    """B0: each started agent sends one report with its top pods (evidence plus the blame of its own links) and the
    blame for callees on other hosts; the aggregator adds the blame. Returns (aggregator order, pod entries, blame
    entries) for the cost model."""
    n = len(e)
    y, extra, n_extra, listed = np.zeros(n), np.zeros(n), 0, set()
    for g in starters:
        own = [i for i in range(n) if host[i] == g]
        loc = np.zeros(n)
        loc[own] = e[own]
        for c, v, sev in rows:
            if host[c] == g and sev > blame_gate:
                b = mu * math.log(sev)
                loc[c] += b
                if v is None:  # unnamed call: blame to the caller only
                    continue
                if host[v] == g:
                    loc[v] += b
                else:
                    extra[v] += b
                    n_extra += 1
        top = sorted(own, key=lambda i: (-loc[i], -zbar[i], i))[:list_len]
        y[top] = loc[top]
        listed |= set(top)
    listed |= set(np.nonzero(y)[0]) | set(np.nonzero(extra)[0])
    return merged_order(y + extra, zbar, listed), list_len * len(starters), n_extra


def aggregator_pagerank(e, zbar, host, rows, starters, alpha, beta, mu, blame_gate):
    """C: each started agent sends its pods' evidence and its own outgoing links; the aggregator runs the central
    computation on what it received. Returns (aggregator order, pod entries, link entries)."""
    n = len(e)
    mine = [i for i in range(n) if host[i] in set(starters)]
    em = np.zeros(n)
    em[mine] = np.asarray(e)[mine]
    own = [(c, v, sev) for c, v, sev in rows if host[c] in set(starters)]
    links = [(c, v, sev, mu * math.log(sev) if sev > blame_gate else 0.0) for c, v, sev in own]
    y = central_solve(em, links, alpha, beta)
    listed = set(mine) | {v for _, v, _ in own if v is not None}
    return merged_order(y, zbar, listed), int((em > 0).sum()), sum(sev > 1.0 for _, v, sev in own if v is not None)
