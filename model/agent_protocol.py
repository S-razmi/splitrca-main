"""SplitRCA v3 agent protocol (method spec Sections 5.3 to 6).

Pods are integers 0..n-1 and host[i] is the agent that owns pod i. A link is a tuple (caller, callee, severity, blame):
callee None means the caller could not name it (blame to the caller only, no PageRank), severity None means it has
no latency severity (blame only, no PageRank). The caller of this module decides the blame (gate and amount).

The method of the main code is Method v5 (temp/agent_replace/METHOD_v5.md): simulate_threshold, called through
agent_rca(protocol="threshold"). simulate_forward is the earlier one-hop rule, kept as an ablation.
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


def pair_weights(rows, all_links=False):
    """{caller: {callee: weight}}: rows (caller, callee, severity) of one pair with severity above 1 are summed.
    all_links (a study option): rows of every severity are kept."""
    w = {}
    for c, v, sev in rows:
        if v is not None and sev is not None and (sev > 1.0 or all_links):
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


# --- Threshold protocol (Method v5, METHOD_v5.md Sections 3 to 5) -----------------------------------------------------


def simulate_threshold(host, view, alarms, close, alpha, eps_rel, theta, d, list_len=5, earliest=True, theta_default=None,
                       wake=None, neighbours=None, blame="log", shares="weight", all_links=False, link_evidence=None):
    """Agent protocol of Method v5 (METHOD_v5.md Section 5): one role, score is passed on above `theta`, and a waiting
    agent takes over an earlier onset from a score message (earliest).

    host [n]: agent of each pod. alarms: {agent: (time of its first own alarm, window onset of that alarm)}, not empty.
    close(onset) -> time at which the window of that onset is closed. view(agent, onset) -> ({own pod: evidence},
    [(caller, callee, slowdown)] of the agent's own outgoing links, {own pod: tie value}) for that window.
    theta: send limit, one number, or {sending agent: limit} with theta_default for the agents that are not in it.
    wake (a study option, not Method v5): 'links' = an agent that scores sends its onset to every agent of
    neighbours(agent, onset); 'collector' = the aggregator sends the onset of an agent's first report to that agent's
    neighbours that have not reported, once each, and an agent started this way causes no further such messages;
    'all' = as 'collector', but the aggregator sends the onset to every agent that has not reported.
    Such a message only starts the receiver (or moves a waiting one to an earlier onset); it carries no score.
    Further study options: theta 'list' = an amount is sent when it is above the sender's own list_len-th highest pod
    score (0 with fewer pods); blame 'log' (Method v5, ln(slowdown)), 'one' (1 per degraded link) or 'none'; shares
    'weight' (Method v5, a pushed score is split by the link weights) or 'equal'; all_links = score is also pushed
    over links with a weight of 1 or less, which add no blame. blame 'forecast': the blame of a degraded link is the
    link evidence of its caller, link_evidence(agent, onset) -> {own pod: value}, in place of ln(weight); it goes to
    both ends as before.
    Returns the aggregator list (pod indices) and the costs.
    """
    if blame not in ("log", "one", "none", "forecast") or shares not in ("weight", "equal"):
        raise ValueError(f"blame {blame!r} (log, one, none, forecast) or shares {shares!r} (weight, equal) is not known")
    if blame == "forecast" and link_evidence is None:
        raise ValueError("blame 'forecast' needs link_evidence(agent, onset)")
    if isinstance(theta, dict) and theta_default is None:
        raise ValueError("a theta per agent needs theta_default, the limit of the agents without an own one")
    if wake not in (None, "links", "collector", "all"):
        raise ValueError(f"wake {wake!r} is not known (None, 'links', 'collector' or 'all')")
    if wake in ("links", "collector") and neighbours is None:
        raise ValueError("wake needs neighbours(agent, onset)")
    n = len(host)
    pods = {}
    for i, g in enumerate(host):
        pods.setdefault(g, []).append(i)
    pending, settled, tie = np.zeros(n), np.zeros(n), np.zeros(n)
    out = {}  # own pod -> {callee: slowdown}, degraded links, known to the pod's agent once it has scored
    agent, outbox, queue, seq = {}, {}, [], [0]
    cost = dict(agent_messages=0, agent_entries=0, report_messages=0, pushes=0, restarts=0, shifts=0, wake_messages=0)
    aggregator, first_update, last_update = {}, None, None
    asked = set()  # wake 'collector': agents the aggregator has sent an onset to
    order = {"alarm": 0, "deliver": 1, "wake": 1, "close": 2}

    def event(t, kind, *payload):
        seq[0] += 1
        heapq.heappush(queue, (t, order[kind], seq[0], kind, payload))

    def schedule(g, t, to_score):
        """Agent g scores now when the window of its onset is closed, otherwise at the close of that window."""
        tc = close(agent[g]["onset"])
        if tc <= t + TOL:
            to_score.add(g)
        else:
            agent[g]["ver"] += 1
            event(tc, "close", g, agent[g]["ver"])

    def put(g, v, x):
        box = outbox.setdefault((g, host[v]), {})
        box[v] = box.get(v, 0.0) + x

    def limit(g):
        """Send limit of agent g."""
        if theta == "list":
            own = sorted((settled[i] + pending[i] for i in pods[g]), reverse=True)
            return own[list_len - 1] if len(own) >= list_len else 0.0
        return theta.get(g, theta_default) if isinstance(theta, dict) else theta

    def score(g):
        a = agent[g]
        evidence, rows, ties = view(g, a["onset"])
        out.update(pair_weights(rows, all_links))
        injected = 0.0
        for u in pods[g]:
            tie[u] = ties[u]
            pending[u] += evidence[u]
            injected += evidence[u]
        own_links = link_evidence(g, a["onset"]) if blame == "forecast" else None
        for u in pods[g]:
            for v, w in out.get(u, {}).items():
                if blame == "forecast":  # the caller's link evidence in place of ln(weight)
                    b = own_links[u] if w > 1.0 else 0.0
                else:
                    b = {"log": math.log(w), "one": 1.0, "none": 0.0}[blame] if w > 1.0 else 0.0
                pending[u] += b  # blame, to both ends
                injected += b
                if host[v] == g:
                    pending[v] += b
                    injected += b
                else:
                    put(g, v, b)
        a["eps"] = eps_rel * injected if injected > 0 else a["msg_eps"]
        a["scored"] = True

    def work(g):
        a = agent[g]
        if a["eps"] is None:  # no start score: the stop value of the first message it got
            a["eps"] = a["msg_eps"]
        if a["eps"] is None:
            return
        while True:
            u = max(pods[g], key=lambda i: pending[i])
            if pending[u] <= a["eps"]:
                return
            m, pending[u] = pending[u], 0.0
            settled[u] += m
            cost["pushes"] += 1
            targets = out.get(u, {})
            total = sum(targets.values()) if shares == "weight" else len(targets)
            for v, w in targets.items():
                amount = alpha * m * (w if shares == "weight" else 1.0) / total
                if host[v] == g:
                    pending[v] += amount
                else:
                    put(g, v, amount)

    def new_agent(g, onset, own, asked=False):
        agent[g] = dict(onset=onset, scored=False, eps=None, msg_eps=None, own=own, ver=0, report=None, asked=asked)

    def signal(h, onset, t, to_score, asked=False):
        """Agent h gets an onset from outside: it starts, or, while it waits, takes over an earlier onset."""
        if h not in agent:
            new_agent(h, onset, False, asked)
            schedule(h, t, to_score)
        elif not agent[h]["scored"] and earliest and onset < agent[h]["onset"]:
            agent[h]["onset"] = onset
            cost["shifts"] += 1
            schedule(h, t, to_score)

    for g, (t, onset) in alarms.items():
        event(t, "alarm", g, onset)
    while queue:
        t = queue[0][0]
        batch = []
        while queue and queue[0][0] <= t + TOL:
            batch.append(heapq.heappop(queue))
        to_score, to_work = set(), set()
        for _, _, _, kind, payload in batch:  # own alarms first, then deliveries in send order, then window closes
            if kind == "alarm":
                g, onset = payload
                if g not in agent:
                    new_agent(g, onset, True)
                    schedule(g, t, to_score)
                # an agent that is already waiting or scored ignores its own later alarm (one incident per agent)
            elif kind == "deliver":
                g, h, items, onset, eps = payload
                for v, x in items.items():
                    pending[v] += x
                signal(h, onset, t, to_score)
                if agent[h]["msg_eps"] is None:
                    agent[h]["msg_eps"] = eps
                if agent[h]["scored"]:
                    to_work.add(h)
            elif kind == "wake":
                h, onset = payload
                signal(h, onset, t, to_score, asked=wake in ("collector", "all"))
            else:
                g, ver = payload
                if not agent[g]["scored"] and agent[g]["ver"] == ver:
                    to_score.add(g)
        for g in sorted(to_score):
            if not agent[g]["scored"]:
                score(g)
                to_work.add(g)
                if wake == "links":
                    for h in sorted(neighbours(g, agent[g]["onset"])):
                        cost["wake_messages"] += 1
                        event(t + d, "wake", h, agent[g]["onset"])
        for g in sorted(to_work):
            work(g)
        for (g, h), box in outbox.items():  # send what is above the threshold; the rest stays in the outbox
            if g not in to_work:
                continue
            items = {v: x for v, x in box.items() if x > limit(g)}
            if not items:
                continue
            for v in items:
                del box[v]
            cost["agent_messages"] += 1
            cost["agent_entries"] += len(items)
            event(t + d, "deliver", g, h, items, agent[g]["onset"], agent[g]["eps"])
        reporters = []  # agents with their first report in this batch that the aggregator did not start
        for g in sorted(agent):  # report when the own list changed
            if not agent[g]["scored"]:
                continue
            y = {i: settled[i] + pending[i] for i in pods[g]}
            report = tuple((i, y[i]) for i in sorted(pods[g], key=lambda i: (-y[i], -tie[i], i))[:list_len])
            if report != agent[g]["report"]:
                if agent[g]["report"] is None and not agent[g]["asked"]:
                    reporters.append(g)
                agent[g]["report"] = report
                aggregator[g] = report
                last_update = t + d
                first_update = t + d if first_update is None else first_update
                cost["report_messages"] += 1
        if wake in ("collector", "all"):  # the report arrives at t + d, the aggregator's message at t + 2 d
            for g in reporters:
                others = neighbours(g, agent[g]["onset"]) if wake == "collector" else set(pods)  # 'all': every agent
                for h in sorted(others - set(aggregator) - asked):
                    asked.add(h)
                    cost["wake_messages"] += 1
                    event(t + 2 * d, "wake", h, agent[g]["onset"])
    items = [x for r in aggregator.values() for x in r]
    ranking = [i for i, _ in sorted(items, key=lambda x: (-x[1], -tie[x[0]], x[0]))]
    return dict(ranking=ranking, verdict=host[ranking[0]] if ranking else None, active=len(agent),
                starters=sum(a["own"] for a in agent.values()), starter_of={g: a["own"] for g, a in agent.items()},
                onset_of={g: a["onset"] for g, a in agent.items()}, t_first=first_update, t_last=last_update,
                time_to_answer=last_update - (first_update - d), cost=cost, scores=settled + pending,
                held=sum(sum(b.values()) for b in outbox.values()))


# --- The method in the main code (model/client.py): Method v5, and the one-hop rule of method v4 as an ablation ---------


DROP_MIN_CALLS = 10  # call-drop edges: a link needs this many calls in the window before


def link_slowdowns(table, start, length, errors=False, drop=None):
    """{(caller, callee): slowdown} = mean latency in [start, start + length) / 95th percentile in [start - length,
    start) (seconds from the fault). Calls of all kinds of one pair are pooled; a link needs calls in both windows.
    errors (a study option): the weight is the larger of the slowdown and 1 + the rise of the failed share (column
    err) from the first window to the second; a link whose calls have no error record keeps its slowdown.
    drop (a study option, e.g. 0.9): a link whose calls per second fall by more than this share gets at least the
    weight 1 + the share of the fall, also without calls in the second window (rows of the table count as calls)."""
    w = table[(table["t"] >= start - length) & (table["t"] < start + length)]
    if drop is not None and len(table):  # seconds of each window that the table covers
        span_before = start - max(start - length, float(table["t"].min()))
        span_after = min(start + length, float(table["t"].max())) - start
    out = {}
    for (c, v), g in w.groupby(["caller", "callee"], sort=True):
        before = g.loc[g["t"] < start, "lat"].to_numpy(float)
        after = g.loc[g["t"] >= start, "lat"].to_numpy(float)
        if len(before) and len(after):
            p95 = float(np.quantile(before, 0.95))
            if p95 <= 0:
                raise ValueError(f"link {c} -> {v}: 95th percentile of the baseline latency is {p95}")
            out[(c, v)] = float(after.mean()) / p95
            if errors:
                failed_before, failed_after = g.loc[g["t"] < start, "err"].mean(), g.loc[g["t"] >= start, "err"].mean()
                if not (np.isnan(failed_before) or np.isnan(failed_after)):
                    out[(c, v)] = max(out[(c, v)], 1.0 + failed_after - failed_before)
        if drop is not None and len(before) >= DROP_MIN_CALLS and span_before > 0 and span_after > 0:
            fall = 1.0 - (len(after) / span_after) / (len(before) / span_before)
            if fall > drop:
                out[(c, v)] = max(out[(c, v)], 1.0 + fall) if (c, v) in out else 1.0 + fall
    return out


def agent_rca(names, host, z, pod_alarm, link_alarm, onset_gt, L, lead, warmup, table, sec, mode, alpha, eps_rel, hops, d,
              list_len, protocol="onehop", theta=None, earliest=True, theta_default=None, wake=None, errors=False,
              blame="log", shares="weight", all_links=False, drop=None, link_z=None):
    """One fault with the agent protocol. link_z [T, n]: link z-scores of the pods, for blame 'forecast' only.
    protocol 'threshold': Method v5 (METHOD_v5.md Sections 3 to 5), see
    agent_rca_threshold; `hops` is not used. protocol 'onehop': the earlier one-hop rule (method v4, ablation); `theta`,
    `theta_default` and `earliest` are not used; `wake` is a study option of the threshold protocol only (see
    simulate_threshold), and so are `blame` and `shares`; `errors` is the study option of link_slowdowns. names/host [n]: candidate pods and their agents;
    z [T, n]: forecaster evidence z-scores; pod_alarm [T, n] bool; link_alarm {agent: [T] bool}; table: link calls
    between candidate pods; sec(step) -> seconds from the fault. An agent alarms on an own pod alarm or its link alarm.
    Starts: 'triggered' = each agent at its own first alarm at or after the fault, window onset `lead` steps before it;
    'oracle' = every agent with an own alarm in [fault, fault + L), window at the fault. Returns the simulate_forward
    or simulate_threshold output (ranking as pod names), or None when no agent starts."""
    if protocol == "threshold":
        return agent_rca_threshold(names, host, z, pod_alarm, link_alarm, onset_gt, L, lead, warmup, table, sec, mode,
                                   alpha, eps_rel, theta, d, list_len, earliest, theta_default, wake, errors, blame, shares,
                                   all_links, drop, link_z)
    if protocol != "onehop":
        raise ValueError(f"agent protocol {protocol!r} is not known (threshold or onehop)")
    if wake is not None or blame != "log" or shares != "weight" or all_links or drop is not None or link_z is not None:
        raise ValueError("wake, blame, shares, all_links, drop and link_z are options of the threshold protocol only")
    pods = {}
    for i, h in enumerate(host):
        pods.setdefault(h, []).append(i)
    onset = {}
    for h, own in pods.items():
        alarm = pod_alarm[:, own].any(axis=1) | link_alarm.get(h, False)
        if mode == "oracle":
            if alarm[onset_gt:onset_gt + L].any():
                onset[h] = onset_gt
        else:
            hit = np.nonzero(alarm[onset_gt:])[0]
            if len(hit):
                onset[h] = max(warmup, onset_gt + int(hit[0]) - lead)
    if not onset:
        return None
    starts = {h: (sec(o + L), o) for h, o in onset.items()}  # an agent starts when its incident window closes
    idx = {n: i for i, n in enumerate(names)}
    cache = {}

    def window(o):
        """(mean z [n], link rows (caller, callee, slowdown)) of the incident window starting at step o."""
        if o not in cache:
            slow = link_slowdowns(table, sec(o), sec(o + L) - sec(o), errors)
            cache[o] = (z[o:o + L].mean(axis=0), [(idx[c], idx[v], s) for (c, v), s in slow.items()])
        return cache[o]

    def view(h, o):
        zbar, rows = window(o)
        return {i: max(zbar[i], 0.0) for i in pods[h]}, [r for r in rows if host[r[0]] == h]

    # ties: each pod's mean z over its own agent's window; pods of agents that never start: the earliest window
    tie = window(min(onset.values()))[0].copy()
    for h, o in onset.items():
        tie[pods[h]] = window(o)[0][pods[h]]
    out = simulate_forward(host, tie, view, starts, alpha, 1.0, 1.0, eps_rel, hops, d, list_len)  # blame ln(slowdown)
    out["ranking"] = [names[i] for i in out["ranking"]]
    out["starters_onset"] = onset
    return out


def agent_rca_threshold(names, host, z, pod_alarm, link_alarm, onset_gt, L, lead, warmup, table, sec, mode, alpha, eps_rel,
                        theta, d, list_len, earliest=True, theta_default=None, wake=None, errors=False, blame="log",
                        shares="weight", all_links=False, drop=None, link_z=None):
    """One fault with the agent protocol of Method v5 (METHOD_v5.md). Inputs as agent_rca; theta, theta_default: send
    limit as in simulate_threshold. The alarm of step a is known at the end of that step, sec(a + 1); a window with
    onset o is closed at sec(o + L). Returns the simulate_threshold output (ranking as pod names), or None when no
    agent alarms."""
    if theta is None:
        raise ValueError("the threshold protocol needs theta (agent_send_threshold)")
    pods = {}
    for i, h in enumerate(host):
        pods.setdefault(h, []).append(i)
    alarms = {}
    for h, own in pods.items():
        alarm = pod_alarm[:, own].any(axis=1) | link_alarm.get(h, False)
        if mode == "oracle":
            hit = np.nonzero(alarm[onset_gt:onset_gt + L])[0]
            if len(hit):
                alarms[h] = (sec(onset_gt + int(hit[0]) + 1), onset_gt)
        else:
            hit = np.nonzero(alarm[onset_gt:])[0]
            if len(hit):
                a = onset_gt + int(hit[0])
                alarms[h] = (sec(a + 1), max(warmup, a - lead))
    if not alarms:
        return None
    idx = {n: i for i, n in enumerate(names)}
    cache = {}

    def window(o):
        """(mean z [n], link rows (caller, callee, slowdown)) of the incident window starting at step o."""
        if o not in cache:
            slow = link_slowdowns(table, sec(o), sec(o + L) - sec(o), errors, drop)
            cache[o] = (z[o:o + L].mean(axis=0), [(idx[c], idx[v], s) for (c, v), s in slow.items()])
        return cache[o]

    def view(h, o):
        zbar, rows = window(o)
        return ({i: max(zbar[i], 0.0) for i in pods[h]}, [r for r in rows if host[r[0]] == h],
                {i: zbar[i] for i in pods[h]})

    def neighbours(h, o):
        """Agents with a pod on a link with a pod of agent h, either direction (links with calls in both windows)."""
        rows = window(o)[1]
        return ({host[v] for c, v, _ in rows if host[c] == h} | {host[c] for c, v, _ in rows if host[v] == h}) - {h}

    def link_evidence(h, o):
        """{own pod: mean link z-score over the window, floored at 0}, as the pod evidence (blame 'forecast')."""
        lbar = link_z[o:o + L].mean(axis=0)
        return {i: max(lbar[i], 0.0) for i in pods[h]}

    if blame == "forecast" and link_z is None:
        raise ValueError("blame 'forecast' needs link_z, the link z-scores of the pods")
    out = simulate_threshold(host, view, alarms, lambda o: sec(o + L), alpha, eps_rel, theta, d, list_len, earliest,
                             theta_default, wake, neighbours, blame, shares, all_links, link_evidence)
    out["ranking"] = [names[i] for i in out["ranking"]]
    out["starters_onset"] = {h: o for h, (_, o) in alarms.items()}
    return out


# --- Send limit fitted on fault-free data (temp/agent_replace/REPORT_send_limit.md Section 1.1) ------------------------


def fault_free_outbox(names, host, z, table, sec, onset, alpha, eps_rel, errors=False, drop=None):
    """{agent: largest outbox sum} of one calibration run before its fault. The steps [0, onset) are split in two
    halves: the first is the baseline, the second plays the incident window. Every agent scores and pushes on its own
    (pod evidence, blame, push) and nothing is delivered. An agent with an empty outbox gets 0. Inputs as agent_rca."""
    o = onset // 2
    idx = {n: i for i, n in enumerate(names)}
    slow = link_slowdowns(table, sec(o), sec(onset) - sec(o), errors, drop)
    out = pair_weights([(idx[c], idx[v], s) for (c, v), s in slow.items()])
    ev = np.maximum(z[o:onset].mean(axis=0), 0.0)
    pods = {}
    for i, g in enumerate(host):
        pods.setdefault(g, []).append(i)
    largest = {}
    for g, own in pods.items():
        pending = {u: float(ev[u]) for u in own}
        box, injected = {}, sum(pending.values())
        for u in own:
            for v, w in out.get(u, {}).items():
                b = math.log(w)  # blame ln(slowdown), to both ends
                pending[u] += b
                injected += b
                if host[v] == g:
                    pending[v] += b
                    injected += b
                else:
                    box[v] = box.get(v, 0.0) + b
        eps = eps_rel * injected
        while injected > 0:
            u = max(own, key=lambda i: pending[i])
            if pending[u] <= eps:
                break
            m, pending[u] = pending[u], 0.0
            targets = out.get(u, {})
            total = sum(targets.values())
            for v, w in targets.items():
                amount = alpha * m * w / total
                if host[v] == g:
                    pending[v] += amount
                else:
                    box[v] = box.get(v, 0.0) + amount
        largest[g] = max(box.values()) if box else 0.0
    return largest


def fit_send_limits(values, quantile):
    """values {agent: [largest outbox sum per calibration run]} -> ({agent: quantile of its values}, quantile of the
    values of all agents together, the limit of an agent without values)."""
    if not values:
        raise ValueError("no fault-free values to fit the send limits on")
    pooled = np.concatenate([np.asarray(v, float) for v in values.values()])
    return {g: float(np.quantile(v, quantile)) for g, v in values.items()}, float(np.quantile(pooled, quantile))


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
