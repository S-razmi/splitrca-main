"""Synthetic faults for the agent stress test (scripts/agent_stress_test.py, Part A).

A world is one cluster with one fault: applications that are trees of calls, link latencies, pod evidence and the random
draws behind the alarms. It does not depend on where the pods are placed. Pods are the integers 0..n-1; every pod but the
entry pods has exactly one caller, so the related pods of a fault are exactly one chain of calls.
"""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def layer_sizes(size, depth, fanout):
    """Pods per layer of one application: proportional to fanout^layer, at least 1 each, `size` in total."""
    w = float(fanout) ** np.arange(depth)
    sizes = np.maximum(1, np.round(size * w / w.sum())).astype(int)
    sizes[-1] += size - sizes.sum()
    if sizes[-1] < 1:
        raise ValueError(f"an application of {size} pods cannot have {depth} layers")
    return sizes


def response_time(own, parent, layer):
    """[n] response time of every pod: its own time plus the response times of its callees (called one after another)."""
    resp = own.copy()
    for l in range(int(layer.max()), 0, -1):
        pods = np.nonzero(layer == l)[0]
        np.add.at(resp, parent[pods], resp[pods])
    return resp


def make_world(n, growth, w, L, rng):
    """One cluster with one fault. w: the `world` block of configs/agent_stress.yaml; L: incident window in steps.
    The fault starts at step w['normal_steps'] and lasts to the end. Returns a dict, see the last lines."""
    if growth == "apps":
        if n % w["app_size"]:
            raise ValueError(f"growth apps: {n} pods is not a multiple of app_size {w['app_size']}")
        app_sizes = [w["app_size"]] * (n // w["app_size"])
    elif growth == "one_app":
        app_sizes = [n]
    else:
        raise ValueError(f"growth must be 'apps' or 'one_app', got {growth!r}")
    m = int(w["chain_len"])
    if not 3 <= m <= w["depth"]:
        raise ValueError(f"chain_len must be between 3 and depth {w['depth']}, got {m}")

    # call trees: every pod of a layer is called by one random pod of the layer above
    parent, layer, first = np.full(n, -1), np.zeros(n, dtype=int), 0
    for size in app_sizes:
        above = None
        for l, s in enumerate(layer_sizes(size, int(w["depth"]), w["fanout"])):
            pods = np.arange(first, first + s)
            layer[pods] = l
            if above is not None:
                parent[pods] = rng.choice(above, size=s)
            above, first = pods, first + s

    # the faulty pod sits chain_len - 1 calls below an entry pod; chain[0] is the entry pod, chain[-1] the faulty pod
    root = int(rng.choice(np.nonzero(layer == m - 1)[0]))
    chain = [root]
    while parent[chain[0]] >= 0:
        chain.insert(0, int(parent[chain[0]]))

    onset, T = int(w["normal_steps"]), int(w["normal_steps"]) + L + int(w["tail_steps"])
    own = np.exp(w["own_time_spread"] * rng.standard_normal(n))
    slow = own.copy()
    slow[root] *= w["slow_factor"]
    resp_pre, resp_post = response_time(own, parent, layer), response_time(slow, parent, layer)

    # one latency value per link and step: the callee's response time times log-normal noise
    callee = np.nonzero(parent >= 0)[0]
    caller = parent[callee]
    lat = np.exp(w["lat_noise"] * rng.standard_normal((len(callee), T)))
    lat[:, :onset] *= resp_pre[callee][:, None]
    lat[:, onset:] *= resp_post[callee][:, None]
    link_of = np.full(n, -1)
    link_of[callee] = np.arange(len(callee))

    # pod evidence without the fault: autocorrelated noise with unit spread
    rho = w["z_autocorr"]
    z = np.empty((T, n), dtype=np.float32)
    z[0] = rng.standard_normal(n)
    for t in range(1, T):
        z[t] = rho * z[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)

    return dict(
        n=n, T=T, onset=onset, parent=parent, layer=layer, chain=chain, root=root, caller=caller, callee=callee,
        chain_links=[int(link_of[p]) for p in chain[1:]],  # link i is chain[i] -> chain[i + 1]
        lat=lat, flat_factor=resp_pre / resp_post,  # lat * flat_factor[callee]: the latency without the fault
        z_noise=z,
        # random draws behind the alarms (the same for every placement and failure code)
        u_pod=rng.random(n), delay_pod=rng.integers(0, 10 ** 6, n), false_start=rng.random(n),
        u_link=rng.random(m - 1), delay_link=rng.integers(0, 10 ** 6, m - 1),
    )


def evidence(world, w, root_evidence):
    """[T, n] pod evidence z: the noise, plus root_evidence on the faulty pod and caller_evidence * caller_decay^(h-1)
    on its caller h calls up the chain, from the fault on."""
    z, chain, onset = world["z_noise"].copy(), world["chain"], world["onset"]
    z[onset:, chain[-1]] += root_evidence
    for h in range(1, len(chain)):
        z[onset:, chain[-1 - h]] += w["caller_evidence"] * w["caller_decay"] ** (h - 1)
    return z


def slowdowns(lat, L, first, last):
    """[links, last - first + 1] slowdown of every link for the window starts o in [first, last]: mean of steps
    [o, o + L) over the 95th percentile of steps [o - L, o), as model/agent_protocol.py link_slowdowns."""
    E, T = lat.shape
    o = np.arange(first, last + 1)
    end = np.minimum(o + L, T)
    cs = np.concatenate([np.zeros((E, 1)), np.cumsum(lat, axis=1)], axis=1)
    ratio = (cs[:, end] - cs[:, o]) / (end - o)
    for a in range(0, E, 2000):  # in blocks, to bound the memory
        before = sliding_window_view(lat[a:a + 2000], L, axis=1)[:, o - L]
        ratio[a:a + 2000] /= np.quantile(before, 0.95, axis=2)
    return ratio


def link_table(world, links, sec, flat=None, no_calls=None):
    """Link call table (t, caller, callee, lat) of the links `links`, one row per link and step. flat: a link whose
    latency stays as without the fault; no_calls: a link without rows from the fault on."""
    T, onset = world["T"], world["onset"]
    lat = world["lat"][links].copy()
    shown = np.ones(lat.shape, dtype=bool)
    if flat is not None:
        lat[links.index(flat), onset:] *= world["flat_factor"][world["callee"][flat]]
    if no_calls is not None:
        shown[links.index(no_calls), onset:] = False
    keep = shown.ravel()
    t = np.tile(np.array([sec(j) for j in range(T)], dtype=float), len(links))
    return pd.DataFrame({
        "t": t[keep], "caller": np.repeat(world["caller"][links], T)[keep],
        "callee": np.repeat(world["callee"][links], T)[keep], "lat": lat.ravel()[keep],
    })


def place(n, agents, chain, kind, k, rng):
    """[n] agent of every pod. All pods are dealt evenly at random; then the chain is put on k agents: 'blocks' cuts it
    into k blocks along the chain, 'alt' deals its pods out in turn. Agent sizes differ from even by at most len(chain)."""
    host = rng.permutation(n) % agents
    target = rng.choice(agents, size=k, replace=False)
    m = len(chain)
    if kind == "blocks":
        which = np.concatenate([np.full(len(b), i) for i, b in enumerate(np.array_split(np.arange(m), k))])
    elif kind == "alt":
        which = np.arange(m) % k
    else:
        raise ValueError(f"placement kind must be 'blocks' or 'alt', got {kind!r}")
    host[chain] = target[which]
    return host
