"""Real faults for the agent stress test (scripts/agent_stress_test.py, Part B).

The agent view of a recorded run is rebuilt from the saved forecaster output of one fold (node_loss_map_<dataset>_<split>.h5:
pod evidence and alarm scores) and the run's link table, as model/client.py builds it. The pod-to-agent map is a free
input, and a forced failure changes the alarms, the evidence or the link table around the true faulty pod.
"""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from model.agent_protocol import fault_free_outbox, fit_send_limits
from model.link_score import (HOST_SIGNALS, agent_link_alarm, agent_link_stat, fit_link_limits, host_stats,
                              read_link_table)
from model.scoring import fit_local_threshold, fit_spot, node_alarms, spot_peaks, spot_stream
from preprocess.misc import calibration_indices
from utils.utils import freq_to_seconds

# what makes a link count, as (errors, drop) of link_slowdowns: its slowdown; or a rise of its failed share; or a fall
# of its calls per second by more than 90%
EDGE_RULES = {"latency": (False, None), "errors": (True, None), "errors+calls": (True, 0.9)}
FAILURES = ["natural", "root_agent_silent", "root_and_callers_silent", "root_links_flat", "root_agent_silent_links_flat",
            "root_no_evidence"]


def run_index(h5_file):
    """{loader index: (fault type, key)} of one saved file."""
    with h5py.File(h5_file, "r") as f:
        return {int(k): (ft, k) for ft in f for k in f[ft]}


def run_dir(data_dir, ft, run):
    """Folder of one run: <data_dir>/<fault type>/<run>, or <data_dir>/<fault folder>/<run id> when the run is named
    '<fault folder>_<run id>' (MicroCERL)."""
    found = [p for p in (Path(data_dir) / ft / run, Path(data_dir).joinpath(*run.rsplit("_", 1))) if p.is_dir()]
    if len(found) != 1:
        raise FileNotFoundError(f"run {run!r} of fault type {ft!r}: {len(found)} folders found under {data_dir}")
    return found[0]


def load_run(h5_file, ft, key, data_dir, cfg):
    """Everything the agents of one run see, except the pod-to-agent map (as RCAClient.evaluate and _run_links)."""
    with h5py.File(h5_file, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        g = f[ft][key]
        info = json.loads(g.attrs["node_info"])
        nll = g["per_step_nll"][:]
        present = np.array([n in info and bool(np.any(nll[:, i] != 0)) for i, n in enumerate(registry)])
        service = np.array([n in info and bool(info[n][1]) for n in registry])
        r = dict(
            ft=ft, key=key, run=str(g.attrs["run"]), root=str(g.attrs["root_cause"]), t_fault=int(g.attrs["t_fault"]),
            score=torch.from_numpy(g["ad_score_hist"][:]), registry=registry,
            saved_oracle=json.loads(g.attrs["rc_ranking_order"]),
            saved_trig=json.loads(g.attrs["trig_ranking_order"]) if "trig_ranking_order" in g.attrs else None,
        )
        z_full = g["z_rca_hist"][:]
        z_link = g["z_link_hist"][:] if "z_link_hist" in g else None  # link z-scores: runs with call features only
    cand = np.nonzero(present & service)[0]
    step = freq_to_seconds(cfg["input_freq"])
    offset = int(cfg["window_size"]) + int(cfg["horizon"]) - 1 - r["t_fault"]
    r.update(
        monitored=present & service if cfg["ad_service_only"] else present, cand=cand,
        names=[registry[i] for i in cand], z=z_full[:, cand], T=z_full.shape[0],
        z_link=None if z_link is None else z_link[:, cand],
        onset=r["t_fault"] - int(cfg["window_size"]), sec=lambda j: (j + offset) * step,
        dir=run_dir(data_dir, ft, r["run"]),
    )
    placement = json.loads((r["dir"] / "placement.json").read_text())
    r["recorded"] = {n: placement[n][0] for n in r["names"]}
    r["copies"] = [n for n in r["names"] if placement[n][1] == "copies"]
    r["table"] = read_link_table(r["dir"] / cfg["link_table"], r["names"])
    # study options: the failed flag of the link calls (error edges) and every call made by a candidate pod (host monitor)
    calls = pd.read_parquet(r["dir"] / cfg["link_table"], columns=["t", "caller", "callee", "lat", "err"])
    r["table"] = r["table"].assign(err=calls.loc[r["table"].index, "err"])
    r["calls"] = calls[calls["caller"].isin(r["names"])]
    return r


def fit_pod_limits(calib, cfg):
    """Per registry node: None, ('local', limit, k) or ('spot', state), fitted on the calibration runs (as
    RCAClient._detection_threshold with ad_threshold spot)."""
    if cfg["ad_threshold"] != "spot":
        raise ValueError(f"the real-data stress test rebuilds the spot pod alarm only, got ad_threshold {cfg['ad_threshold']!r}")
    warmup, level = int(cfg["warmup_steps"]), float(cfg["ad_spot_level"])
    normal = [(r["score"][warmup:r["onset"]], r["monitored"]) for r in calib]
    fits = []
    for n, name in enumerate(calib[0]["registry"]):
        runs = [sc[:, n] for sc, mon in normal if mon[n]]
        if not runs:
            fits.append(None)
        elif len(spot_peaks(runs, level)[2]) < int(cfg["ad_spot_min_peaks"]):
            fits.append(("local", *fit_local_threshold(runs, float(cfg["ad_node_quantile"]))))
        else:
            fits.append(("spot", fit_spot(runs, level, float(cfg["ad_spot_q"]), name)))
    return fits


def pod_alarms(r, fits, cfg):
    """[T, candidates] bool pod alarm of one run (as RCAClient._run_threshold and scoring.node_alarms)."""
    score, mon, warmup = r["score"], r["monitored"], int(cfg["warmup_steps"])
    T, N = score.shape
    thresh = torch.full((T, N), float("nan"), dtype=score.dtype)
    k = torch.zeros(N, dtype=torch.long)
    for n in np.nonzero(mon)[0]:
        fit = fits[n]
        if fit is None:  # no calibration fit: the quantile rule on this run's warm-up
            thresh[:, n], k[n] = fit_local_threshold([score[:warmup, n]], float(cfg["ad_node_quantile"]))
        elif fit[0] == "local":
            thresh[:, n], k[n] = fit[1], fit[2]
        else:
            thresh[:, n], k[n] = spot_stream(score[:, n], fit[1], warmup, float(cfg["ad_spot_q"])), fit[1]["k"]
    alarm = node_alarms(score.clone(), warmup, thresh, k, torch.from_numpy(mon), cfg["ad_use_persistence"])
    return alarm.numpy()[:, r["cand"]]


def make_placements(registry, names, seed):
    """{placement name: {pod: agent}, or None for the recorded hosts}. 'random<k>': the pods of the dataset dealt at
    random to k agents of equal size; 'each': every pod on its own agent."""
    out = {}
    for name in names:
        if name == "recorded":
            out[name] = None
        elif name == "each":
            out[name] = {p: p for p in registry}
        elif name.startswith("random"):
            k = int(name[len("random"):])
            order = np.random.default_rng([seed, k]).permutation(len(registry))
            out[name] = {registry[p]: f"agent{i % k}" for i, p in enumerate(order)}
        else:
            raise ValueError(f"placement {name!r} is not known (recorded, random<k>, each)")
    return out


def host_of(r, mapping):
    """{pod: agent} of one run under a placement."""
    return r["recorded"] if mapping is None else {n: mapping[n] for n in r["names"]}


def link_stat(r, table, host, cfg):
    return agent_link_stat(table, host, r["T"], r["sec"], freq_to_seconds(cfg["input_freq"]), int(cfg["warmup_steps"]),
                           float(cfg["link_z_floor"]))


def host_stat(r, host, cfg):
    return host_stats(r["calls"], host, r["T"], r["sec"], freq_to_seconds(cfg["input_freq"]), int(cfg["warmup_steps"]),
                      float(cfg["link_z_floor"]))


def forecast_stat(r, host):
    """{'sum' | 'max': {agent: [T]}} link z-scores (forecast error of the call features) of the agent's pods in each
    step: their total, or the largest. Empty for a saved run without link z-scores."""
    if r["z_link"] is None:
        return {}
    cols = {}
    for i, n in enumerate(r["names"]):
        cols.setdefault(host[n], []).append(i)
    return {"sum": {h: r["z_link"][:, c].sum(axis=1).astype(float) for h, c in cols.items()},
            "max": {h: r["z_link"][:, c].max(axis=1).astype(float) for h, c in cols.items()}}


def forecast_alarms(r, host, fits, cfg):
    """{'sum' | 'max': {agent: [T] bool}} alarm on the link z-scores: the agent's value above its limit for its k last
    steps, with the rule of the link alarm (agent_link_alarm)."""
    return {how: agent_link_alarm(stat, fits[how], int(cfg["warmup_steps"]), float(cfg["ad_spot_q"]),
                                  float(cfg["ad_node_quantile"]), cfg["ad_use_persistence"])
            for how, stat in forecast_stat(r, host).items()}


def fit_agent_limits(calib, mapping, cfg):
    """Limits of one placement, fitted on the calibration runs as RCAClient._detection_threshold does: dict(link:
    link-alarm fits {agent: fit}; host: {signal: {agent: fit}} of the host monitor, fitted as the link alarm;
    forecast: {'sum' | 'max': {agent: fit}} of the alarm on the link z-scores, fitted the same way; send:
    {edge rule of EDGE_RULES: ({agent: send limit}, limit of the other agents)})."""
    warmup, quantile = int(cfg["warmup_steps"]), float(cfg["ad_node_quantile"])
    normal = {s: {} for s in ["link"] + HOST_SIGNALS}
    send_normal = {rule: {} for rule in EDGE_RULES}
    for r in calib:
        host = host_of(r, mapping)
        stats = dict(host_stat(r, host, cfg), link=link_stat(r, r["table"], host, cfg),
                     **{f"forecast_{how}": x for how, x in forecast_stat(r, host).items()})
        for s, stat in stats.items():
            for h, x in stat.items():
                x = x[warmup:r["onset"]]
                normal.setdefault(s, {}).setdefault(h, []).append(torch.from_numpy(x[np.isfinite(x)]))
        for rule, (errors, drop) in EDGE_RULES.items():
            largest = fault_free_outbox(r["names"], [host[n] for n in r["names"]], r["z"], r["table"], r["sec"],
                                        r["onset"], float(cfg["agent_alpha"]), float(cfg["agent_eps_rel"]), errors, drop)
            for h, x in largest.items():
                send_normal[rule].setdefault(h, []).append(x)
    fits = {s: fit_link_limits(x, cfg["ad_threshold"], quantile, float(cfg["ad_spot_level"]), float(cfg["ad_spot_q"]),
                               int(cfg["ad_spot_min_peaks"]))[0] for s, x in normal.items()}
    return dict(link=fits["link"], host={s: fits[s] for s in HOST_SIGNALS},
                forecast={s[len("forecast_"):]: f for s, f in fits.items() if s.startswith("forecast_")},
                send={rule: fit_send_limits(x, quantile) for rule, x in send_normal.items()})


def link_alarms(r, table, host, link_fits, cfg):
    """{agent: [T] bool} link alarm of one run (as RCAClient._link_alarm)."""
    return agent_link_alarm(link_stat(r, table, host, cfg), link_fits, int(cfg["warmup_steps"]), float(cfg["ad_spot_q"]),
                            float(cfg["ad_node_quantile"]), cfg["ad_use_persistence"])


def host_alarms(r, host, host_fits, cfg):
    """{signal: {agent: [T] bool}} alarms of the host monitor in one run: a signal above its limit for its k last steps,
    with the rule of the link alarm (agent_link_alarm)."""
    return {s: agent_link_alarm(stat, host_fits[s], int(cfg["warmup_steps"]), float(cfg["ad_spot_q"]),
                                float(cfg["ad_node_quantile"]), cfg["ad_use_persistence"])
            for s, stat in host_stat(r, host, cfg).items()}


def force(code, r, pod_alarm, host):
    """What a forced failure changes in one run: (z, pod alarm, link table, agents that raise no alarm). The callers of
    the faulty pod are the pods with calls into it in this run's link table.
    root_agent_silent: the faulty pod's agent raises no alarm. root_and_callers_silent: nor do the agents of its callers.
    root_links_flat: the links into the faulty pod are taken out of the table, so they have no slowdown and no link alarm.
    root_agent_silent_links_flat: both. root_no_evidence: the faulty pod has no evidence and no pod alarm."""
    if code not in FAILURES:
        raise ValueError(f"unknown failure {code!r}; known: {FAILURES}")
    z, pod_alarm, table, root = r["z"], pod_alarm.copy(), r["table"], r["root"]
    silent = set()
    if code in ("root_agent_silent", "root_and_callers_silent", "root_agent_silent_links_flat"):
        silent.add(host[root])
    if code == "root_and_callers_silent":
        silent |= {host[c] for c in table.loc[table["callee"] == root, "caller"].unique()}
    if code in ("root_links_flat", "root_agent_silent_links_flat"):
        table = table[table["callee"] != root]
    if code == "root_no_evidence":
        i = r["names"].index(root)
        z = z.copy()
        z[:, i] = 0.0
        pod_alarm[:, i] = False
    pod_alarm[:, [host[n] in silent for n in r["names"]]] = False
    return z, pod_alarm, table, silent
