"""Re-score a saved node_loss_map_*.h5 with the per-run z-score pipeline.

The HDF5 files written by RCAClient.evaluate carry the raw per-step forecast
error of every node (`per_step_nll`), so detection and root-cause ranking can
be re-evaluated offline without retraining — this reproduces exactly what
evaluate() computes (model/scoring.py) for any set of scoring parameters.

Usage:
    python scripts/rescore_node_loss_map.py <file.h5> [--config configs/default.yaml]
        [--warmup_steps N] [--z_thresh X] [--persist_k K] [--node_alarm_count N]
        [--rca_window N] [--rca_pre_trigger_sec S] [--z_std_floor F]
        [--sweep]   # additionally sweep z_thresh and print a detection curve
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from prettytable import PrettyTable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.client import balance_sample_labels, compute_classification_stats  # noqa: E402
from model.scoring import detect, first_true, rank_nodes, step_alarms, zscore_hist  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

SCORING_KEYS = [
    "warmup_steps",
    "z_std_floor",
    "z_thresh",
    "persist_k",
    "node_alarm_count",
    "rca_window",
    "rca_pre_trigger_sec",
    "input_freq",
]


def load_samples(path):
    """Yield one dict per sample with everything the scoring needs."""
    f = h5py.File(path, "r")
    registry = json.loads(f.attrs["node_registry"])
    horizon = int(f.attrs["horizon"])
    for fault_type in f.keys():
        for key in f[fault_type].keys():
            g = f[fault_type][key]
            err = torch.from_numpy(g["per_step_nll"][:]).float()
            T_full = g["input_data"].shape[0]
            window = T_full - err.shape[0] - (horizon - 1)
            node_info = json.loads(g.attrs["node_info"])
            present = torch.tensor([n in node_info for n in registry])
            yield {
                "id": f"{fault_type}/{key}",
                "fault_type": fault_type,
                "run": str(g.attrs["run"]),
                "root_cause": str(g.attrs["root_cause"]),
                "err": err,
                "present": present,
                "node_info": node_info,
                "onset_gt": int(g.attrs["t_fault"]) - window,
                "window": window,
                "registry": registry,
            }


def score_sample(s, p):
    warmup = int(p["warmup_steps"])
    if s["onset_gt"] <= warmup:
        raise ValueError(
            f"{s['id']}: warmup_steps={warmup} reaches the fault (onset {s['onset_gt']})"
        )
    z_log = zscore_hist(s["err"], warmup, s["present"], log=True, std_floor=p["z_std_floor"])
    z_raw = zscore_hist(s["err"], warmup, s["present"], log=False, std_floor=p["z_std_floor"])
    service = torch.tensor(
        [bool(s["node_info"][name][1]) if name in s["node_info"] else False for name in s["registry"]]
    )
    # Same as RCAClient.evaluate: per-step predictions (z > z_thresh) for the
    # timestep metrics; the alarm fires after persist_k consecutive hot steps,
    # and its first firing at or after injection is the detection and the
    # triggered-RCA onset. Earlier firings are false alarms.
    step_pred, _ = step_alarms(
        z_log, warmup, p["z_thresh"], s["present"], service, p["node_alarm_count"]
    )
    trigger, _ = detect(
        z_log, warmup, p["z_thresh"], p["persist_k"], s["present"], service,
        p["node_alarm_count"], latch_broadcasts=False,
    )
    first_alarm = first_true(trigger)
    post_alarm = first_true(trigger, s["onset_gt"])
    pre = step_pred[warmup : s["onset_gt"]]

    def hits(onset):
        order, _, _ = rank_nodes(z_raw, onset, int(p["rca_window"]), s["present"])
        names = [s["registry"][i] for i in order.tolist()]
        # RCAEval per-case hits at k = 1..5; Avg@5 is their mean.
        return [1.0 if s["root_cause"] in names[:k] else 0.0 for k in range(1, 6)]

    oracle = hits(s["onset_gt"])
    lead = int(np.ceil(float(p["rca_pre_trigger_sec"]) / freq_to_seconds(p["input_freq"])))
    # Triggered RCA exists only for detected faults (None otherwise).
    trig = hits(max(warmup, post_alarm - lead)) if post_alarm is not None else None
    T = step_pred.shape[0]
    y_true, y_pred = balance_sample_labels(
        (torch.arange(T) >= s["onset_gt"]).long().tolist(),
        step_pred.long().tolist(),
        warmup,
        s["onset_gt"],
    )
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "detected": post_alarm is not None,
        "delay": (post_alarm - s["onset_gt"]) if post_alarm is not None else None,
        "fa_rate": float(pre.float().mean()) if pre.numel() else 0.0,
        "fa_before": first_alarm is not None and first_alarm < s["onset_gt"],
        "oracle": oracle,
        "trig": trig,
    }


def summarize(results, title):
    by = defaultdict(list)
    for ft, r in results:
        by[ft].append(r)
    t = PrettyTable()
    t.field_names = [
        "Fault", "n", "MCC", "F1", "Prec", "Rec", "Det", "FA rate", "FA before", "Delay",
        "AC@1", "AC@3", "AC@5", "Avg@5", "AC@1 trig", "AC@3 trig", "AC@5 trig", "Avg@5 trig",
    ]

    def row(name, rs):
        y_true = [v for r in rs for v in r["y_true"]]
        y_pred = [v for r in rs for v in r["y_pred"]]
        _, _, _, _, mcc, prec, rec, f1 = compute_classification_stats(y_true, y_pred)
        det = np.mean([r["detected"] for r in rs])
        fa = np.mean([r["fa_rate"] for r in rs])
        fab = np.mean([r["fa_before"] for r in rs])
        delays = [r["delay"] for r in rs if r["delay"] is not None]
        dl = np.mean(delays) if delays else float("nan")
        o = np.mean([r["oracle"] for r in rs], axis=0)
        trig_rows = [r["trig"] for r in rs if r["trig"] is not None]
        if trig_rows:
            tr = np.mean(trig_rows, axis=0)
            trig_cells = [*(f"{tr[k]:.2f}" for k in (0, 2, 4)), f"{tr.mean():.2f}"]
        else:
            trig_cells = ["-"] * 4
        t.add_row([
            name, len(rs), f"{mcc:.3f}", f"{f1:.3f}", f"{prec:.3f}", f"{rec:.3f}",
            f"{det:.2f}", f"{fa:.3f}", f"{fab:.2f}", f"{dl:.0f}",
            *(f"{o[k]:.2f}" for k in (0, 2, 4)), f"{o.mean():.2f}",
            *trig_cells,
        ])

    for ft in sorted(by):
        row(ft, by[ft])
    row("ALL", [r for rs in by.values() for r in rs])
    print(f"\n{title}\n{t}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5", type=str)
    ap.add_argument("--config", default="configs/default.yaml")
    for k in SCORING_KEYS:
        ap.add_argument(f"--{k}", type=str, default=None)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()

    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    p = {}
    for k in SCORING_KEYS:
        v = getattr(a, k)
        if v is None:
            if k not in cfg:
                raise ValueError(f"{k} missing from {a.config} and not given on the CLI")
            v = cfg[k]
        if k == "input_freq":
            p[k] = v
        elif k in ("warmup_steps", "persist_k", "node_alarm_count", "rca_window"):
            p[k] = int(v)
        else:
            p[k] = float(v)

    samples = list(load_samples(a.h5))
    print(f"{a.h5}: {len(samples)} samples, {len(samples[0]['registry'])} registry nodes, "
          f"window={samples[0]['window']}")
    print("scoring params:", p)
    results = [(s["fault_type"], score_sample(s, p)) for s in samples]
    summarize(results, f"Per-run z-score pipeline ({Path(a.h5).name})")

    if a.sweep:
        t = PrettyTable()
        t.field_names = ["z_thresh", "Det", "FA rate", "Delay", "Avg@5 trig"]
        for thr in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0):
            q = dict(p, z_thresh=thr)
            rs = [score_sample(s, q) for s in samples]
            delays = [r["delay"] for r in rs if r["delay"] is not None]
            t.add_row([
                thr,
                f"{np.mean([r['detected'] for r in rs]):.2f}",
                f"{np.mean([r['fa_rate'] for r in rs]):.3f}",
                f"{np.mean(delays) if delays else float('nan'):.0f}",
                (f"{np.mean([np.mean(r['trig']) for r in rs if r['trig'] is not None]):.2f}"
                 if any(r["trig"] is not None for r in rs) else "-"),
            ])
        print(f"\nThreshold sweep\n{t}")


if __name__ == "__main__":
    main()
