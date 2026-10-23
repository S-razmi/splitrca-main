"""Offline feature importance for AD and RCA on saved node_loss_map files (scoring-time ablation).

The trained models are kept: a variant removes features from the scores that turn the saved
forecast errors into AD and RCA output, as if the node models had never predicted them. Everything
RCAClient.evaluate fits on the calibration runs (score_calibration=calib_set reference, local node
thresholds and persistence, RCA z reference) is refitted per variant. Variants: all features, all
minus one feature, all minus one modality (trace / metric / log). Every eval run of --split (val:
the val runs outside the calibration set; test) is scored with every variant; one CSV row per run and variant.

Usage: python scripts/feature_importance.py --split val --fold 0 [--datasets ...] [--max_cases N]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.client import balance_sample_labels  # noqa: E402
from model.scoring import detect, first_true, fit_local_threshold, mean_scaled_node_score  # noqa: E402
from model.trace_pagerank import (  # noqa: E402
    TracePageRankConfig, mean_node_evidence, personalized_pagerank, trace_adjacency,
)
from preprocess.misc import LOG_FEATURE_PREFIXES, TRACE_FEATURE_PREFIX, calibration_indices  # noqa: E402
from preprocess.trace_edges import build_window_edge_summaries_from_parquet  # noqa: E402
from scripts.onset_perturbation import read_args  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

# Run folder and fold glob per dataset (outputs root, not v2.0). MicroCERL: the q=0.99 run, the
# same ad_node_quantile as the other datasets. RCABENCH: the completed seed123 folds.
RUNS = {
    "RCABENCH": ("outputs/RCABENCH/trace_pagerank/20261021_130742_repeats5_cv3_seed123", "*_seed123_fold*"),
    "RE2-TT": ("outputs/RE2-TT/trace_pagerank/20261021_125034_repeats1_cv3_seed123", "*_fold*"),
    "MICROCERL": ("outputs/MICROCERL-BOOKINFO_MICROCERL-HIPSTER_MICROCERL-SOCKSHOP/trace_pagerank/"
                  "20261021_140033_repeats1_cv3_seed123", "*_fold*"),
}
BASE = "all features"
OUT_DIR = Path("outputs/feature_importance")


def modality(name):
    if name.startswith(TRACE_FEATURE_PREFIX):
        return "trace"
    if name.startswith(LOG_FEATURE_PREFIXES):
        return "log"
    return "metric"


def variants(feature_names, used):
    """{variant: [F] bool keep mask}; single-feature variants only for features some node predicts."""
    F = len(feature_names)
    out = {BASE: torch.ones(F, dtype=torch.bool)}
    for m in ("trace", "metric", "log"):
        out[f"-[{m}]"] = torch.tensor([modality(n) != m for n in feature_names])
    for i, n in enumerate(feature_names):
        if used[i]:
            keep = torch.ones(F, dtype=torch.bool)
            keep[i] = False
            out[f"-{n}"] = keep
    return out


def edge_parquet(dataset, args, g):
    """The run's trace_edges.parquet (sample.artifact_dir in RCAClient)."""
    root = Path(args.processed_dir)
    run, rc, ft = str(g.attrs["run"]), str(g.attrs["root_cause"]), str(g.attrs["fault_type"])
    if dataset == "RCABENCH":
        path = root / "RCABENCH" / "RCABENCH" / ft / run
    elif dataset.startswith("RE2-"):
        path = root / "RE2" / dataset / f"{rc}_{ft}" / run
    elif dataset.startswith("MICROCERL-"):
        folder, num = run.rsplit("_", 1)
        path = root / "MICROCERL" / dataset / folder / num
    else:
        raise ValueError(f"no trace-edge source for dataset {dataset!r}")
    return path / "trace_edges.parquet"


def load_run(g, args, registry, feat_idx):
    """Per-feature squared error [T, N, F] and the masks/labels the scoring needs."""
    W = int(args.window_size)
    seq = torch.from_numpy(g["input_data"][:])
    mu_h = torch.from_numpy(g["mu_h"][:])
    node_info = json.loads(g.attrs["node_info"])
    T, N, F = mu_h.shape
    sq = torch.zeros((T, N, F))
    mask = torch.zeros((N, F), dtype=torch.bool)
    for r, name in enumerate(registry):
        if name not in node_info or not feat_idx[name]:
            continue
        fi = feat_idx[name]
        sq[:, r, fi] = (mu_h[:, r, fi] - seq[W:W + T, node_info[name][0], fi]) ** 2
        mask[r, fi] = True
    trig = int(g.attrs["trig_onset"])
    return {
        "sq": sq, "mask": mask,
        "service": torch.tensor([n in node_info and bool(node_info[n][1]) for n in registry]),
        "onset": int(g.attrs["t_fault"]) - W,
        "t_fault": int(g.attrs["t_fault"]),
        "labels": g["labels"][:].astype(int).tolist(),
        "root_cause": str(g.attrs["root_cause"]),
        "id": f"{g.attrs['fault_type']}/{g.attrs['run']}",
        "stored": {
            "ad_score": torch.from_numpy(g["ad_score_hist"][:]), "step_pred": g["step_pred"][:].astype(bool),
            "z_raw": torch.from_numpy(g["z_raw_hist"][:]),
            "ac": [float(g.attrs[f"ac{k}"]) for k in (1, 3, 5)],
            "trig_onset": None if trig == -1 else trig - W,
        },
    }


def node_scores(run, keep, abs_mu):
    """(present [N], AD score [T, N], node error [T, N]) with only the `keep` features."""
    mask = run["mask"] & keep.unsqueeze(0)
    present = mask.any(dim=1)
    ad = mean_scaled_node_score(run["sq"].sqrt(), mask, abs_mu)
    nll = (run["sq"] * mask).sum(dim=2) / mask.sum(dim=1).clamp_min(1)
    return present, ad, nll


def fit_variant(calib, keep, abs_mu, args, N):
    """Refit on the calibration runs: node thresholds/persistence and node-error mean/std."""
    warmup = int(args.warmup_steps)
    normal = {n: [] for n in range(N)}
    nll_sum, nll_sq, cnt = torch.zeros(N), torch.zeros(N), torch.zeros(N)
    parts = []
    for r in calib:
        present, ad, nll = node_scores(r, keep, abs_mu)
        mon = present & r["service"] if args.ad_service_only else present
        for n in torch.nonzero(mon).flatten().tolist():
            normal[n].append(ad[warmup:r["onset"], n])
        parts.append((nll[:r["onset"]], present))
    thresh, k = torch.full((N,), float("nan")), torch.zeros(N, dtype=torch.long)
    for n, runs in normal.items():
        if runs:
            thresh[n], k[n] = fit_local_threshold(runs, float(args.ad_node_quantile))
    # Same masked mean / unbiased std as RCAClient._fit_calib_reference.
    for nll, present in parts:
        nll_sum += (nll * present.float().unsqueeze(0)).sum(dim=0)
        cnt += present.float() * nll.shape[0]
    mu = nll_sum / cnt.clamp_min(1)
    for nll, present in parts:
        nll_sq += (((nll - mu) ** 2) * present.float().unsqueeze(0)).sum(dim=0)
    sd = (nll_sq / (cnt - 1).clamp_min(1)).sqrt()
    return {"thresh": thresh, "k": k, "nll_mu": mu, "nll_sd": sd}


def abs_reference(calib):
    """[N, F] mean |error| over the pre-onset steps of the calibration runs (all features)."""
    total = sum((r["sq"][:r["onset"]].sqrt() * r["mask"]).sum(dim=0) for r in calib)
    count = sum(r["mask"].float() * r["onset"] for r in calib)
    return total / count.clamp_min(1)


def rank(z, present, adjacency, onset, cfg, registry):
    """rank_by_trace_pagerank with a precomputed adjacency (it only depends on the edges)."""
    evidence = mean_node_evidence(z, present, onset, cfg.window_steps)
    ranks = personalized_pagerank(adjacency, evidence, present, alpha=cfg.alpha, dangling=cfg.dangling,
                                  max_iter=cfg.max_iter, tolerance=cfg.tolerance)
    order = np.lexsort((-evidence, -np.where(present, ranks, -np.inf)))
    return [registry[i] for i in order]


def hits(ranked, root_cause):
    return [float(root_cause in ranked[:k]) for k in range(1, 6)]


def score_run(r, vars_, fits, abs_mu, args, cfg, registry, parquet, check):
    """One row per variant for eval run r; check=True asserts the baseline reproduces evaluate()."""
    warmup, W = int(args.warmup_steps), int(args.window_size)
    pre_trigger = int(math.ceil(float(args.rca_pre_trigger_sec) / freq_to_seconds(args.input_freq)))
    onset = r["onset"]
    state = {}
    for v, keep in vars_.items():
        present, ad, nll = node_scores(r, keep, abs_mu)
        f = fits[v]
        # k=0 marks a node without calibration fit; persistent_hot treats k=0 as always hot, so give it
        # k=1 (its NaN threshold is never exceeded). Happens when a variant removes all of a node's features.
        trigger, _ = detect(ad, warmup, f["thresh"], f["k"].clamp_min(1), present, r["service"],
                            int(args.node_alarm_count),
                            service_only=args.ad_service_only, use_persistence=args.ad_use_persistence,
                            use_quorum=args.ad_use_quorum, latch_broadcasts=False)
        z = (nll - f["nll_mu"]) / f["nll_sd"].clamp_min(float(args.z_std_floor))
        z[:, ~present] = 0.0
        post = first_true(trigger, onset)
        trig = None if post is None else max(warmup, post - pre_trigger)
        state[v] = (present, ad, trigger, z, post, trig)

    onsets = sorted({onset} | {s[5] for s in state.values() if s[5] is not None})
    step_sec = freq_to_seconds(args.input_freq)
    offsets = [int((o + W + int(args.horizon) - 1 - r["t_fault"]) * step_sec) for o in onsets]
    edges = build_window_edge_summaries_from_parquet(parquet, offsets, int(args.rca_window) * step_sec,
                                                     set(registry))
    adj = {o: trace_adjacency(registry, edges[off], cfg) for o, off in zip(onsets, offsets)}

    rows = []
    for v, (present, ad, trigger, z, post, trig) in state.items():
        zn, pn = z.numpy(), present.numpy()
        oracle = hits(rank(zn, pn, adj[onset], onset, cfg, registry), r["root_cause"])
        t_hits = hits(rank(zn, pn, adj[trig], trig, cfg, registry), r["root_cause"]) if trig is not None else None
        y_true, y_pred = balance_sample_labels(r["labels"], trigger.long().tolist(), warmup, onset)
        yt, yp = np.array(y_true), np.array(y_pred)
        pre = trigger[warmup:onset]
        rows.append({
            "variant": v, "id": r["id"],
            "tp": int(((yt == 1) & (yp == 1)).sum()), "fp": int(((yt == 0) & (yp == 1)).sum()),
            "fn": int(((yt == 1) & (yp == 0)).sum()), "tn": int(((yt == 0) & (yp == 0)).sum()),
            "detected": post is not None, "delay_s": (post - onset) * step_sec if post is not None else np.nan,
            "fa_rate": float(pre.float().mean()), "fa_run": bool(pre.any()),
            **{f"ac{k}": oracle[k - 1] for k in range(1, 6)},
            **{f"trig_ac{k}": (t_hits[k - 1] if t_hits else np.nan) for k in range(1, 6)},
        })
        if check and v == BASE:
            st, mon = r["stored"], present & r["service"]
            if not torch.allclose(ad[:, mon], st["ad_score"][:, mon], atol=1e-4):
                raise ValueError(f"{r['id']}: recomputed AD score differs from stored ad_score_hist")
            if not np.array_equal(trigger.numpy(), st["step_pred"]):
                raise ValueError(f"{r['id']}: recomputed alarms differ from stored step_pred")
            if not torch.allclose(z, st["z_raw"], atol=1e-3, rtol=1e-4):
                raise ValueError(f"{r['id']}: recomputed RCA z differs from stored z_raw_hist")
            if [oracle[0], oracle[2], oracle[4]] != st["ac"] or trig != st["trig_onset"]:
                raise ValueError(f"{r['id']}: recomputed oracle hits / trigger differ from stored")
    return rows


def evaluate_unit(dataset, fold, val_path, args, cli):
    """All variants on the eval runs of one (fold, dataset) client."""
    warmup = int(args.warmup_steps)
    cfg = TracePageRankConfig(window_steps=int(args.rca_window), alpha=float(args.tpr_alpha),
                              backward_weight=float(args.tpr_backward_weight), weighting=args.tpr_weighting,
                              dangling="personalization", max_iter=1000)
    if args.rca_score != "node_mean" or args.score_calibration != "calib_set" or args.ad_threshold != "local":
        raise ValueError(f"{fold}: only rca_score=node_mean, calib_set, ad_threshold=local is implemented")
    if not args.use_trace_pagerank or not args.rca_use_zscore or int(args.horizon) != 1:
        raise ValueError(f"{fold}: expects trace PageRank, rca_use_zscore and horizon 1")

    rows = []
    with h5py.File(val_path, "r") as fv, h5py.File(str(val_path).replace("_val.h5", "_test.h5"), "r") as ft:
        registry = json.loads(fv.attrs["node_registry"])
        feat_idx = json.loads(fv.attrs["node_feature_indices"])
        groups = {int(k): fv[f][k] for f in fv.keys() for k in fv[f].keys()}
        calib_idx = calibration_indices(len(groups), float(args.ad_calib_fraction), args.seed)
        calib = [load_run(groups[i], args, registry, feat_idx) for i in calib_idx]
        feature_names = json.loads(groups[calib_idx[0]].attrs["feature_names"])
        used = torch.stack([r["mask"] for r in calib]).any(dim=0).any(dim=0)
        vars_ = variants(feature_names, used)
        abs_mu = abs_reference(calib)
        fits = {v: fit_variant(calib, keep, abs_mu, args, len(registry)) for v, keep in vars_.items()}

        if cli.split == "val":
            evals = [g for i, g in sorted(groups.items()) if i not in set(calib_idx)]
        else:
            evals = [ft[f][k] for f in ft.keys() for k in ft[f].keys()]
        for g in evals[:cli.max_cases]:
            r = load_run(g, args, registry, feat_idx)
            if r["onset"] <= warmup:
                raise ValueError(f"{r['id']}: onset {r['onset']} not after warmup {warmup}")
            for row in score_run(r, vars_, fits, abs_mu, args, cfg, registry,
                                 edge_parquet(dataset, args, g), check=True):
                rows.append({"dataset": dataset, "fold": fold.name, "split": cli.split, **row})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(RUNS))
    p.add_argument("--split", required=True, choices=["val", "test"])
    p.add_argument("--fold", type=int, required=True, help="CV fold index (0, 1, 2)")
    p.add_argument("--max_cases", type=int, default=None, help="eval runs per unit, for smoke tests")
    cli = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in cli.datasets:
        run_dir, fold_glob = RUNS[name]
        rows = []
        folds = [f for f in sorted(Path(run_dir).glob(fold_glob)) if f.name.endswith(f"_fold{cli.fold}")]
        if len(folds) != 1:
            raise ValueError(f"{run_dir}: expected one fold{cli.fold} folder, found {folds}")
        for fold in folds:
            args = read_args(fold / "training_log.txt")
            for val_path in sorted(fold.glob("node_loss_map_*_val.h5")):
                dataset = val_path.name[len("node_loss_map_"):-len("_val.h5")]
                print(f"[{dataset}] {fold.name}", flush=True)
                rows += evaluate_unit(dataset, fold, val_path, args, cli)
        suffix = f"_{cli.split}_fold{cli.fold}" + ("_smoke" if cli.max_cases else "")
        pd.DataFrame(rows).to_csv(OUT_DIR / f"per_run_{name}{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
