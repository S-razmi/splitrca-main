"""Sensitivity of oracle RCA to the anomaly onset: shift the ground-truth injection
step by +/- s seconds and re-rank every test case from the saved node_loss_map files.

Usage: python scripts/onset_perturbation.py [--datasets RE2-TT RE2-OB RCABENCH RCABENCH-node_mean] [--max_cases N]
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.client import RCAClient, hits_at_k  # noqa: E402
from model.scoring import raw_error_scores  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

# label: (run dir, processed case root, args missing from that run's logs).
# Runs before score_calibration existed used the per-run references (per_run).
RUNS = {
    "RE2-TT": (
        "outputs/RE2-TT/trace_pagerank/20260930_162550_repeats1_cv3_seed123",
        "processed_data/RE2/RE2-TT",
        {"score_calibration": "per_run"},
    ),
    # Run also predates the rca_use_zscore flag; it always z-scored the RCA evidence.
    "RE2-OB": (
        "outputs/RE2-OB/trace_pagerank/20260929_190625_repeats1_cv3_seed123",
        "processed_data/RE2/RE2-OB",
        {"score_calibration": "per_run", "rca_use_zscore": True},
    ),
    # rca_score=feature_topk
    "RCABENCH": (
        "outputs/RCABENCH/trace_pagerank/20261002_112246_repeats1_cv3_seed123",
        "processed_data/RCABENCH/RCABENCH",
        {"score_calibration": "per_run"},
    ),
    # rca_score=node_mean, score_calibration=calib_set
    "RCABENCH-node_mean": (
        "outputs/RCABENCH/trace_pagerank/20261002_150226_repeats1_cv3_seed123",
        "processed_data/RCABENCH/RCABENCH",
        {},
    ),
}
SHIFTS_SEC = [-90, -60, -30, -15, -5, 0, 5, 15, 30, 60, 90]  # RCABench allows at most -105s (warm-up)
OUT_DIR = Path("outputs/onset_perturbation")


def read_args(report: Path, overrides: dict) -> SimpleNamespace:
    """Parse the 'Arguments:' block of a fold's training_log.txt."""
    args, inside = {}, False
    for line in report.read_text().splitlines():
        if line.startswith("Arguments:"):
            inside = True
        elif inside and line.startswith("====="):
            break
        elif inside and line.startswith("  ") and ": " in line:
            key, value = line.strip().split(": ", 1)
            if not key.startswith("_"):  # e.g. _ablation_config_cache is a repr, not YAML
                args[key] = yaml.safe_load(value)
    for key in overrides:
        if key in args:
            raise ValueError(f"{report}: override {key} is already in the report")
    return SimpleNamespace(**args, **overrides)


def case_dir(dataset: str, root: Path, fault_type: str, root_cause: str, run: str) -> Path:
    folder = fault_type if dataset.startswith("RCABENCH") else f"{root_cause}_{fault_type}"
    path = root / folder / run
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def perturb_fold(dataset, fold_dir, args, case_root, max_cases):
    """One row per (case, shift) with the root cause's rank under the shifted onset."""
    if args.rca_score == "feature_topk" and args.rca_feature_topk is None:
        raise ValueError("rca_feature_topk missing")
    freq_s = freq_to_seconds(args.input_freq)
    shifts = {s: s // freq_s for s in SHIFTS_SEC if s % freq_s == 0}
    h5_path = next(fold_dir.glob("node_loss_map_*_test.h5"))
    rows = []
    with h5py.File(h5_path, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        feat_idx = json.loads(f.attrs["node_feature_indices"])
        client = SimpleNamespace(
            args=args, node_registry=registry, node_feature_indices=feat_idx
        )
        groups = [f[ft][k] for ft in f.keys() for k in f[ft].keys()]
        for g in groups[:max_cases]:
            fault_type, run = str(g.attrs["fault_type"]), str(g.attrs["run"])
            root_cause, t_fault = str(g.attrs["root_cause"]), int(g.attrs["t_fault"])
            node_info = json.loads(g.attrs["node_info"])
            seq = torch.from_numpy(g["input_data"][:])
            mu_h = torch.from_numpy(g["mu_h"][:])
            per_step_nll = torch.from_numpy(g["per_step_nll"][:])
            present = torch.tensor([n in node_info and len(feat_idx[n]) > 0 for n in registry])
            usable_len = per_step_nll.shape[0]
            onset_gt = t_fault - int(args.window_size)

            feature_err, feature_mask = RCAClient._registry_feature_error(
                client, seq, mu_h, node_info, present, usable_len
            )
            if args.score_calibration == "calib_set":
                # Calibration-run references do not depend on the onset: reuse the saved evidence.
                z_saved = torch.from_numpy(g["z_rca_hist"][:])
            elif args.rca_use_zscore:
                z_raw = RCAClient._node_error_z(client, per_step_nll, int(args.warmup_steps), present)
            else:
                z_raw = raw_error_scores(per_step_nll, present)
            onsets = {s: onset_gt + d for s, d in shifts.items()}
            for s, onset in onsets.items():
                if not int(args.warmup_steps) < onset < usable_len:
                    raise ValueError(f"{fault_type}/{run}: shift {s}s leaves onset {onset} out of range")
            sample = SimpleNamespace(artifact_dir=case_dir(dataset, case_root, fault_type, root_cause, run))
            edges = RCAClient._trace_edge_summaries(client, sample, t_fault, sorted(set(onsets.values())))

            for s, onset in onsets.items():
                if args.score_calibration == "calib_set":
                    z_rca = z_saved
                else:
                    z_rca = RCAClient._rca_node_scores(
                        client, z_raw, feature_err, feature_mask, present, onset
                    )
                order, _, _ = RCAClient._rank_nodes_trace_pagerank(
                    client, z_rca, onset, present, edges[onset], label=f"{fault_type}/{run} shift {s}s"
                )
                ranked = [registry[i] for i in order.tolist()]
                hits = hits_at_k(ranked, root_cause)
                rows.append({
                    "dataset": dataset, "fold": fold_dir.name, "fault_type": fault_type,
                    "run": run, "root_cause": root_cause, "shift_sec": s, "shift_steps": shifts[s],
                    "rank": ranked.index(root_cause) + 1 if root_cause in ranked else np.nan,
                    "top1": ranked[0], "ac1": hits[0], "ac3": hits[2], "ac5": hits[4],
                    "avg5": float(np.mean(hits)),
                    "stored_ac1": float(g.attrs["ac1"]), "stored_ac3": float(g.attrs["ac3"]),
                    "stored_ac5": float(g.attrs["ac5"]),
                })
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per dataset and shift: AC@k/Avg@5 pooled over folds, their change vs. shift 0,
    and the share of cases whose top-1 node differs from the unshifted ranking."""
    base = df[df.shift_sec == 0].set_index(["dataset", "fold", "fault_type", "run"])
    out = []
    for (dataset, s), part in df.groupby(["dataset", "shift_sec"]):
        b = base.loc[dataset]
        p = part.set_index(["fold", "fault_type", "run"])
        out.append({
            "dataset": dataset, "shift_sec": s, "cases": len(part),
            "AC@1": part.ac1.mean(), "AC@3": part.ac3.mean(), "AC@5": part.ac5.mean(),
            "Avg@5": part.avg5.mean(),
            "dAvg@5": part.avg5.mean() - b.avg5.mean(),
            "top1_changed": (p.top1 != b.top1.reindex(p.index)).mean(),
            "mean_rank": part["rank"].mean(),
        })
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(RUNS))
    parser.add_argument("--max_cases", type=int, default=None, help="per fold, for smoke tests")
    parser.add_argument("--summarize_only", action="store_true",
                        help="merge the per_case_<dataset>.csv files of separate runs")
    cli = parser.parse_args()
    suffix = "_smoke" if cli.max_cases else ""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not cli.summarize_only:
        for dataset in cli.datasets:
            run_dir, case_root, overrides = RUNS[dataset]
            rows = []
            for fold_dir in sorted(p for p in Path(run_dir).iterdir() if p.is_dir()):
                if not list(fold_dir.glob("node_loss_map_*_test.h5")):
                    print(f"[{dataset}] SKIPPING {fold_dir.name}: no test node_loss_map (fold unfinished)")
                    continue
                print(f"[{dataset}] {fold_dir.name}", flush=True)
                args = read_args(fold_dir / "training_log.txt", overrides)
                rows += perturb_fold(dataset, fold_dir, args, Path(case_root), cli.max_cases)
            pd.DataFrame(rows).to_csv(OUT_DIR / f"per_case_{dataset}{suffix}.csv", index=False)

    df = pd.concat([pd.read_csv(OUT_DIR / f"per_case_{d}{suffix}.csv") for d in cli.datasets])
    zero = df[df.shift_sec == 0]
    mismatch = zero[(zero[["ac1", "ac3", "ac5"]].values != zero[["stored_ac1", "stored_ac3", "stored_ac5"]].values).any(axis=1)]
    print(f"\nShift 0 reproduces stored hits for {len(zero) - len(mismatch)}/{len(zero)} cases")
    if len(mismatch):
        print(mismatch[["dataset", "fold", "fault_type", "run", "ac1", "stored_ac1", "ac3", "stored_ac3"]].to_string())

    summary = summarize(df)
    summary.to_csv(OUT_DIR / f"summary{suffix}.csv", index=False)
    with open(OUT_DIR / f"summary{suffix}.md", "w") as fh:
        for dataset, part in summary.groupby("dataset"):
            fh.write(f"### {dataset}\n\n{part.drop(columns='dataset').to_markdown(index=False, floatfmt='.3f')}\n\n")
    print(summary.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
