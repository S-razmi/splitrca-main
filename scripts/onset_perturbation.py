"""Sensitivity of oracle RCA to the anomaly onset: shift the ground-truth injection
step by +/- s seconds and re-rank every test case of a fold from its saved
node_loss_map_*_test.h5 (written by evaluate() with save_pickles).

Called per fold by scripts/perturbation_run.py; standalone on finished folds:
    python scripts/onset_perturbation.py --fold_dirs <fold dir> [...] [--max_cases N]
Each fold dir gets a per_case.csv (summarize with scripts/summarize_onset_perturbation.py).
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
from model.scoring import rank_nodes, raw_error_scores  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

SHIFTS_SEC = [-90, -60, -30, -15, -5, 0, 5, 15, 30, 60, 90]  # RCABench allows at most -105s (warm-up)


def read_args(report: Path) -> SimpleNamespace:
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
    return SimpleNamespace(**args)


def case_root(args) -> Path:
    """processed_data/<group>/<dataset> of the fold's single dataset."""
    roots = [p for p in Path(args.processed_dir).glob(f"*/{args.data_group_name}") if p.is_dir()]
    if len(roots) != 1:
        raise ValueError(f"expected one processed dir for {args.data_group_name}, found {roots}")
    return roots[0]


def case_dir(dataset: str, root: Path, fault_type: str, root_cause: str, run: str) -> Path:
    folder = fault_type if dataset.startswith("RCABENCH") else f"{root_cause}_{fault_type}"
    path = root / folder / run
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def perturb_fold(fold_dir: Path, args, max_cases=None) -> pd.DataFrame:
    """One row per (case, shift) with the root cause's rank under the shifted onset."""
    dataset = args.data_group_name
    root = case_root(args)
    freq_s = freq_to_seconds(args.input_freq)
    bad = [s for s in SHIFTS_SEC if s % freq_s != 0]
    if bad:
        raise ValueError(f"shifts {bad}s are not multiples of input_freq={args.input_freq}")
    shifts = {s: s // freq_s for s in SHIFTS_SEC}
    h5_paths = list(fold_dir.glob("node_loss_map_*_test.h5"))
    if len(h5_paths) != 1:
        raise FileNotFoundError(f"{fold_dir}: expected one node_loss_map_*_test.h5, found {h5_paths}")
    rows = []
    with h5py.File(h5_paths[0], "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        feat_idx = json.loads(f.attrs["node_feature_indices"])
        client = SimpleNamespace(args=args, node_registry=registry, node_feature_indices=feat_idx)
        groups = [f[ft][k] for ft in f.keys() for k in f[ft].keys()]
        for g in groups[:max_cases]:
            fault_type, run = str(g.attrs["fault_type"]), str(g.attrs["run"])
            root_cause, t_fault = str(g.attrs["root_cause"]), int(g.attrs["t_fault"])
            node_info = json.loads(g.attrs["node_info"])
            per_step_nll = torch.from_numpy(g["per_step_nll"][:])
            present = torch.tensor([n in node_info and len(feat_idx[n]) > 0 for n in registry])
            usable_len = per_step_nll.shape[0]
            onset_gt = t_fault - int(args.window_size)
            onsets = {s: onset_gt + d for s, d in shifts.items()}
            for s, onset in onsets.items():
                if not int(args.warmup_steps) < onset < usable_len:
                    raise ValueError(f"{fault_type}/{run}: shift {s}s leaves onset {onset} out of range")

            # calib_set references do not depend on the onset (nor does node_mean evidence
            # under per_run): reuse the saved evidence. Otherwise recompute it per onset.
            onset_free = args.score_calibration == "calib_set" or args.rca_score == "node_mean"
            if onset_free:
                z_saved = torch.from_numpy(g["z_rca_hist"][:])
            else:
                seq = torch.from_numpy(g["input_data"][:])
                mu_h = torch.from_numpy(g["mu_h"][:])
                feature_err, feature_mask = RCAClient._registry_feature_error(
                    client, seq, mu_h, node_info, present, usable_len
                )
                if args.rca_use_zscore:
                    z_raw = RCAClient._node_error_z(client, per_step_nll, int(args.warmup_steps), present)
                else:
                    z_raw = raw_error_scores(per_step_nll, present)
            if args.use_trace_pagerank:
                sample = SimpleNamespace(artifact_dir=case_dir(dataset, root, fault_type, root_cause, run))
                edges = RCAClient._trace_edge_summaries(client, sample, t_fault, sorted(set(onsets.values())))

            for s, onset in onsets.items():
                if onset_free:
                    z_rca = z_saved
                else:
                    z_rca = RCAClient._rca_node_scores(client, z_raw, feature_err, feature_mask, present, onset)
                if args.use_trace_pagerank:
                    order, _, _ = RCAClient._rank_nodes_trace_pagerank(
                        client, z_rca, onset, present, edges[onset], label=f"{fault_type}/{run} shift {s}s"
                    )
                else:
                    order, _, _ = rank_nodes(z_rca, onset, int(args.rca_window), present)
                ranked = [registry[i] for i in order.tolist()]
                hits = hits_at_k(ranked, root_cause)
                rows.append({
                    "dataset": dataset, "fault_type": fault_type, "run": run,
                    "root_cause": root_cause, "shift_sec": s, "shift_steps": shifts[s],
                    "rank": ranked.index(root_cause) + 1 if root_cause in ranked else np.nan,
                    "top1": ranked[0], "ac1": hits[0], "ac3": hits[2], "ac5": hits[4],
                    "avg5": float(np.mean(hits)),
                    "stored_ac1": float(g.attrs["ac1"]), "stored_ac3": float(g.attrs["ac3"]),
                    "stored_ac5": float(g.attrs["ac5"]),
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold_dirs", nargs="+", required=True)
    parser.add_argument("--max_cases", type=int, default=None, help="per fold, for smoke tests")
    cli = parser.parse_args()
    for fold_dir in map(Path, cli.fold_dirs):
        args = read_args(fold_dir / "training_log.txt")
        df = perturb_fold(fold_dir, args, cli.max_cases)
        out = fold_dir / ("per_case_smoke.csv" if cli.max_cases else "per_case.csv")
        df.to_csv(out, index=False)
        print(f"{fold_dir}: {len(df) // df.shift_sec.nunique()} cases -> {out}")


if __name__ == "__main__":
    main()
