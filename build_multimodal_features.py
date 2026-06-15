#!/usr/bin/env python3
"""
Build multimodal feature CSVs from sequence.pkl files.

Each sequence.pkl contains a time series of node-feature tensors that combine
logs, traces, and metrics for all nodes.  This script:
  1. Applies the per-node, per-timestep feature mask to x.
  2. Pivots to a wide DataFrame: one row per timestep, columns = {node}_{feature}.
  3. Saves the result as features.csv alongside the pkl.
  4. Writes inject_time.txt (first label=1 timestamp) if not already present.

Feature layout inside the pkl
------------------------------
  item["x"]                  : Tensor[n_nodes, n_cols]   — feature values
  item["node_feature_mask"]  : Tensor[n_nodes, n_cols]   — True where valid
  item["feature_names"]      : list[n_cols-1]             — column names
  item["node_info"]          : dict  node_name -> [row_idx, weight]
  item["timestamp"]          : float  Unix seconds
  item["label"]              : int    0=normal, 1=anomaly

Column index mapping: feature_names[i] → x[:, i+1]  (col 0 is always-False padding).

Usage
-----
    python build_multimodal_features.py                    # all RE2 datasets
    python build_multimodal_features.py --dataset re2-ss   # one dataset only
    python build_multimodal_features.py --overwrite        # force rebuild
"""

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent
_PROCESSED_ROOT = _PROJECT_ROOT / "processed_data" / "RE2"

PROCESSED_DATASET_MAP = {
    "re2-ob": _PROCESSED_ROOT / "RE2-OB",
    "re2-ss": _PROCESSED_ROOT / "RE2-SS",
    "re2-tt": _PROCESSED_ROOT / "RE2-TT",
}


def pkl_to_features(pkl_path: Path, overwrite: bool = False) -> bool:
    """Convert one sequence.pkl → features.csv + inject_time.txt.

    Returns True if a new file was written, False if skipped.
    """
    out_csv = pkl_path.parent / "features.csv"
    out_inj = pkl_path.parent / "inject_time.txt"

    if not overwrite and out_csv.exists():
        return False

    with open(pkl_path, "rb") as f:
        seq = pickle.load(f)

    if not seq:
        return False

    first      = seq[0]
    feat_names = first["feature_names"]        # list[n_feat]
    node_info  = first["node_info"]            # {name: [row_idx, weight]}
    mask0      = first["node_feature_mask"]    # Tensor[n_nodes, n_cols]

    n_cols = mask0.shape[1]
    assert len(feat_names) == n_cols - 1, (
        f"{pkl_path}: expected {n_cols-1} feature names, got {len(feat_names)}"
    )

    # Build column specs using the mask from the first timestep.
    # Columns where no node ever has the feature available are excluded.
    col_specs = []  # (row_idx, col_idx, column_name)
    for node, (row_idx, _) in node_info.items():
        for feat_i, fname in enumerate(feat_names):
            col_idx = feat_i + 1            # skip padding col 0
            if mask0[row_idx, col_idx]:
                col_specs.append((row_idx, col_idx, f"{node}_{fname}"))

    # Build the wide DataFrame
    rows = []
    inject_time = None
    for item in seq:
        ts = float(item["timestamp"])
        if item["label"] == 1 and inject_time is None:
            inject_time = ts

        x    = item["x"]
        mask = item["node_feature_mask"]

        row: dict = {"time": ts}
        for row_idx, col_idx, col_name in col_specs:
            row[col_name] = (
                float(x[row_idx, col_idx])
                if mask[row_idx, col_idx]
                else float("nan")
            )
        rows.append(row)

    pd.DataFrame(rows).to_csv(out_csv, index=False)

    if inject_time is not None and not out_inj.exists():
        out_inj.write_text(str(int(inject_time)))

    return True


def build_dataset(dataset_key: str, overwrite: bool) -> tuple[int, int]:
    root = PROCESSED_DATASET_MAP[dataset_key]
    if not root.exists():
        print(f"  [skip] {root} does not exist")
        return 0, 0

    pkl_paths = sorted(root.glob("**/sequence.pkl"))
    built = skipped = 0
    for p in tqdm(pkl_paths, desc=dataset_key):
        try:
            if pkl_to_features(p, overwrite=overwrite):
                built += 1
            else:
                skipped += 1
        except Exception as exc:
            print(f"\n  [error] {p}: {exc}")
    return built, skipped


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert sequence.pkl files to flat features.csv tables.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset", default=None,
        choices=list(PROCESSED_DATASET_MAP.keys()),
        help="Process a single dataset (default: all).",
    )
    p.add_argument(
        "--overwrite", action="store_true",
        help="Regenerate features.csv even if it already exists.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    datasets = [args.dataset] if args.dataset else list(PROCESSED_DATASET_MAP.keys())

    total_built = total_skipped = 0
    for ds in datasets:
        print(f"\n[{ds}] scanning {PROCESSED_DATASET_MAP[ds]} ...")
        built, skipped = build_dataset(ds, overwrite=args.overwrite)
        print(f"  built={built}  skipped={skipped}")
        total_built += built
        total_skipped += skipped

    print(f"\nDone. Total: built={total_built}, skipped={total_skipped}")


if __name__ == "__main__":
    main()
