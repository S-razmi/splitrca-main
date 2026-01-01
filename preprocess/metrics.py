import pandas as pd
import csv
import os
import sys
from pathlib import Path
from typing import List, Dict, Set, Tuple


def prep_metrics(metrics_df: pd.DataFrame):
    """
    Preprocess metrics dataframe:
      - Ensure all expected feature columns exist (fill missing with 0)
      - Drop duplicates/missing timestamps
      - Resample to 1-minute frequency
      - Interpolate to fill gaps

    Args:
        metrics_df (pd.DataFrame): Raw metrics dataframe (includes 'time' column)
        all_features (list): List of all expected metric columns (e.g. from union)

    Returns:
        pd.DataFrame: Cleaned and feature-complete dataframe
    """
    # Ensure 'datetime' column exists
    if "datetime" not in metrics_df.columns:
        metrics_df["datetime"] = pd.to_datetime(metrics_df["time"], errors="coerce")
    metrics_df = metrics_df.drop("time", axis=1)

    # Set datetime as index and resample
    metrics_df = metrics_df[metrics_df["datetime"].notna()]
    metrics_df = metrics_df.sort_values("datetime").drop_duplicates(subset="datetime", keep="first")    
    metrics_1min = metrics_df.set_index("datetime").resample("1min").ffill()
    return metrics_1min


def find_metrics_files(exp_folder: list) -> List[Path]:
    """
    Find all metrics.csv files under specific experiment folders (RE1, RE2, RE3, etc.)
    defined by experiment_phases.

    Args:
        data_root (Path): root directory (e.g., /data)
        experiment_phases (list): list like ["re2", "re3"]

    Returns:
        List[Path]: paths to all metrics.csv files found in matching experiment folders
    """
    metrics_files = []
    metrics_files.extend([p for p in exp_folder.rglob("metrics.csv") if p.is_file()])

    return metrics_files


def read_header(path: Path) -> List[str]:
    # Read only the first line (header). Robust to large files.
    with path.open("r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        for row in reader:
            return [c.strip() for c in row]
    return []


def to_feature(col: str) -> str:
    # Map "component_metric-name" -> "metric-name" (component-agnostic)
    # Ignore "time" and columns without underscore.
    if col.lower() == "time":
        return ""
    if "_" not in col:
        return ""
    return col.split("_", 1)[1].strip()


def collect_file_features(metrics_files: List[Path]) -> Dict[Path, Set[str]]:
    file2features: Dict[Path, Set[str]] = {}
    for p in metrics_files:
        try:
            header = read_header(p)
            feats = set()
            for c in header:
                feat = to_feature(c)
                if feat:
                    feats.add(feat)
            file2features[p] = feats
        except Exception as e:
            # Record as empty set if unreadable; still included in reports
            sys.stderr.write(f"[WARN] Failed to read {p}: {e}\n")
            file2features[p] = set()
    return file2features


def find_feature_union(exp_folders: List):
    metrics_files = find_metrics_files(exp_folders)
    if not metrics_files:
        print(f"No metrics.csv files found", file=sys.stderr)
        return
    file2features = collect_file_features(metrics_files)

    union_set: Set[str] = set()
    for feats in file2features.values():
        union_set |= feats
    union_feats = sorted(union_set)
    return union_feats
