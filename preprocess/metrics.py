import pandas as pd
import csv
import sys
from pathlib import Path
from typing import List, Dict, Set


def _nan_report(df: pd.DataFrame, label: str) -> dict:
    """
    Compute per-column NaN counts for a DataFrame.
    Returns a dict with summary info suitable for writing to a text file.
    """
    nan_counts = df.isna().sum()
    total_nans = int(nan_counts.sum())
    cols_with_nans = nan_counts[nan_counts > 0].sort_values(ascending=False)
    return {
        "label": label,
        "shape": df.shape,
        "total_nans": total_nans,
        "cols_with_nans": cols_with_nans.to_dict(),   # {col: count}
    }


def prep_metrics(metrics_df: pd.DataFrame, input_freq="1min"):
    """
    Preprocess metrics dataframe:
      - Ensure all expected feature columns exist (fill missing with 0)
      - Drop duplicates/missing timestamps
      - Resample to dynamic frequency
      - Interpolate to fill gaps

    Args:
        metrics_df (pd.DataFrame): Raw metrics dataframe (includes 'time' column)
        input_freq (str): Resampling frequency (e.g., '1min', '30s')

    Returns:
        (pd.DataFrame, dict): Cleaned dataframe and NaN report (measured BEFORE fillna).
    """
    # Ensure 'datetime' column exists
    if "datetime" not in metrics_df.columns:
        metrics_df["datetime"] = pd.to_datetime(metrics_df["time"], errors="coerce")
    metrics_df = metrics_df.drop("time", axis=1)

    # Set datetime as index and resample
    metrics_df = metrics_df[metrics_df["datetime"].notna()]
    metrics_df = metrics_df.sort_values("datetime").drop_duplicates(subset="datetime", keep="first")    
    metrics_resampled = metrics_df.set_index("datetime").resample(input_freq).mean()
    nan_stats = _nan_report(metrics_resampled, "metrics (before ffill/bfill)")
    metrics_resampled = metrics_resampled.ffill()
    return metrics_resampled, nan_stats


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


def find_common_features(dataset_folders: List[Path]):
    """
    Finds the INTERSECTION of features across multiple datasets (Experiment Folders).
    Used for Federated Learning to ensure consistent input dimensions.
    """
    if not dataset_folders:
        return []

    # 1. Collect all feature sets
    dataset_features = {}
    print(f"🔍 Finding common features across {len(dataset_folders)} datasets...")
    
    for exp_folder in dataset_folders:
        feats = find_feature_union(exp_folder)
        if not feats:
            print(f"⚠️ No features found for {exp_folder}")
            continue
        dataset_features[exp_folder.name] = set(feats)

    if not dataset_features:
        return []

    # 2. Compute Intersection
    common_features = set.intersection(*dataset_features.values())
    
    # 3. Report Statistics
    try:
        from prettytable import PrettyTable
        t = PrettyTable()
        t.field_names = ["Dataset", "Total Features", "Shared (Kept)", "Distinct (Dropped)"]
        for name, feats in dataset_features.items():
            diff = len(feats) - len(common_features)
            t.add_row([name, len(feats), len(common_features), diff])
        print("\n=== Feature Unification Report ===")
        print(t)
        print("==================================\n")
    except ImportError:
        print("\n=== Feature Unification Report ===")
        print(f"{'Dataset':<20} {'Total':<10} {'Shared':<10} {'Dropped':<10}")
        for name, feats in dataset_features.items():
            diff = len(feats) - len(common_features)
            print(f"{name:<20} {len(feats):<10} {len(common_features):<10} {diff:<10}")
        print("==================================\n")
            
    # 4. Report Dropped Features
    print("[Dropped Features Detail]")
    for name, feats in dataset_features.items():
        dropped = sorted(list(feats - common_features))
        if dropped:
            print(f"Dataset: {name}")
            print(f"  - Dropped ({len(dropped)}): {dropped}")
            print("")
    print("==================================\n")

    return sorted(list(common_features))
