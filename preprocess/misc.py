import numpy as np
import pandas as pd
from datetime import datetime, timezone
from copy import deepcopy
from typing import Union
from collections import defaultdict
from torch.utils.data import Subset
from pathlib import Path


def extract_service_name(feature_name: str):
    """
    Extracts the service (node) name from RCAEval metric columns.
    Returns None if the metric is not associated with a microservice container.
    """
    feature_name_lower = feature_name.lower()
    service_name = feature_name_lower.split("_")[0]
    return service_name


def unify_container_features(fused: pd.DataFrame, trace_csv: str, fill_value=0.0):
    """
    1. Removes non-container features (node, network, etc.)
    2. Normalizes feature names per service
    3. Ensures each container (service) has the same number of features
    """
    # Step 1 — Extract service names from trace data
    traces = pd.read_csv(trace_csv, usecols=["serviceName"])
    valid_services = set(traces["serviceName"].dropna().unique())

    svc_colmap = {}
    for col in fused.columns:
        if "_" not in col:
            continue

        prefix = col.split("_", 1)[0]

        # Step 2 — Keep only valid service-prefixed metrics
        if prefix not in valid_services:
            continue  # skip node/network/global features

        canonical = col.replace(prefix + "_", "", 1).lstrip("_")
        svc_colmap.setdefault(prefix, {})[canonical] = col

    # Step 3 — Get full union of canonical features
    all_features = sorted({f for m in svc_colmap.values() for f in m.keys()})

    # Step 4 — Reindex each service dataframe
    per_service = {}
    for svc in valid_services:
        mapping = svc_colmap.get(svc, {})
        if mapping:
            df_svc = fused.loc[:, list(mapping.values())].rename(
                columns={v: k for k, v in mapping.items()}
            )
        else:
            df_svc = pd.DataFrame(index=fused.index)  # empty → fill with zeros

        df_svc = df_svc.reindex(columns=all_features, fill_value=fill_value)
        per_service[svc] = df_svc

    return per_service, all_features


def collate_sequence(batch):
    # We enforce processing one sample (one whole run) at a time since client.py
    # expects a single Data object per batch, with x/y spanning the full sequence
    # (client.py does `sample = batch[0]` then unfolds sample.x over time itself).
    sample = deepcopy(batch[0])
    sample.y = sample.y.view(-1)  # normalize shape
    return [sample]


TRACE_FEATURE_PREFIX = "trace"
LOG_FEATURE_PREFIXES = ("log_",)  # preprocess.log_features.LOG_FEATURES
_BASELINE_NON_METRIC_PREFIXES = LOG_FEATURE_PREFIXES + (TRACE_FEATURE_PREFIX,)


def auto_convert_timestamp(timestamp: Union[str, float, int]):
    """
    Automatically detect the timestamp unit and convert to UTC datetime.
    Supports seconds, milliseconds, microseconds, and nanoseconds.
    """
    timestamp = float(timestamp)

    if timestamp > 1e17:  # nanoseconds
        return datetime.fromtimestamp(timestamp / 1e9, tz=timezone.utc)
    elif timestamp > 1e14:  # microseconds
        return datetime.fromtimestamp(timestamp / 1e6, tz=timezone.utc)
    elif timestamp > 1e11:  # milliseconds
        return datetime.fromtimestamp(timestamp / 1e3, tz=timezone.utc)
    else:  # seconds
        return datetime.fromtimestamp(timestamp, tz=timezone.utc)


def convert_timestamp_column(
    df: pd.DataFrame, column: str = "timestamp", output_column: str = "datetime"
):
    """
    Detect the timestamp unit of a DataFrame column and convert it to datetime.
    Supports seconds, milliseconds, microseconds, and nanoseconds.
    Returns the same DataFrame with the converted column converted to datetime.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame")

    series = df[column].dropna().astype(float)
    if series.empty:
        return df

    ts_val = series.median()

    if ts_val > 1e17:
        factor = 1e9  # nanoseconds
    elif ts_val > 1e14:
        factor = 1e6  # microseconds
    elif ts_val > 1e11:
        factor = 1e3  # milliseconds
    else:
        factor = 1  # seconds

    df[output_column] = pd.to_datetime(
        df[column] / factor, unit="s", errors="coerce", utc=True
    )
    return df


def get_fault_grouped_splits(ds, seed=42, train_ratio=None, min_train_size=5):
    """
    Stratified split: each fault type's samples are individually distributed
    across train / val / test proportionally, so most fault types appear in
    all three splits.

    Fault types with exactly 2 samples → 1 train, 1 test (val gets none).
    Fault types with exactly 1 sample  → train only.
    """
    import random

    rng = random.Random(seed)

    # Group sample indices by fault type
    groups = defaultdict(list)
    for i, fault in enumerate(ds.fault_ids):
        groups[fault].append(i)

    train_idx, val_idx, test_idx = [], [], []

    for fault, idxs in groups.items():
        shuffled = idxs[:]
        rng.shuffle(shuffled)
        n = len(shuffled)

        if n >= 3:
            n_train = max(1, round(n * train_ratio))
            n_test = max(1, (n - n_train) // 2)
            n_val = n - n_train - n_test

            train_idx.extend(shuffled[:n_train])
            test_idx.extend(shuffled[n_train : n_train + n_test])
            val_idx.extend(shuffled[n_train + n_test :])
        elif n == 2:
            train_idx.append(shuffled[0])
            test_idx.append(shuffled[1])
        else:  # n == 1
            train_idx.append(shuffled[0])

    if len(train_idx) < min_train_size:
        print(
            f"[WARNING] get_fault_grouped_splits: train set has only "
            f"{len(train_idx)} samples, below min_train_size={min_train_size}"
        )

    return (
        Subset(ds, train_idx),
        Subset(ds, val_idx),
        Subset(ds, test_idx),
    )


def get_fault_type_splits(ds, seed=42, train_ratio=0.2, min_train_size=2):
    import random

    rng = random.Random(seed)

    def _fault_type(fault_id: str) -> str:
        return fault_id.rsplit("_", 1)[-1]

    exp_to_indices = defaultdict(list)
    for i, fid in enumerate(ds.fault_ids):
        exp_to_indices[fid].append(i)

    all_experiments = list(exp_to_indices.keys())
    total_exps = len(all_experiments)
    val_ratio = (1 - train_ratio) / 2
    target_train_count = round(total_exps * train_ratio)
    target_val_count = round(total_exps * val_ratio)
    target_test_count = total_exps - target_train_count - target_val_count

    remaining_exps = defaultdict(list)
    for exp in all_experiments:
        remaining_exps[_fault_type(exp)].append(exp)

    train_exps = []
    val_exps = []
    test_exps = []

    for _ in range(
        min_train_size
    ):  # TODO: this is unnecessary remove it, priorrity types should for test most impotantly, since we don't train the model on fault types
        priority_ftypes = [ft for ft, exps in remaining_exps.items() if len(exps) > 2]
        if priority_ftypes:
            ft = rng.choice(priority_ftypes)
            exp = rng.choice(remaining_exps[ft])
            train_exps.append(exp)
            remaining_exps[ft].remove(exp)
        else:
            available_ftypes = [
                ft for ft, exps in remaining_exps.items() if len(exps) > 0
            ]
            if not available_ftypes:
                break
            ft = rng.choice(available_ftypes)
            exp = rng.choice(remaining_exps[ft])
            train_exps.append(exp)
            remaining_exps[ft].remove(exp)

    for ft, exps in remaining_exps.items():
        rng.shuffle(exps)
        if len(exps) >= 2:
            test_exps.append(exps.pop())
            val_exps.append(exps.pop())
        elif len(exps) == 1:
            test_exps.append(exps.pop())

    leftovers = []
    for exps in remaining_exps.values():
        leftovers.extend(exps)

    rng.shuffle(leftovers)

    for exp in leftovers:
        defns = [
            ("train", target_train_count - len(train_exps)),
            ("val", target_val_count - len(val_exps)),
            ("test", target_test_count - len(test_exps)),
        ]
        defns.sort(key=lambda x: x[1], reverse=True)
        best_split = defns[0][0]

        if best_split == "train":
            train_exps.append(exp)
        elif best_split == "val":
            val_exps.append(exp)
        else:
            test_exps.append(exp)

    train_idx, val_idx, test_idx = [], [], []
    for exp in train_exps:
        train_idx.extend(exp_to_indices[exp])
    for exp in val_exps:
        val_idx.extend(exp_to_indices[exp])
    for exp in test_exps:
        test_idx.extend(exp_to_indices[exp])

    if len(train_idx) < min_train_size:
        print(
            f"[WARNING] get_fault_type_splits: train set has only "
            f"{len(train_idx)} samples, below min_train_size={min_train_size}"
        )

    return (
        Subset(ds, train_idx),
        Subset(ds, val_idx),
        Subset(ds, test_idx),
    )


def sample_split(
    ds,
    seed=42,
    train_ratio=0.6,
    min_train_size=5,
    test_gets_remainder=False,
):
    """
    Run-level split: for each experiment (fault_id), its repeated runs are
    individually shuffled and distributed across train / val / test
    according to train_ratio, so runs of the same experiment can land in
    different splits.

    Unlike get_fault_type_splits, which keeps every run of an experiment
    together in a single split, this spreads the runs of the same
    experiment across all three splits.

    Experiments with exactly 2 runs -> 1 train, 1 test (val gets none).
    Experiments with exactly 1 run  -> train only.
    """
    import random

    rng = random.Random(seed)

    exp_to_indices = defaultdict(list)
    for i, fid in enumerate(ds.fault_ids):
        exp_to_indices[fid].append(i)

    train_idx, val_idx, test_idx = [], [], []

    for exp, idxs in exp_to_indices.items():
        shuffled = idxs[:]
        rng.shuffle(shuffled)
        n = len(shuffled)

        if n >= 3:
            # Reserve at least 1 run for val and 1 for test before handing
            # the rest to train, so train_ratio can never starve either split.
            n_train = max(1, min(round(n * train_ratio), n - 2))
            n_remaining = n - n_train
            if test_gets_remainder:
                n_val = n_remaining // 2
                n_test = n_remaining - n_val
            else:
                n_test = n_remaining // 2
                n_val = n_remaining - n_test

            train_idx.extend(shuffled[:n_train])
            test_idx.extend(shuffled[n_train : n_train + n_test])
            val_idx.extend(shuffled[n_train + n_test :])
        elif n == 2:
            train_idx.append(shuffled[0])
            test_idx.append(shuffled[1])
        else:  # n == 1
            train_idx.append(shuffled[0])

    if len(train_idx) < min_train_size:
        print(
            f"[WARNING] sample_split: train set has only "
            f"{len(train_idx)} samples, below min_train_size={min_train_size}"
        )

    return (
        Subset(ds, train_idx),
        Subset(ds, val_idx),
        Subset(ds, test_idx),
    )


def tuning_slice_indices(fault_ids, fraction, seed):
    """Indices of the tuning slice: a fixed random `fraction` of the runs of every experiment (fault_ids[i] of run i).
    The slice selects the hyperparameters and is kept out of the reported results (model/setup.py)."""
    import random

    if not 0.0 < fraction < 1.0:
        raise ValueError(f"tuning_fraction must be in (0, 1), got {fraction}")
    rng = random.Random(seed)
    exp_to_indices = defaultdict(list)
    for i, fid in enumerate(fault_ids):
        exp_to_indices[fid].append(i)
    chosen = []
    for exp in sorted(exp_to_indices):
        chosen += rng.sample(exp_to_indices[exp], round(fraction * len(exp_to_indices[exp])))
    return sorted(chosen)


CV_NUM_PARTITIONS = 3
# Fold k trains on partition (k + TRAIN) % 3, validates on (k + VAL) % 3 and
# tests on (k + TEST) % 3, so over the three folds every partition is used
# exactly once for each role.
_CV_ROLE_OFFSETS = {"train": 0, "val": 1, "test": 2}


def cv_partitions(ds, seed):
    """
    Split the dataset into CV_NUM_PARTITIONS disjoint partitions of run
    indices, stratified by experiment (fault_id): the runs of every
    experiment are shuffled and dealt round-robin over the partitions. The
    dealing position carries over from one experiment to the next, so
    experiments with fewer runs than partitions still leave the partition
    sizes balanced overall.
    """
    import random

    if seed is None:
        raise ValueError("cv_partitions requires a seed so every fold sees the same partitions")
    rng = random.Random(seed)

    exp_to_indices = defaultdict(list)
    for i, fid in enumerate(ds.fault_ids):
        exp_to_indices[fid].append(i)

    partitions = [[] for _ in range(CV_NUM_PARTITIONS)]
    position = 0
    for exp in sorted(exp_to_indices):
        shuffled = exp_to_indices[exp][:]
        rng.shuffle(shuffled)
        for idx in shuffled:
            partitions[position % CV_NUM_PARTITIONS].append(idx)
            position += 1

    empty = [p for p, idxs in enumerate(partitions) if not idxs]
    if empty:
        raise ValueError(
            f"cv_partitions: dataset has {len(ds.fault_ids)} runs, too few to "
            f"fill {CV_NUM_PARTITIONS} partitions (empty: {empty})"
        )
    return partitions


def cv_fold_split(ds, seed, fold):
    """Train/val/test Subsets for cross-validation fold `fold` (0..2)."""
    if fold not in range(CV_NUM_PARTITIONS):
        raise ValueError(f"fold must be in 0..{CV_NUM_PARTITIONS - 1}, got {fold}")
    partitions = cv_partitions(ds, seed)
    roles = {
        role: partitions[(fold + offset) % CV_NUM_PARTITIONS]
        for role, offset in _CV_ROLE_OFFSETS.items()
    }
    return (
        Subset(ds, roles["train"]),
        Subset(ds, roles["val"]),
        Subset(ds, roles["test"]),
    )


def get_fault_type_splits_old(ds, seed=42, train_ratio=0.6, min_train_size=5):
    import random

    rng = random.Random(seed)

    # ------------------------------------------------------------------
    # 1. Map each sample index → experiment name, and derive fault type
    # ------------------------------------------------------------------
    # fault_id examples: "ts-auth-service_mem", "ts-order-service_socket"
    # fault type  = everything after the last '_'
    # experiment  = the full fault_id string (groups all repeat runs)
    def _fault_type(fault_id: str) -> str:
        return fault_id.rsplit("_", 1)[-1]

    # experiment_name → list of sample indices
    exp_to_indices: dict = defaultdict(list)
    for i, fid in enumerate(ds.fault_ids):
        exp_to_indices[fid].append(i)

    # fault type → list of experiment names
    ftype_to_exps: dict = defaultdict(list)
    for exp_name in exp_to_indices:
        ftype_to_exps[_fault_type(exp_name)].append(exp_name)

    # ------------------------------------------------------------------
    # 2. Assign experiments to splits, per fault type
    # ------------------------------------------------------------------
    train_idx, val_idx, test_idx = [], [], []

    for ftype, exps in ftype_to_exps.items():
        shuffled_exps = exps[:]
        rng.shuffle(shuffled_exps)
        n = len(shuffled_exps)

        if n == 1:
            # Only one experiment → must appear in val AND test; skip train
            val_idx.extend(exp_to_indices[shuffled_exps[0]])
            test_idx.extend(exp_to_indices[shuffled_exps[0]])
        elif n == 2:
            # Reserve one each for val and test; nothing for train
            val_idx.extend(exp_to_indices[shuffled_exps[0]])
            test_idx.extend(exp_to_indices[shuffled_exps[1]])
        else:
            # n >= 3: reserve 1 for val, 1 for test, rest split for train
            val_exp = shuffled_exps[0]
            test_exp = shuffled_exps[1]
            remaining = shuffled_exps[2:]

            val_idx.extend(exp_to_indices[val_exp])
            test_idx.extend(exp_to_indices[test_exp])

            # From the remaining experiments, use train_ratio fraction
            n_train_exps = max(0, round(len(remaining) * train_ratio))
            # Shuffle remaining so selection is random
            rng.shuffle(remaining)
            for exp in remaining[:n_train_exps]:
                train_idx.extend(exp_to_indices[exp])
            # Leftover remaining experiments go to val/test equally
            leftover = remaining[n_train_exps:]
            for j, exp in enumerate(leftover):
                if j % 2 == 0:
                    val_idx.extend(exp_to_indices[exp])
                else:
                    test_idx.extend(exp_to_indices[exp])

    if len(train_idx) < min_train_size:
        print(
            f"[WARNING] get_fault_type_splits: train set has only "
            f"{len(train_idx)} samples, below min_train_size={min_train_size}"
        )

    return (
        Subset(ds, train_idx),
        Subset(ds, val_idx),
        Subset(ds, test_idx),
    )


def get_processed_path(
    original_path: Union[str, Path], processed_root: Union[str, Path]
):
    """
    Finds the equivalent folder of the original data folder in the processed_data folder.

    Example:
    data/RE2-TT/fault_type/run_id -> processed_data/RE2/RE2-TT/fault_type/run_id
    """
    original_path = Path(original_path)
    processed_root = Path(processed_root)

    # The experiment folder is expected to be in the format PHASE-SYSTEM (e.g., RE2-TT)
    # We need to find which part of the path is the experiment folder.
    # We'll search backwards from the run folder.

    parts = original_path.parts
    exp_idx = -1
    for i, part in enumerate(parts):
        if "-" in part and any(p in part for p in ["RE", "SS"]):
            exp_idx = i
            break

    if exp_idx == -1:
        # Fallback to simple relative path if structure is unexpected
        return processed_root / original_path.name

    experiment_name = parts[exp_idx]
    phase = experiment_name.split("-")[0]

    # Path from experiment folder onwards
    sub_path = Path(*parts[exp_idx:])

    return processed_root / phase / sub_path


def get_original_path(
    processed_path: Union[str, Path], original_root: Union[str, Path]
):
    """
    Finds the equivalent folder of the processed data folder in the original data folder.

    Example:
    processed_data/RE2/RE2-TT/fault_type/run_id -> data/RE2-TT/fault_type/run_id
    """
    processed_path = Path(processed_path)
    original_root = Path(original_root)

    parts = processed_path.parts
    exp_idx = -1
    for i, part in enumerate(parts):
        if "-" in part and any(p in part for p in ["RE", "SS"]):
            exp_idx = i
            break

    if exp_idx == -1:
        return original_root / processed_path.name

    sub_path = Path(*parts[exp_idx:])
    return original_root / sub_path


def write_report_nan(
    save_folder: Path,
    fault_folder: Path,
    nan_metrics: dict,
    nan_trace: dict,
    nan_fused: dict,
):
    """
    Write a human-readable NaN report to ``save_folder/nan_report.txt``.
    Reports NaN counts per column for metrics, traces, and the fused DataFrame,
    all measured BEFORE fillna so you can see the real extent of missing data.
    """
    save_folder = Path(save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)
    report_path = save_folder / "nan_report.txt"

    def _fmt_section(stats: dict) -> str:
        lines = []
        label = stats.get("label", "unknown")
        shape = stats.get("shape", ("?", "?"))
        total = stats.get("total_nans", 0)
        cols = stats.get("cols_with_nans", {})
        lines.append(f"[{label}]")
        lines.append(f"  Shape : {shape[0]} rows × {shape[1]} cols")
        lines.append(f"  Total NaNs : {total}")
        if cols:
            lines.append(f"  Columns with NaNs ({len(cols)}):")
            for col, cnt in cols.items():
                lines.append(f"    {col:<60s}  {cnt:>6d}")
        else:
            lines.append("  No NaN values found ✓")
        return "\n".join(lines)

    with open(report_path, "w") as f:
        f.write(f"NaN Report — {fault_folder}\n")
        f.write("=" * 70 + "\n\n")
        f.write(_fmt_section(nan_metrics) + "\n\n")
        f.write(_fmt_section(nan_trace) + "\n\n")
        f.write(_fmt_section(nan_fused) + "\n")


def get_split_report(train_ds, val_ds, test_ds, original_ds) -> str:
    """
    Build a human-readable report of which samples (fault_id / run_id)
    were assigned to each split (train / val / test).

    Parameters
    ----------
    train_ds, val_ds, test_ds : torch.utils.data.Subset
        Subsets returned by a split function.  Each exposes ``.indices``.
    original_ds : SequenceDataset
        The full dataset; must expose ``.fault_ids`` and ``.run_ids``.

    Returns
    -------
    str  — formatted, ready to write to a file.
    """
    lines = []
    lines.append("=" * 70)
    lines.append("Split Sample Report")
    lines.append("=" * 70)

    split_info = {
        "train": getattr(train_ds, "indices", []),
        "val": getattr(val_ds, "indices", []),
        "test": getattr(test_ds, "indices", []),
    }

    for split_name, indices in split_info.items():
        lines.append(f"\n[{split_name.upper()}]  ({len(indices)} samples)")
        lines.append(f"  {'#':<5}  {'fault_id':<45}  run_id")
        lines.append("  " + "-" * 70)
        for rank, idx in enumerate(sorted(indices), start=1):
            fault_id = (
                original_ds.fault_ids[idx]
                if idx < len(original_ds.fault_ids)
                else "n/a"
            )
            run_id = (
                original_ds.run_ids[idx] if idx < len(original_ds.run_ids) else "n/a"
            )
            lines.append(f"  {rank:<5}  {fault_id:<45}  {run_id}")

    lines.append("\n" + "=" * 70 + "\n")
    return "\n".join(lines)


def calibration_indices(n_val, fraction, seed):
    """Fixed random `fraction` of the n_val validation runs used for calibration
    (input normalization, score references and the detection threshold)."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"calibration fraction must be in (0, 1], got {fraction}")
    n_calib = round(fraction * n_val)
    if n_calib < 1:
        raise ValueError(f"calibration fraction {fraction} selects no run out of {n_val} val runs")
    rng = np.random.default_rng(int(seed))
    return sorted(rng.choice(n_val, size=n_calib, replace=False).tolist())
