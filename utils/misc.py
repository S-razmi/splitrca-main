import pandas as pd
from datetime import datetime, timezone
from copy import deepcopy
from typing import Union
from collections import defaultdict
from torch.utils.data import Subset
import torch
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
    # We enforce processing one sample at a time since client.py expects it
    sample = batch[0]
    seq_len = len(sample)
    batched_seq = []
    for t in range(seq_len):
        g_t = deepcopy(sample[t])
        g_t.y = g_t.y.view(-1)  # normalize shape
        batched_seq.append(g_t)
    return batched_seq


_BASELINE_NON_METRIC_PREFIXES = (
    "log_volume",
    "template_entropy",
    "num_templates",
    "trace",
)


def _is_baseline_metric_feature(name: str) -> bool:
    for prefix in _BASELINE_NON_METRIC_PREFIXES:
        if name == prefix or name.startswith(prefix):
            return False
    return True


def _convert_mem_features_to_mb(x: torch.Tensor, feature_names):
    mem_indices = [
        i
        for i, name in enumerate(feature_names)
        if name == "mem" or str(name).endswith("_mem")
    ]
    if mem_indices:
        x = x.clone()
        x[:, mem_indices] = x[:, mem_indices] / 1e6
    return x


def _preprocess_sequence_like_baseline(item, clamp=10.0):
    if not item:
        return []

    feature_names = list(item[0].feature_names)
    metric_feature_indices = [
        i
        for i, name in enumerate(feature_names)
        # if _is_baseline_metric_feature(name)
    ]
    if not metric_feature_indices:
        return []

    kept_feature_names = [feature_names[i] for i in metric_feature_indices]

    ordered_nodes = sorted(
        item[0].node_info.items(),
        key=lambda node_and_info: node_and_info[1][0],
    )
    service_nodes = [
        (name, int(info[0])) for name, info in ordered_nodes if float(info[1]) == 1.0
    ]
    if not service_nodes:
        return []

    service_names = [name for name, _ in service_nodes]
    service_indices = [idx for _, idx in service_nodes]
    new_node_info = {name: [new_idx, 1.0] for new_idx, name in enumerate(service_names)}

    processed_item = []
    for graph in item:
        new_graph = graph.clone()
        x = graph.x[service_indices][:, metric_feature_indices]
        x = _convert_mem_features_to_mb(x, kept_feature_names)

        new_graph.x_orig = x.clone()
        new_graph.x = x
        new_graph.feature_names = kept_feature_names
        new_graph.node_info = new_node_info
        processed_item.append(new_graph)

    normal_graphs = [g.x_orig for g in processed_item if g.y.item() == 0]
    if not normal_graphs:
        normal_graphs = [g.x_orig for g in processed_item]

    normal_stack = torch.stack(normal_graphs, dim=0)
    mean = normal_stack.mean(dim=0)
    std = normal_stack.std(dim=0).clamp_min(1e-5)

    for graph in processed_item:
        graph.x = ((graph.x_orig - mean) / std).clamp(-clamp, clamp)

    return processed_item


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


def normalize_dataset_per_fault_zscore(
    train_ds,
    val_ds,
    test_ds,
):
    """
    Per-experiment min-max normalization.

    For each fault experiment (sequence), min and max are computed across ALL
    timesteps of that sequence (globally, not per sliding window).  Every graph
    in the sequence is then rescaled to [0, 1] using those values.

    This keeps each experiment self-contained: no information leaks between
    different fault runs, and no dependency on a look-back window size.
    """
    eps = 1e-8

    def func(ds):
        norm_ds = []
        for item in ds:
            if not item:
                norm_ds.append(item)
                continue

            # [T, num_nodes, num_features] — all timesteps in this experiment
            x = item.x

            # per (node, feature) min/max across the time axis
            x_mean = x.mean(dim=0)  # [num_nodes, num_features]
            x_std = x.std(dim=0)  # [num_nodes, num_features]
            denom = x_std + eps

            normalized_item = []
            item_normalized = item.clone()
            item_normalized.x_orig = item.x.clone()
            item_normalized.x = (item_normalized.x - x_mean) / denom
            normalized_item.append(item_normalized)

            norm_ds.append(normalized_item)
        return norm_ds

    return func(train_ds), func(val_ds), func(test_ds)


def normalize_dataset_per_fault_minmax(
    train_ds,
    val_ds,
    test_ds,
):
    """
    Per-experiment min-max normalization.

    For each fault experiment (sequence), min and max are computed across ALL
    timesteps of that sequence (globally, not per sliding window).  Every graph
    in the sequence is then rescaled to [0, 1] using those values.

    This keeps each experiment self-contained: no information leaks between
    different fault runs, and no dependency on a look-back window size.
    """
    eps = 1e-8

    def func(ds):
        norm_ds = []
        for item in ds:
            if not item:
                norm_ds.append(item)
                continue

            # [T, num_nodes, num_features] — all timesteps in this experiment
            x = item.x

            # per (node, feature) min/max across the time axis
            x_min = x.amin(dim=0)  # [num_nodes, num_features]
            x_max = x.amax(dim=0)  # [num_nodes, num_features]
            denom = (x_max - x_min).clamp_min(eps)

            normalized_item = []
            item_normalized = item.clone()
            item_normalized.x_orig = item.x.clone()
            item_normalized.x = (item_normalized.x - x_min) / denom
            normalized_item.append(item_normalized)

            norm_ds.append(normalized_item)
        return norm_ds

    return func(train_ds), func(val_ds), func(test_ds)


def normalize_dataset(
    train_ds, val_ds, test_ds, use_logs, use_traces, use_metrics, window_size
):
    def func(ds):
        norm_ds = []

        for item in ds:
            normalized_item = []

            for start_index in range(len(item) - window_size):

                window_graphs = item[start_index : start_index + window_size]

                x_window = torch.stack([g.x for g in window_graphs], dim=0)

                mean = x_window.mean(dim=0)
                std = x_window.std(dim=0).clamp_min(1e-5)

                graph = item[start_index + window_size].clone()

                graph.x_orig = graph.x.clone()  # save original before normalising
                graph.x = (graph.x - mean) / std
                graph.x = graph.x.clamp(-10, 10)

                normalized_item.append(graph)

            norm_ds.append(normalized_item)

        return norm_ds

    return func(train_ds), func(val_ds), func(test_ds)


def preprocess_dataset_like_baseline(
    train_ds,
    val_ds,
    test_ds,
):
    """
    Build per-sequence tensors that match the baseline metric preprocessing:
    keep only service nodes and metric features, convert memory to MB, and
    normalise each sample with statistics from its pre-injection segment.
    """

    def func(ds):
        processed_ds = []
        for item in ds:
            processed_ds.append(_preprocess_sequence_like_baseline(item))
        return processed_ds

    return func(train_ds), func(val_ds), func(test_ds)


def normalize_dataset_old(train_ds, val_ds, test_ds):
    features = []

    def func(ds):
        norm_ds = []
        for item in ds:
            normal_samples = [g.x for g in item if g.y.item() == 0]
            features.extend(normal_samples)
            mean = torch.cat(features, dim=0).mean(dim=0)
            std = torch.cat(features, dim=0).std(dim=0)
            std[std == 0] = 1.0e-5
            normalized_item = []
            for graph in item:
                new_graph = graph.clone()
                new_graph.x = (new_graph.x - mean) / std
                new_graph.x = new_graph.x.clip(-10, 10)
                normalized_item.append(new_graph)
            norm_ds.append(normalized_item)
        return norm_ds

    norm_train_ds = func(train_ds)
    norm_val_ds = func(val_ds)
    norm_test_ds = func(test_ds)
    return norm_train_ds, norm_val_ds, norm_test_ds


def normalize_dataset_old(train_ds, val_ds, test_ds, use_logs, use_traces, use_metrics):
    features = []
    start_index = 0 if use_traces else 4
    end_index = -1 if use_logs else -3
    indices = (start_index, end_index)
    for item in train_ds:
        normal_samples = [
            g.x[:, indices[0] : indices[1]] for g in item if g.y.item() == 0
        ]
        features.extend(normal_samples)
    mean = torch.cat(features, dim=0).mean(dim=0)
    std = torch.cat(features, dim=0).std(dim=0)
    std[std == 0] = 1.0e-5
    norm_train_ds = []
    for item in train_ds:
        normalized_item = []
        for graph in item:
            new_graph = graph.clone()
            new_graph.x = (new_graph.x[:, indices[0] : indices[1]] - mean) / std
            new_graph.x = new_graph.x.clip(-10, 10)
            normalized_item.append(new_graph)
        norm_train_ds.append(normalized_item)
    norm_val_ds = []
    for item in val_ds:
        normalized_item = []
        for graph in item:
            new_graph = graph.clone()
            new_graph.x = (new_graph.x[:, indices[0] : indices[1]] - mean) / std
            new_graph.x = new_graph.x.clip(-10, 10)
            normalized_item.append(new_graph)
        norm_val_ds.append(normalized_item)
    norm_test_ds = []
    for item in test_ds:
        normalized_item = []
        for graph in item:
            new_graph = graph.clone()
            new_graph.x = (new_graph.x[:, indices[0] : indices[1]] - mean) / std
            new_graph.x = new_graph.x.clip(-10, 10)
            normalized_item.append(new_graph)
        norm_test_ds.append(normalized_item)
    return norm_train_ds, norm_val_ds, norm_test_ds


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
