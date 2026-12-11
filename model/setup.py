from pathlib import Path
import json
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from model.models import (
    NodeLocalModel,
    NodeDummyModel,
    NodeZScoreModel,
    NodeTCNModel,
    Globalsplitrca,
    GlobalTCNsplitrca,
    NodeGRUModel,
    GlobalGRUsplitrca,
    NodeLSTMModel,
    NodeProbLSTMModel,
    GlobalLSTMsplitrca,
    GlobalProbLSTMsplitrca,
    NodeTransformerModel,
    GlobalTransformersplitrca,
)
from model.server import Server
from model.client import RCAClient
from utils.dataset import FaultsDataset, run_names
from preprocess.misc import (
    get_fault_grouped_splits,
    get_fault_type_splits,
    sample_split,
    cv_fold_split,
    tuning_slice_indices,
    collate_sequence,
    get_split_report,
    calibration_indices,
)
from preprocess.log_features import fill_fold_log_features
from preprocess.data_normalization import (
    normalize_dataset_per_dataset_robust,
    normalize_dataset_per_run,
    normalize_dataset_per_fault_diff,
    normalize_dataset_per_dataset_zscore,
    normalize_dataset_first_n_zscore,
    normalize_dataset_calib,
)

warnings.filterwarnings("ignore")


def _manifest_splits(dataset_dir: Path, dataset: FaultsDataset):
    manifest_path = dataset_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    rows = manifest.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Manifest has no non-empty cases list: {manifest_path}")
    split_by_run = {}
    for row in rows:
        if set(row) != {"event_id", "root_cause", "fault_type", "inject_time", "split"}:
            raise ValueError(f"Unexpected manifest case schema: {sorted(row)}")
        run = row["event_id"]
        split = row["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid split {split!r} for {run}")
        if run in split_by_run:
            raise ValueError(f"Duplicate event ID in manifest: {run}")
        split_by_run[run] = split
    if set(dataset.run_ids) != set(split_by_run):
        missing = sorted(set(dataset.run_ids) - set(split_by_run))
        extra = sorted(set(split_by_run) - set(dataset.run_ids))
        raise ValueError(
            f"Manifest/dataset run mismatch; missing={missing}, extra={extra}"
        )
    indices = {"train": [], "validation": [], "test": []}
    for idx, run in enumerate(dataset.run_ids):
        indices[split_by_run[run]].append(idx)
    empty = [name for name, values in indices.items() if not values]
    if empty:
        raise ValueError(f"Manifest produced empty split(s): {empty}")
    return (
        Subset(dataset, indices["train"]),
        Subset(dataset, indices["validation"]),
        Subset(dataset, indices["test"]),
    )


def prepare_datasets(dataset, args, seed, cv_fold, exclude_features):
    """
    Load, split, and normalise a single dataset directory with the settings in `args` (the config).
    Returns splitedData = {dataset_name: {"train": ..., "val": ..., "test": ...}}

    seed: split seed; cv_fold: None for the split of args.split_source, otherwise the
    cross-validation fold (0..2, preprocess.misc.cv_fold_split). exclude_features is passed
    separately because tuning scripts use their own lists.
    """
    dataset_dir = Path(dataset)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    # Tuning slice (tuning_fraction > 0): runs that select the hyperparameters (scripts/tune_*.py).
    # data_part report = every other run, tuning = only the slice. Only the kept runs are loaded and split.
    if args.data_part not in ("report", "tuning"):
        raise ValueError(f"data_part must be 'report' or 'tuning', got {args.data_part!r}")
    only_runs = None
    if args.tuning_fraction > 0:
        runs = run_names(dataset_dir, args.excluded_runs)
        in_slice = set(tuning_slice_indices([r.split("/")[0] for r in runs], args.tuning_fraction, args.tuning_seed))
        only_runs = {r for i, r in enumerate(runs) if (i in in_slice) == (args.data_part == "tuning")}
        print(f"  Tuning slice: {len(in_slice)} of {len(runs)} runs; data_part {args.data_part} keeps {len(only_runs)}")
    elif args.data_part == "tuning":
        raise ValueError("data_part 'tuning' needs tuning_fraction > 0")

    dataset = FaultsDataset(
        dataset_dir,
        from_cache=args.from_cache,
        input_freq=args.input_freq,
        exclude_features=exclude_features,
        use_logs=args.use_logs,
        use_traces=args.use_traces,
        use_metrics=args.use_metrics,
        excluded_runs=args.excluded_runs,
        call_features=args.call_features,
        only_runs=only_runs,
    )
    if len(dataset) == 0:
        raise ValueError(f"{dataset_dir.name}: dataset is empty")

    if cv_fold is not None:
        train_ds, val_ds, test_ds = cv_fold_split(dataset, seed=seed, fold=cv_fold)
    elif args.split_source == "manifest":
        train_ds, val_ds, test_ds = _manifest_splits(dataset_dir, dataset)
    elif args.split_source == "random":
        train_ds, val_ds, test_ds = sample_split(
            dataset,
            seed=seed,
            train_ratio=args.split_ratio,
            test_gets_remainder=args.split_test_gets_remainder,
        )
    else:
        raise ValueError(f"split_source must be 'manifest' or 'random', got {args.split_source!r}")

    # Fold-dependent log features: normal data = the train runs' pre-fault steps.
    fill_fold_log_features(train_ds, [val_ds, test_ds])

    # Build a split report BEFORE normalization (indices still line up with the raw dataset)
    split_report = get_split_report(train_ds, val_ds, test_ds, dataset)

    normalization = args.normalization
    if normalization in ("zscore", "minmax", "rolling"):
        train_ds, val_ds, test_ds = normalize_dataset_per_run(
            train_ds, val_ds, test_ds, method=normalization,
            window_size=args.normalization_window_size,
        )
    elif normalization == "diff":
        train_ds, val_ds, test_ds = normalize_dataset_per_fault_diff(
            train_ds, val_ds, test_ds
        )
    elif normalization == "per_dataset_robust":
        train_ds, val_ds, test_ds = normalize_dataset_per_dataset_robust(
            train_ds,
            val_ds,
            test_ds,
            margin=args.normalization_margin_steps,
        )
    elif normalization == "per_dataset_zscore":
        if args.spread_floor_frac is None:
            raise ValueError(
                "spread_floor_frac is required for normalization='per_dataset_zscore'"
            )
        train_ds, val_ds, test_ds = normalize_dataset_per_dataset_zscore(
            train_ds,
            val_ds,
            test_ds,
            spread_floor_frac=args.spread_floor_frac,
            margin=args.normalization_margin_steps,
            baseline_window=args.baseline_window,
            use_run_correction=args.normalization_use_run_correction,
            use_train_global=args.normalization_use_train_global,
            use_asinh=args.normalization_use_asinh,
        )
    elif normalization in ("calib_zscore", "calib_minmax"):
        calib = calibration_indices(len(val_ds), float(args.ad_calib_fraction), args.seed)
        train_ds, val_ds, test_ds = normalize_dataset_calib(
            train_ds, val_ds, test_ds, calib, method=normalization.removeprefix("calib_")
        )
    elif normalization == "per_dataset_first_n_score":
        train_ds, val_ds, test_ds = normalize_dataset_first_n_zscore(
            train_ds,
            val_ds,
            test_ds,
        )
    elif normalization == "none":
        pass  # raw telemetry (used by the non-learned baselines/forecast)
    else:
        raise ValueError(f'Normalization method "{normalization}" not defined.')
    # collate_sequence processes exactly one sequence at a time (stateful rolling
    # window logic in client.py is incompatible with true batching).  Any
    # batch_size > 1 would silently drop all but the first sample per batch.
    if args.batch_size != 1:
        raise ValueError(
            f"batch_size={args.batch_size}: collate_sequence processes one sequence at a time; set batch_size: 1"
        )
    train_loader = DataLoader(
        train_ds, batch_size=1, shuffle=True, collate_fn=collate_sequence
    )
    # Fixed-order view of the same train split, used for evaluation/diagnostics
    # (client.evaluate(loader_name=...)). `train_loader` reshuffles on every
    # iteration, so its enumerate()-based sample_idx has no stable identity
    # across rounds — unusable for keying per-sample diagnostic dumps.
    train_eval_loader = DataLoader(
        train_ds, batch_size=1, shuffle=False, collate_fn=collate_sequence
    )

    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, collate_fn=collate_sequence
    )
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False, collate_fn=collate_sequence
    )

    print(
        f"✅ {dataset_dir.name}: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test samples"
    )
    return {
        dataset_dir.name: {
            "train": train_loader,
            "train_eval": train_eval_loader,
            "val": val_loader,
            "test": test_loader,
            "split_report": split_report,
        }
    }


def collect_all_nodes(train_loader):
    """
    Scan ALL training samples to build the full union of service-node names.
    A node needs at least one available feature (node_feature_mask) in at least one training
    sample; without one it has no data to train its model on and is left out (printed).
    Returns a sorted list of service node names for a deterministic, stable ordering.
    """
    all_nodes, no_features = set(), set()
    for sample in train_loader:
        if not sample:
            continue
        node_info = sample[0].node_info
        mask = sample[0].node_feature_mask
        for name, info in node_info.items():
            if info[1] == 1:  # is_service_node flag
                (all_nodes if mask[info[0]].any() else no_features).add(name)
    no_features -= all_nodes
    if no_features:
        print(f"  Left out {len(no_features)} service node(s) with no feature in any training "
              f"sample: {sorted(no_features)}")
    return sorted(all_nodes)


def collect_node_feature_indices(train_loader, require_every_case):
    """
    Scan training samples and return, for each service node, the list of feature
    indices (into g.x) that are actually available for that node.

    Availability is determined by the node_feature_mask stored in each Data object.
    With require_every_case, a feature is kept for a node only when it is
    available for that node in every training sample (intersection), so no
    model ever reads a placeholder value. Otherwise the union across samples is
    used so that any feature observed at least once for a node is included.

    Returns:
        dict[str, list[int]]  — {node_name: [feature_idx, ...]}
        Empty dict if no sample carries a node_feature_mask (backward-compat fallback).
    """
    node_masks: dict = {}
    node_sample_counts: dict = {}
    sample_count = 0
    for sample in train_loader:
        sample_count += 1
        node_info = sample[0].node_info
        mask = sample[0].node_feature_mask
        mask_np = mask.cpu().numpy()  # [N, F_total]
        for name, info in node_info.items():
            if info[1] == 1:  # service nodes only
                node_idx = info[0]
                node_mask = mask_np[node_idx]  # [F_total] bool
                node_sample_counts[name] = node_sample_counts.get(name, 0) + 1
                if name not in node_masks:
                    node_masks[name] = node_mask.copy()
                elif require_every_case:
                    node_masks[name] = node_masks[name] & node_mask
                else:
                    node_masks[name] = node_masks[name] | node_mask
    if require_every_case:
        absent = sorted(
            name for name, count in node_sample_counts.items() if count != sample_count
        )
        if absent:
            raise ValueError(
                f"Nodes absent from some training samples cannot use per-case "
                f"feature intersection: {absent}"
            )
        empty = sorted(name for name, mask in node_masks.items() if not mask.any())
        if empty:
            raise ValueError(
                f"No feature is available in every training sample for nodes: {empty}"
            )
    return {name: np.where(mask)[0].tolist() for name, mask in node_masks.items()}


def validate_node_feature_availability(loader, node_feature_indices, split_name):
    """Raise when a sample of `loader` lacks a feature a node model was fit on."""
    for sample in loader:
        sample = sample[0]
        mask_np = sample.node_feature_mask.cpu().numpy()
        for name, feat_idx in node_feature_indices.items():
            if name not in sample.node_info:
                raise ValueError(f"{split_name} sample {sample.run} has no node {name}")
            node_mask = mask_np[sample.node_info[name][0]]
            missing = [idx for idx in feat_idx if not node_mask[idx]]
            if missing:
                names = [sample.feature_names[idx] for idx in missing]
                raise ValueError(
                    f"{split_name} sample {sample.run} lacks {len(missing)} feature(s) "
                    f"that node {name} was trained on: {names}"
                )


def setup_devices(splited_data, args):
    idx_clients = {}
    clients = []
    num_node_features = None
    for idx, ds in enumerate(splited_data.keys()):
        idx_clients[idx] = ds
        dataloaders = dict(splited_data[ds])

        # Pull out the split report (not a loader, don't pass to DataLoader)
        split_report = dataloaders.pop("split_report", None)

        # Peek at one sample just to get feature dimension (any sample is fine)
        first_seq = next(iter(splited_data[ds]["train"]))
        num_node_features = first_seq[-1].x.size(2)

        # --- Discover ALL service nodes across the entire training set ---
        node_registry = collect_all_nodes(splited_data[ds]["train"])
        numb_of_nodes = len(node_registry)
        print(f"  [{ds}] Node registry ({len(node_registry)} service nodes)")

        # --- Per-node available feature indices (empty dict = use all features) ---
        require_every_case = args.features_in_every_case
        node_feature_indices = collect_node_feature_indices(
            splited_data[ds]["train"], require_every_case=require_every_case
        )
        if require_every_case:
            for split_name in ("val", "test"):
                validate_node_feature_availability(
                    splited_data[ds][split_name], node_feature_indices, split_name
                )
            feature_names = first_seq[-1].feature_names
            for name in node_registry:
                used = set(node_feature_indices[name])
                trace_used = sum(feature_names[idx].startswith("trace") for idx in used)
                print(
                    f"  [{ds}] {name}: {len(used)} features in every training case "
                    f"({trace_used} trace, {len(used) - trace_used} metric)"
                )
        feat_counts = {
            n: len(node_feature_indices[n])
            for n in node_registry
            if n in node_feature_indices
        }
        print(
            f"  [{ds}] Per-node feature counts: min={min(feat_counts.values(), default=num_node_features)} "
            f"max={max(feat_counts.values(), default=num_node_features)} (global={num_node_features})"
        )

        # --- Build one model + optimizer per registered node ---
        node_models = {}
        node_optimizers = {}
        node_schedulers = {}
        for name in node_registry:
            feat_indices = node_feature_indices.get(name)
            node_feat_count = (
                len(feat_indices) if feat_indices is not None else num_node_features
            )
            if args.model in ("splitrca", "per_node_local"):
                m = NodeLocalModel(node_feat_count, args.hidden, horizon=args.horizon)
            elif args.model in ("dummy", "per_node_dummy"):
                m = NodeDummyModel(node_feat_count, args.hidden, horizon=args.horizon)
            elif args.model == "zscore":
                if args.normalization != "per_dataset_zscore":
                    raise ValueError(
                        f"model zscore needs normalization per_dataset_zscore, got {args.normalization!r}"
                    )
                m = NodeZScoreModel(node_feat_count, horizon=args.horizon)
            elif args.model == "tcn":
                m = NodeTCNModel(
                    node_feat_count,
                    hidden_dim=args.hidden,
                    num_levels=args.tcn_levels,
                    kernel_size=args.tcn_kernel,
                    dropout=args.tcn_dropout,
                    horizon=args.horizon,
                )
            elif args.model == "gru":
                m = NodeGRUModel(
                    node_feat_count,
                    hidden_dim=args.hidden,
                    num_layers=args.gru_layers,
                    dropout=args.gru_dropout,
                    horizon=args.horizon,
                )
            elif args.model == "lstm":
                m = NodeLSTMModel(
                    node_feat_count,
                    hidden_dim=args.hidden,
                    num_layers=args.lstm_layers,
                    dropout=args.lstm_dropout,
                    horizon=args.horizon,
                )
            elif args.model == "problstm":
                m = NodeProbLSTMModel(
                    node_feat_count,
                    hidden_dim=args.hidden,
                    num_layers=args.lstm_layers,
                    dropout=args.lstm_dropout,
                    horizon=args.horizon,
                )
            elif args.model == "transformer":
                m = NodeTransformerModel(
                    node_feat_count,
                    hidden_dim=args.hidden,
                    num_layers=args.transformer_layers,
                    nhead=args.transformer_nhead,
                    dropout=args.transformer_dropout,
                    horizon=args.horizon,
                )
            else:
                m = NodeLocalModel(node_feat_count, args.hidden, horizon=args.horizon)
            node_models[name] = m
            node_optimizers[name] = torch.optim.Adam(
                m.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            node_schedulers[name] = torch.optim.lr_scheduler.ReduceLROnPlateau(
                node_optimizers[name],
                mode="min",
                factor=args.lr_factor,
                patience=args.lr_patience,
            )

        clients.append(
            RCAClient(
                node_models,
                idx,
                ds,
                numb_of_nodes,
                dataloaders,
                node_optimizers,
                node_registry,
                args,
                split_report=split_report,
                node_feature_indices=node_feature_indices,
                node_schedulers=node_schedulers,
            )
        )

    # Server holds a global model shell (used only when enable_fl=True)
    if args.model == "tcn":
        smodel = GlobalTCNsplitrca(
            num_node_features,
            hidden_dim=args.hidden,
            num_levels=args.tcn_levels,
            kernel_size=args.tcn_kernel,
            dropout=args.tcn_dropout,
        )
    elif args.model == "gru":
        smodel = GlobalGRUsplitrca(
            num_node_features,
            hidden_dim=args.hidden,
            num_layers=args.gru_layers,
            dropout=args.gru_dropout,
        )
    elif args.model == "lstm":
        smodel = GlobalLSTMsplitrca(
            num_node_features,
            hidden_dim=args.hidden,
            num_layers=args.lstm_layers,
            dropout=args.lstm_dropout,
        )
    elif args.model == "problstm":
        smodel = GlobalProbLSTMsplitrca(
            num_node_features,
            hidden_dim=args.hidden,
            num_layers=args.lstm_layers,
            dropout=args.lstm_dropout,
        )
    elif args.model == "transformer":
        smodel = GlobalTransformersplitrca(
            num_node_features,
            hidden_dim=args.hidden,
            num_layers=args.transformer_layers,
            nhead=args.transformer_nhead,
            dropout=args.transformer_dropout,
        )
    else:
        smodel = Globalsplitrca(num_node_features, args.hidden)
    server = Server(smodel, args.device)
    return clients, server, idx_clients
