from pathlib import Path
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.models import (
    NodeLocalModel,
    NodeDummyModel,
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
from utils.dataset import FaultsDataset
from preprocess.misc import (
    get_fault_grouped_splits,
    get_fault_type_splits,
    sample_split,
    collate_sequence,
    get_split_report,
)
from preprocess.data_normalization import (
    normalize_dataset_per_dataset_robust,
    normalize_dataset_per_fault_zscore,
    normalize_dataset_per_fault_minmax,
    normalize_dataset_per_fault_roll_zscore,
    normalize_dataset_per_fault_diff,
    normalize_dataset_per_dataset_zscore,
    normalize_dataset_first_n_zscore,
)

warnings.filterwarnings("ignore")


def prepare_datasets(
    dataset,
    normalization_window_size,
    batch_size=1,
    seed=None,
    train_ratio=0.3,
    use_logs=True,
    use_traces=True,
    use_metrics=True,
    from_cache=False,
    input_freq="1min",
    exclude_features=None,
    normalization="window",
    baseline_window=150,
    spread_floor_frac=None,
    normalization_use_run_correction=True,
    normalization_use_train_global=True,
    normalization_use_asinh=True,
):
    """
    Load, split, and normalise a single dataset directory.
    Returns splitedData = {dataset_name: {"train": ..., "val": ..., "test": ...}}
    """
    dataset_dir = Path(dataset)
    if not dataset_dir.exists():
        print(f"⚠️ Skipping {dataset_dir}, not found")
        return {}

    dataset = FaultsDataset(
        dataset_dir,
        from_cache=from_cache,
        input_freq=input_freq,
        exclude_features=exclude_features,
        use_logs=use_logs,
        use_traces=use_traces,
        use_metrics=use_metrics,
    )
    if len(dataset) == 0:
        print(f"⚠️ {dataset_dir.name}: dataset is empty, skipping")
        return {}

    train_ds, val_ds, test_ds = sample_split(
        dataset,
        seed=seed,
        train_ratio=train_ratio,
        test_gets_remainder=dataset_dir.name == "AIOPS-2020",
    )

    # Build a split report BEFORE normalization (indices still line up with the raw dataset)
    split_report = get_split_report(train_ds, val_ds, test_ds, dataset)

    if normalization == "minmax":
        train_ds, val_ds, test_ds = normalize_dataset_per_fault_minmax(
            train_ds, val_ds, test_ds
        )
    elif normalization == "zscore":
        train_ds, val_ds, test_ds = normalize_dataset_per_fault_zscore(
            train_ds, val_ds, test_ds
        )
    elif normalization == "rolling":
        train_ds, val_ds, test_ds = normalize_dataset_per_fault_roll_zscore(
            train_ds,
            val_ds,
            test_ds,
            window_size=normalization_window_size,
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
        )
    elif normalization == "per_dataset_zscore":
        if spread_floor_frac is None:
            raise ValueError(
                "spread_floor_frac is required for normalization='per_dataset_zscore'"
            )
        train_ds, val_ds, test_ds = normalize_dataset_per_dataset_zscore(
            train_ds,
            val_ds,
            test_ds,
            spread_floor_frac=spread_floor_frac,
            baseline_window=baseline_window,
            use_run_correction=normalization_use_run_correction,
            use_train_global=normalization_use_train_global,
            use_asinh=normalization_use_asinh,
        )
    elif normalization == "per_dataset_first_n_score":
        train_ds, val_ds, test_ds = normalize_dataset_first_n_zscore(
            train_ds,
            val_ds,
            test_ds,
        )
    else:
        raise ValueError(f'Normalization method "{normalization}" not defined.')
    # collate_sequence processes exactly one sequence at a time (stateful rolling
    # window logic in client.py is incompatible with true batching).  Any
    # batch_size > 1 would silently drop all but the first sample per batch.
    if batch_size != 1:
        import warnings

        warnings.warn(
            f"batch_size={batch_size} is ignored: collate_sequence processes one "
            "sequence at a time. DataLoaders will use batch_size=1.",
            stacklevel=2,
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
    Returns a sorted list of service node names for a deterministic, stable ordering.
    """
    all_nodes = set()
    for sample in train_loader:
        if not sample:
            continue
        node_info = sample[0].get("node_info", {})
        for name, info in node_info.items():
            if info[1] == 1:  # is_service_node flag
                all_nodes.add(name)
    return sorted(all_nodes)


def collect_node_feature_indices(train_loader):
    """
    Scan training samples and return, for each service node, the list of feature
    indices (into g.x) that are actually available for that node.

    Availability is determined by the node_feature_mask stored in each Data object.
    The union of available features across all samples is used so that any feature
    observed at least once for a node is included.

    Returns:
        dict[str, list[int]]  — {node_name: [feature_idx, ...]}
        Empty dict if no sample carries a node_feature_mask (backward-compat fallback).
    """
    node_masks: dict = {}
    for sample in train_loader:
        node_info = sample[0].node_info
        mask = sample[0].node_feature_mask
        mask_np = mask.cpu().numpy()  # [N, F_total]
        for name, info in node_info.items():
            if info[1] == 1:  # service nodes only
                node_idx = info[0]
                node_mask = mask_np[node_idx]  # [F_total] bool
                if name not in node_masks:
                    node_masks[name] = node_mask.copy()
                else:
                    node_masks[name] = (
                        node_masks[name] | node_mask
                    )  # union across samples
    return {name: np.where(mask)[0].tolist() for name, mask in node_masks.items()}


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
        node_feature_indices = collect_node_feature_indices(splited_data[ds]["train"])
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
