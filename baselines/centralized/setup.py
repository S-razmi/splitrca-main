import torch

from model.models import (
    NodeGRUModel,
    NodeLSTMModel,
    NodeTCNModel,
    NodeTransformerModel,
)
from model.setup import (
    collect_all_nodes,
    collect_node_feature_indices,
    validate_node_feature_availability,
)
from baselines.centralized.client import CentralizedRCAClient


def build_joint_model(num_features, args):
    """The splitrca forecaster architecture, sized for the joint feature vector."""
    if args.model == "lstm":
        return NodeLSTMModel(
            num_features,
            hidden_dim=args.hidden,
            num_layers=args.lstm_layers,
            dropout=args.lstm_dropout,
            horizon=args.horizon,
        )
    if args.model == "gru":
        return NodeGRUModel(
            num_features,
            hidden_dim=args.hidden,
            num_layers=args.gru_layers,
            dropout=args.gru_dropout,
            horizon=args.horizon,
        )
    if args.model == "tcn":
        return NodeTCNModel(
            num_features,
            hidden_dim=args.hidden,
            num_levels=args.tcn_levels,
            kernel_size=args.tcn_kernel,
            dropout=args.tcn_dropout,
            horizon=args.horizon,
        )
    if args.model == "transformer":
        return NodeTransformerModel(
            num_features,
            hidden_dim=args.hidden,
            num_layers=args.transformer_layers,
            nhead=args.transformer_nhead,
            dropout=args.transformer_dropout,
            horizon=args.horizon,
        )
    # problstm builds a dense [F, F] covariance per window, which is
    # infeasible at the joint feature width.
    raise ValueError(
        f"Centralized baseline supports lstm, gru, tcn, transformer; got {args.model!r}"
    )


def setup_centralized(splited_data, args):
    """Drop-in for model.setup.setup_devices: one CentralizedRCAClient per
    dataset holding a single joint model. No server (no federation)."""
    if args.enable_fl:
        raise ValueError("The centralized baseline has no federation; set enable_fl=false.")
    idx_clients = {}
    clients = []
    for idx, ds in enumerate(splited_data.keys()):
        idx_clients[idx] = ds
        dataloaders = dict(splited_data[ds])
        split_report = dataloaders.pop("split_report")

        node_registry = collect_all_nodes(dataloaders["train"])
        # Same per-node feature selection as splitrca (model.setup.setup_devices).
        require_every_case = args.features_in_every_case
        node_feature_indices = collect_node_feature_indices(
            dataloaders["train"], require_every_case=require_every_case
        )
        if require_every_case:
            for split_name in ("val", "test"):
                validate_node_feature_availability(
                    dataloaders[split_name], node_feature_indices, split_name
                )
        num_joint_features = sum(len(node_feature_indices[n]) for n in node_registry)
        print(
            f"  [{ds}] Centralized model over {len(node_registry)} service nodes, "
            f"{num_joint_features} joint features"
        )

        model = build_joint_model(num_joint_features, args)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=args.lr_factor, patience=args.lr_patience
        )
        clients.append(
            CentralizedRCAClient(
                model,
                idx,
                ds,
                len(node_registry),
                dataloaders,
                optimizer,
                scheduler,
                node_registry,
                args,
                split_report=split_report,
                node_feature_indices=node_feature_indices,
            )
        )
    return clients, None, idx_clients
