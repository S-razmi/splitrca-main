from model.setup import (
    collect_all_nodes,
    collect_node_feature_indices,
    validate_node_feature_availability,
)
from baselines.forecast.client import ForecastBaselineClient


def setup_forecast(splited_data, args):
    """Drop-in for model.setup.setup_devices: one ForecastBaselineClient per
    dataset with the fixed forecaster args.forecaster. No server (no federation)."""
    if args.enable_fl:
        raise ValueError("The forecast baselines have no federation; set enable_fl=false.")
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
        print(f"  [{ds}] {args.forecaster} baseline over {len(node_registry)} service nodes")
        clients.append(
            ForecastBaselineClient(
                args.forecaster,
                idx,
                ds,
                len(node_registry),
                dataloaders,
                node_registry,
                args,
                split_report=split_report,
                node_feature_indices=node_feature_indices,
            )
        )
    return clients, None, idx_clients
