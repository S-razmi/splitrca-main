from pathlib import Path
import warnings

import torch
from torch_geometric.data import DataLoader
from torch.utils.data import DataLoader

from model.models import NodeLocalModel, NodeDummyModel, GlobalFedRCA
from model.server import Server
from model.client import RCAClient
from utils.graph_dataset import GraphMinuteDataset
from utils.misc import (
    get_fault_grouped_splits,
    collate_sequence,
    normalize_dataset,
)

warnings.filterwarnings("ignore")


def prepare_datasets(
    data_dir,
    data_groups,
    batch_size=4,
    seed=None,
    train_ratio=0.3,
    val_ratio=0.2,
    use_logs=True,
    use_traces=True,
    use_metrics=True,
    from_cache=False,
):
    splitedData = {}
    dataset_names = [
        tb
        for phase in Path(data_dir).iterdir()
        if phase.is_dir()
        for tb in phase.iterdir()
        if tb.is_dir()
    ]
    if data_groups != "all":
        dataset_names = [
            data_dir
            for data_dir in dataset_names
            for client in data_groups
            if data_dir.name == client
        ]
    for experiment_name in dataset_names:
        if not experiment_name.exists():
            print(f"⚠️ Skipping {experiment_name}, not found")
            continue
        # fault_dirs = [p for p in Path(testbed_name).iterdir() if p.is_dir()]
        # print(f"\n📂 Reading testbed {testbed_name} — found {len(fault_dirs)} faults")
        
        dataset = GraphMinuteDataset(experiment_name, from_cache=from_cache)
        # Split AFTER loading
        train_ds, val_ds, test_ds = get_fault_grouped_splits(
            dataset, seed=seed, train_ratio=train_ratio
        )
        train_ds, val_ds, test_ds = normalize_dataset(
            train_ds, val_ds, test_ds, use_logs, use_traces, use_metrics
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequence
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequence
        )

        test_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequence
        )

        splitedData[experiment_name.name] = {
            "train": train_loader,
            "val": val_loader,
            "test": test_loader,
        }
        print(
            f"✅ {experiment_name.name}: {len(train_ds)} train, {len(val_ds)} val samples, {len(test_ds)} test samples"
        )

    return splitedData


def setup_devices(splitedData, args):
    idx_clients = {}
    clients = []
    for idx, ds in enumerate(splitedData.keys()):
        idx_clients[idx] = ds
        dataloaders = dict(splitedData[ds])
        first_seq = next(iter(splitedData[ds]["train"]))
        num_node_features = first_seq[-1].x.size(1)
        node_info = first_seq[0]['node_info']
        num_nodes = len([c for c in node_info.values() if c[0][1] == 1])   # N: number of nodes in this graph
        train_size = num_nodes

        # --- Build one model + optimizer per node ---
        node_models = {}
        node_optimizers = {}
        for name, info in node_info.items():
            if info[0][1] == 0:
                continue
            if args.model in ("fedrca", "per_node_local"):
                m = NodeLocalModel(num_node_features, args.hidden)
            elif args.model in ("dummy", "per_node_dummy"):
                m = NodeDummyModel(num_node_features, args.hidden)
            else:
                m = NodeLocalModel(num_node_features, args.hidden)
            node_models[name] = m
            node_optimizers[name] = torch.optim.Adam(m.parameters(), lr=args.lr)

        clients.append(
            RCAClient(
                node_models,
                idx,
                ds,
                train_size,
                dataloaders,
                node_optimizers,
                args,
            )
        )

    # Server still holds a global model shell (used only when enable_fl=True)
    smodel = GlobalFedRCA(num_node_features, args.hidden)
    server = Server(smodel, args.device)
    return clients, server, idx_clients
