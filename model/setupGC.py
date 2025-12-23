import pandas as pd
from pathlib import Path
import warnings

import torch
from torch_geometric.data import DataLoader
from torch.utils.data import DataLoader

from model.models import LocalFedRCA, GlobalFedRCA, DummyModel
from model.server import Server
from model.client import RCAClient, PrototypicalContrastiveLoss
from utils.graph_dataset import GraphMinuteDataset
from utils.extract_graph_samples import extract_graph_samples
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
    seed=42,
    test_ratio=0.2,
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
            dataset, seed=seed, test_fault_ratio=test_ratio, val_ratio=val_ratio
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
        train_size = first_seq[-1].x.size(0)
        contrastive_criterion = PrototypicalContrastiveLoss(
            temperature=args.temperature
        )
        if args.model == "fedrca":
            cmodel_gc = LocalFedRCA(
                num_node_features,
                args.hidden,
            )
        elif args.model == "dummy":
            cmodel_gc = DummyModel(num_node_features, args.hidden)
        optimizer = torch.optim.Adam(cmodel_gc.parameters(), lr=args.lr)
        clients.append(
            RCAClient(
                cmodel_gc,
                idx,
                ds,
                train_size,
                dataloaders,
                optimizer,
                contrastive_criterion,
                args,
            )
        )

    smodel = GlobalFedRCA(num_node_features, args.hidden)
    server = Server(smodel, args.device)
    return clients, server, idx_clients
