import random
from random import choices
import numpy as np
import pandas as pd
from pathlib import Path
import warnings

import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.data import DataLoader
from torch_geometric.transforms import OneHotDegree
from torch.utils.data import DataLoader, random_split

from model.models import GIN, serverGIN
from model.server import Server
from model.client import Client_GC
from utils.graph_dataset import GraphMinuteDataset
from utils.utils import get_maxDegree, get_stats, split_data, get_numGraphLabels
from utils.misc import collate_sequence
from configs import PROCESSED_DIR

warnings.filterwarnings("ignore")


def _randChunk(graphs, num_client, overlap, seed=None):
    random.seed(seed)
    np.random.seed(seed)

    totalNum = len(graphs)
    minSize = min(50, int(totalNum / num_client))
    graphs_chunks = []
    if not overlap:
        for i in range(num_client):
            graphs_chunks.append(graphs[i * minSize : (i + 1) * minSize])
        for g in graphs[num_client * minSize :]:
            idx_chunk = np.random.randint(low=0, high=num_client, size=1)[0]
            graphs_chunks[idx_chunk].append(g)
    else:
        sizes = np.random.randint(low=50, high=150, size=num_client)
        for s in sizes:
            graphs_chunks.append(choices(graphs, k=s))
    return graphs_chunks


def prepareData_oneDS(
    datapath, data, num_client, batchSize, convert_x=False, seed=None, overlap=False
):
    if data == "COLLAB":
        tudataset = TUDataset(
            f"{datapath}/TUDataset", data, pre_transform=OneHotDegree(491, cat=False)
        )
    elif data == "IMDB-BINARY":
        tudataset = TUDataset(
            f"{datapath}/TUDataset", data, pre_transform=OneHotDegree(135, cat=False)
        )
    elif data == "IMDB-MULTI":
        tudataset = TUDataset(
            f"{datapath}/TUDataset", data, pre_transform=OneHotDegree(88, cat=False)
        )
    else:
        tudataset = TUDataset(f"{datapath}/TUDataset", data)
        if convert_x:
            maxdegree = get_maxDegree(tudataset)
            tudataset = TUDataset(
                f"{datapath}/TUDataset",
                data,
                transform=OneHotDegree(maxdegree, cat=False),
            )
    graphs = [x for x in tudataset]
    print("  **", data, len(graphs))

    graphs_chunks = _randChunk(graphs, num_client, overlap, seed=seed)
    splitedData = {}
    df = pd.DataFrame()
    num_node_features = graphs[0].num_node_features
    for idx, chunks in enumerate(graphs_chunks):
        ds = f"{idx}-{data}"
        ds_tvt = chunks
        ds_train, ds_vt = split_data(
            ds_tvt, train=0.8, test=0.2, shuffle=True, seed=seed
        )
        ds_val, ds_test = split_data(
            ds_vt, train=0.5, test=0.5, shuffle=True, seed=seed
        )
        dataloader_train = DataLoader(ds_train, batch_size=batchSize, shuffle=True)
        dataloader_val = DataLoader(ds_val, batch_size=batchSize, shuffle=True)
        dataloader_test = DataLoader(ds_test, batch_size=batchSize, shuffle=True)
        num_graph_labels = get_numGraphLabels(ds_train)
        splitedData[ds] = (
            {"train": dataloader_train, "val": dataloader_val, "test": dataloader_test},
            num_node_features,
            num_graph_labels,
            len(ds_train),
        )
        df = get_stats(df, ds, ds_train, graphs_val=ds_val, graphs_test=ds_test)

    return splitedData, df


def prepare_datasets(data_dir, data_groups, batch_size=4, seed=42, split_ratio=0.8):
    splitedData = {}
    df = pd.DataFrame()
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
    for testbed_name in dataset_names:
        if not testbed_name.exists():
            print(f"⚠️ Skipping {testbed_name}, not found")
            continue
        fault_dirs = [p for p in Path(testbed_name).iterdir() if p.is_dir()]
        print(f"\n📂 Reading testbed {testbed_name} — found {len(fault_dirs)} faults")
        ds = []
        for fault_dir in fault_dirs:
            dataset = GraphMinuteDataset(fault_dir)
            ds.append(dataset)
        # Split AFTER loading
        train_size = int(0.6 * len(ds))
        val_size = int((len(ds) - train_size) / 2)
        test_size = val_size
        train_ds, val_ds, test_ds = random_split(
            ds,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(seed),
        )

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequence
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequence
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequence
        )

        splitedData[testbed_name.name] = {
            "train": train_loader,
            "val": val_loader,
            "test": test_loader,
        }
        print(
            f"✅ {testbed_name.name}: {len(train_ds)} train, {len(val_ds)} val samples, {len(test_ds)} test samples"
        )

    return splitedData, df


def setup_devices(splitedData, args):
    idx_clients = {}
    clients = []
    for idx, ds in enumerate(splitedData.keys()):
        idx_clients[idx] = ds
        dataloaders = dict(splitedData[ds])
        first_seq = next(iter(splitedData[ds]["train"]))
        num_node_features = first_seq[-1].x.size(1)
        train_size = first_seq[-1].x.size(0)
        cmodel_gc = GIN(
            num_node_features,
            args.hidden,
            args.nlayer,
            args.dropout,
            args.subgraph_ratio,
        )
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, cmodel_gc.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        clients.append(
            Client_GC(cmodel_gc, idx, ds, train_size, dataloaders, optimizer, args)
        )

    smodel = serverGIN(nlayer=args.nlayer, nhid=args.hidden)
    server = Server(smodel, args.device)
    return clients, server, idx_clients
