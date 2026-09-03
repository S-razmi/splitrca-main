import torch
from sklearn.model_selection import train_test_split
from pathlib import Path
from typing import List


def discover_dataset_dir(data_group: List, preprocessed_data_dir: Path):
    # --- Discover all candidate dataset directories (2 levels deep under processed_dir) ---
    all_dirs = [
        tb
        for phase in sorted(preprocessed_data_dir.iterdir())
        if phase.is_dir()
        for tb in sorted(phase.iterdir())
        if tb.is_dir()
    ]
    if data_group != ["all"]:
        all_dirs = [d for d in all_dirs if d.name in data_group]

    if not all_dirs:
        print(f"⚠️  No datasets found matching {data_group}")
        return None

    print(f"\n📂 Found {len(all_dirs)} dataset(s): {[d.name for d in all_dirs]}\n")
    return all_dirs


def split_data(graphs, train=None, test=None, shuffle=True, seed=None):
    y = torch.cat([graph.y for graph in graphs])
    graphs_tv, graphs_test = train_test_split(
        graphs,
        train_size=train,
        test_size=test,
        stratify=y,
        shuffle=shuffle,
        random_state=seed,
    )
    return graphs_tv, graphs_test


def get_numGraphLabels(dataset):
    s = set()
    for g in dataset:
        s.add(g.y.item())
    return len(s)


def _get_avg_nodes_edges(graphs):
    numNodes = 0.0
    numEdges = 0.0
    numGraphs = len(graphs)
    for g in graphs:
        numNodes += g.num_nodes
        numEdges += g.num_edges / 2.0
    return numNodes / numGraphs, numEdges / numGraphs


def get_stats(df, ds, graphs_train, graphs_val=None, graphs_test=None):
    df.loc[ds, "#graphs_train"] = len(graphs_train)
    avgNodes, avgEdges = _get_avg_nodes_edges(graphs_train)
    df.loc[ds, "avgNodes_train"] = avgNodes
    df.loc[ds, "avgEdges_train"] = avgEdges

    if graphs_val:
        df.loc[ds, "#graphs_val"] = len(graphs_val)
        avgNodes, avgEdges = _get_avg_nodes_edges(graphs_val)
        df.loc[ds, "avgNodes_val"] = avgNodes
        df.loc[ds, "avgEdges_val"] = avgEdges

    if graphs_test:
        df.loc[ds, "#graphs_test"] = len(graphs_test)
        avgNodes, avgEdges = _get_avg_nodes_edges(graphs_test)
        df.loc[ds, "avgNodes_test"] = avgNodes
        df.loc[ds, "avgEdges_test"] = avgEdges

    return df


def freq_to_seconds(freq_str: str) -> int:
    """Parse '15s', '1m', '5m' -> integer seconds."""
    s = str(freq_str).strip()
    if s.endswith("m"):
        return int(s[:-1]) * 60
    if s.endswith("s"):
        return int(s[:-1])
    return int(s)
