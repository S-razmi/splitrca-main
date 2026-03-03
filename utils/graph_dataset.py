import pickle
import torch
from torch_geometric.data import InMemoryDataset, Data
from utils.extract_graph_samples import extract_graph_samples
from utils.misc import get_original_path
from pathlib import Path

class GraphMinuteDataset(InMemoryDataset):
    def __init__(self, root, from_cache=False, input_freq="1min", exclude_features=None):
        super().__init__(root)
        self.samples = []
        self.fault_ids = []
        self.run_ids = []
        faults_dir = [p for p in root.iterdir() if not p.name.startswith("_")]

        for fault in faults_dir:
            # list of 15 graphs
            for path in fault.iterdir():
                if from_cache:
                    try:
                        seq_path = path / "sequence.pkl"
                        with open(seq_path, "rb") as f:
                            sequence = pickle.load(f)
                    except FileNotFoundError:
                        print(f"Sequence not found for {path}, extracting...")
                        fault_folder = get_original_path(processed_path=path,original_root=Path("data"))
                        sequence = extract_graph_samples(
                            fault_folder=fault_folder,
                            logsts_path=path,
                            traces_path=fault_folder,
                            metrics_path=fault_folder,
                            save=True,
                            input_freq=input_freq,
                        )
                else:
                    print(f"extracting graph for {path}...")
                    fault_folder = get_original_path(processed_path=path,original_root=Path("data"))
                    sequence = extract_graph_samples(
                        fault_folder=fault_folder,
                        logsts_path=path,
                        traces_path=fault_folder,
                        metrics_path=fault_folder,
                        save=True,
                        input_freq=input_freq,
                        )
                graphs = []
                for obj in sequence:
                    x = obj["x"]
                    feature_names = obj["feature_names"]
                    
                    if exclude_features:
                        # Find indices of features that do NOT match any exclusion pattern
                        keep_indices = [
                            i for i, name in enumerate(feature_names)
                            if not any(pattern in name for pattern in exclude_features)
                        ]
                        if len(keep_indices) < len(feature_names):
                            x = x[:, keep_indices]
                            feature_names = [feature_names[i] for i in keep_indices]
                            
                    data = Data(
                        x=x,
                        edge_index=obj["edge_index"],
                        y=torch.tensor([obj["label"]], dtype=torch.long),
                        fault_type=obj["fault_type"],
                        root_cause=obj["root_cause"],
                        run=obj["run"],
                        node_info=obj["node_info"],
                        feature_names=feature_names
                    )
                    graphs.append(data)
                self.samples.append(graphs)
                self.fault_ids.append(fault.name)
                self.run_ids.append(path.name)
        print(f"Loaded {len(self.samples)} sequences from {root}")

    def len(self):
        return len(self.samples)

    def get(self, idx):
        return self.samples[idx]
