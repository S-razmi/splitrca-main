import pickle
import torch
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import Any
from utils.extract_samples import extract_samples
from utils.misc import get_original_path
from pathlib import Path

@dataclass
class Data:
    x: torch.Tensor
    y: torch.Tensor
    fault_type: str
    root_cause: str
    run: str
    node_info: Any
    feature_names: Any
    node_feature_mask: Any = None  # [N, F_total] bool tensor — which features each node actually has

    def to(self, device):
        self.x = self.x.to(device)
        self.y = self.y.to(device)
        if self.node_feature_mask is not None:
            self.node_feature_mask = self.node_feature_mask.to(device)
        return self

    def clone(self):
        return Data(
            x=self.x.clone(),
            y=self.y.clone(),
            fault_type=self.fault_type,
            root_cause=self.root_cause,
            run=self.run,
            node_info=self.node_info,
            feature_names=self.feature_names,
            node_feature_mask=self.node_feature_mask.clone() if self.node_feature_mask is not None else None,
        )

    def get(self, key, default=None):
        return getattr(self, key, default)

class SequenceDataset(Dataset):
    def __init__(self, root, from_cache=False, input_freq="1min", exclude_features=None):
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
                        sequence = extract_samples(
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
                    sequence = extract_samples(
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
                    node_feature_mask = obj.get("node_feature_mask", None)

                    if exclude_features:
                        # Find indices of features that do NOT match any exclusion pattern
                        keep_indices = [
                            i for i, name in enumerate(feature_names)
                            if not any(pattern in name for pattern in exclude_features)
                        ]
                        if len(keep_indices) < len(feature_names):
                            x = x[:, keep_indices]
                            feature_names = [feature_names[i] for i in keep_indices]
                            if node_feature_mask is not None:
                                node_feature_mask = node_feature_mask[:, keep_indices]

                    data = Data(
                        x=x,
                        y=torch.tensor([obj["label"]], dtype=torch.long),
                        fault_type=obj["fault_type"],
                        root_cause=obj["root_cause"],
                        run=obj["run"],
                        node_info=obj["node_info"],
                        feature_names=feature_names,
                        node_feature_mask=node_feature_mask,
                    )
                    graphs.append(data)
                self.samples.append(graphs)
                self.fault_ids.append(fault.name)
                self.run_ids.append(path.name)
        print(f"Loaded {len(self.samples)} sequences from {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
